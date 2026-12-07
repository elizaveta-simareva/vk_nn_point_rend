"""Объединение ResNet, FPN, SemanticFPN и PointRend в одну модель."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone.resnet import ResNet, BasicStem
from backbone.pretrained import load_imagenet_weights
from .fpn import FPN
from .semantic_head import SemanticFPNHead
from .point_rend import PointRendSemSeg
from .transformer_block import Res5Transformer


class PointRendSemanticModel(nn.Module):
    def __init__(self, num_classes=2, resnet_depth=101, fpn_channels=256,
                 sem_conv_dim=128, point_fc_dim=256, train_num_points=2048,
                 subdivision_steps=2, subdivision_num_points=8192,
                 pretrained_backbone=False,
                 use_transformer=False,
                 transformer_embed_dim=256,
                 transformer_num_heads=8,
                 transformer_depth=2,
                 transformer_dropout=0.1):
        super().__init__()
        self.backbone = ResNet(
            BasicStem(), ResNet.make_default_stages(resnet_depth),
            out_features=["res2", "res3", "res4", "res5"]
        )

        # Загружаем ImageNet-веса только в backbone.
        # FPN, Semantic Head и PointRend остаются с новой инициализацией.
        if pretrained_backbone:
            if resnet_depth != 101:
                raise ValueError("Для этого варианта подготовлена загрузка ResNet-101.")
            load_imagenet_weights(self.backbone)

        # Transformer обрабатывает только высокоуровневые признаки res5.
        # Его выход имеет те же 2048 каналов и ту же пространственную форму,
        # поэтому FPN и PointRend остаются без изменений.
        self.use_transformer = use_transformer
        if use_transformer:
            if resnet_depth < 50:
                raise ValueError(
                    "Res5Transformer в этой конфигурации рассчитан на ResNet-50/101/152 "
                    "с 2048 каналами на выходе res5."
                )
            self.transformer = Res5Transformer(
                in_channels=2048,
                embed_dim=transformer_embed_dim,
                num_heads=transformer_num_heads,
                depth=transformer_depth,
                dropout=transformer_dropout,
            )

        channels = [256, 512, 1024, 2048] if resnet_depth >= 50 else [64, 128, 256, 512]
        self.fpn = FPN(channels, fpn_channels)
        self.semantic_head = SemanticFPNHead(
            in_channels=fpn_channels, conv_dim=sem_conv_dim,
            num_classes=num_classes
        )
        self.point_rend = PointRendSemSeg(
            fine_channels=fpn_channels, num_classes=num_classes,
            fc_channels=point_fc_dim, train_num_points=train_num_points,
            subdivision_steps=subdivision_steps,
            subdivision_num_points=subdivision_num_points
        )
        self.num_classes = num_classes

    def forward(self, images, targets=None, compute_loss=False):
        original_size = images.shape[-2:]
        backbone_features = self.backbone(images)

        if self.use_transformer:
            # Res5: [B, 2048, H/32, W/32] -> Transformer -> та же форма.
            backbone_features = dict(backbone_features)
            backbone_features["res5"] = self.transformer(
                backbone_features["res5"]
            )

        pyramid = self.fpn(backbone_features)
        coarse_logits = self.semantic_head(pyramid)
        fine_features = pyramid["p2"]

        if self.training or compute_loss:
            if targets is None:
                raise ValueError("При обучении необходимо передать targets (N,H,W)")

            if targets.ndim == 4 and targets.shape[1] == 1:
                targets = targets[:, 0]

            full_targets = targets.long()
            coarse_targets = F.interpolate(
                full_targets.float().unsqueeze(1),
                size=coarse_logits.shape[-2:],
                mode="nearest"
            ).squeeze(1).long()

            coarse_loss = F.cross_entropy(coarse_logits, coarse_targets)
            point_loss = self.point_rend.training_loss(
                fine_features, coarse_logits, full_targets
            )
            losses = {"loss_semantic": coarse_loss, "loss_point": point_loss}

            if compute_loss:
                logits = self.point_rend.inference(
                    fine_features, coarse_logits, output_size=original_size
                )
                return losses, logits
            return losses

        return self.point_rend.inference(
            fine_features, coarse_logits, output_size=original_size
        )
