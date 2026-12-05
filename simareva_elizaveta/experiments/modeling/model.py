import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone.resnet import ResNet, BasicStem
from backbone.pretrained import load_imagenet_weights

from .fpn import FPN
from .semantic_head import SemanticFPNHead
from .point_rend import PointRendSemSeg
from .coordinate_attention import CoordinateAttention


class PointRendSemanticCAModel(nn.Module):
    def __init__(
        self,
        num_classes=2,
        resnet_depth=101,
        fpn_channels=256,
        sem_conv_dim=128,
        point_fc_dim=256,
        train_num_points=2048,
        subdivision_steps=2,
        subdivision_num_points=8192,
        pretrained_backbone=True
    ):
        super().__init__()

        self.backbone = ResNet(
            BasicStem(),
            ResNet.make_default_stages(resnet_depth),
            out_features=["res2", "res3", "res4", "res5"]
        )

        if pretrained_backbone:
            load_imagenet_weights(self.backbone)

        channels = (
            [256, 512, 1024, 2048]
            if resnet_depth >= 50
            else [64, 128, 256, 512]
        )

        self.ca = nn.ModuleDict({
            "res2": CoordinateAttention(channels[0]),
            "res3": CoordinateAttention(channels[1]),
            "res4": CoordinateAttention(channels[2]),
            "res5": CoordinateAttention(channels[3])
        })

        self.fpn = FPN(channels, fpn_channels)

        self.semantic_head = SemanticFPNHead(
            in_channels=fpn_channels,
            conv_dim=sem_conv_dim,
            num_classes=num_classes
        )

        self.point_rend = PointRendSemSeg(
            fine_channels=fpn_channels,
            num_classes=num_classes,
            fc_channels=point_fc_dim,
            train_num_points=train_num_points,
            subdivision_steps=subdivision_steps,
            subdivision_num_points=subdivision_num_points
        )

        self.num_classes = num_classes

    def forward(self, images, targets=None, compute_loss=False):

        original_size = images.shape[-2:]

        backbone_features = self.backbone(images)

        backbone_features = {
            name: self.ca[name](feature)
            for name, feature in backbone_features.items()
        }

        pyramid = self.fpn(backbone_features)

        coarse_logits = self.semantic_head(pyramid)
        fine_features = pyramid["p2"]

        if self.training or compute_loss:

            if targets is None:
                raise ValueError(
                    "При обучении необходимо передать targets (N,H,W)"
                )

            if targets.ndim == 4 and targets.shape[1] == 1:
                targets = targets[:, 0]

            full_targets = targets.long()

            coarse_targets = F.interpolate(
                full_targets.float().unsqueeze(1),
                size=coarse_logits.shape[-2:],
                mode="nearest"
            ).squeeze(1).long()

            coarse_loss = F.cross_entropy(
                coarse_logits, coarse_targets
            )

            point_loss = self.point_rend.training_loss(
                fine_features, coarse_logits, full_targets
            )

            losses = {
                "loss_semantic": coarse_loss,
                "loss_point": point_loss
            }

            if compute_loss:
                logits = self.point_rend.inference(
                    fine_features,
                    coarse_logits,
                    output_size=original_size
                )
                return losses, logits

            return losses

        return self.point_rend.inference(
            fine_features,
            coarse_logits,
            output_size=original_size
        )