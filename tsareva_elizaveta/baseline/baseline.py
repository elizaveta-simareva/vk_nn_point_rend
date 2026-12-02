"""
модель без PointRend: SemanticFPN (вариант 4× output stride).

Та же архитектура, что у PointRend: тот же бэкбон (backbone.py) и та же грубая
голова SemanticFPNHead (heads.py). Разница только в выходе:
PointRend:   coarse -> point head + subdivision (точечный пересчёт границ)
baseline:    coarse -> билинейный апсемпл до полного разрешения
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import ResNetFPNBackbone
from heads import SemanticFPNHead


class SemanticFPNBaseline(nn.Module):
    """SemanticFPN без PointRend: грубые логиты (B, C, H/4, W/4) апсемплятся
     до полного разрешения. Потеря - CE с GT полного разрешения"""

    def __init__(self, num_classes=2, fpn_channels=256,
                 depth=50, pretrained=True, common_stride=4):
        super().__init__()
        self.common_stride = common_stride  # грубая голова выдаёт 1/4 входа

        self.backbone = ResNetFPNBackbone(depth=depth, fpn_channels=fpn_channels,
                                          pretrained=pretrained)
        self.head = SemanticFPNHead(fpn_channels=fpn_channels,
                                    num_classes=num_classes,
                                    common_stride=common_stride)

    def forward(self, x, targets=None):
        coarse = self.head(self.backbone(x))  # (B, C, H/4, W/4) - «черновик» маски

        # билинейный апсемпл до полного разрешения - то, что в PointRend
        # заменяется точечным пересчётом неуверенных точек
        logits = F.interpolate(coarse, scale_factor=self.common_stride,
                               mode='bilinear', align_corners=False)   # (B, C, H, W)

        if self.training:
            return {'loss_sem_seg': F.cross_entropy(logits, targets)}
        return logits


if __name__ == '__main__':
    model = SemanticFPNBaseline(num_classes=2, pretrained=False)
    x = torch.randn(2, 3, 512, 512)
    y = torch.randint(0, 2, (2, 512, 512))
    model.train()
    print('train:', {k: round(v.item(), 4) for k, v in model(x, y).items()})
    model.eval()
    with torch.no_grad():
        print('eval:', tuple(model(x).shape))  # ожидается (2, 2, 512, 512)
