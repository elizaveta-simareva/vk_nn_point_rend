"""
функции потерь PointRend
"""

import torch
import torch.nn.functional as F


def coarse_sem_seg_loss(coarse_logits, targets, common_stride=4):
    """Потеря грубой головы

    coarse_logits: (B, C, H/4, W/4) — логиты грубой головы
    targets:       (B, H, W)        — GT-маска полного разрешения

    Логиты апсемплятся до полного разрешения и считается CE с GT полного разрешения
    """
    logits_up = F.interpolate(coarse_logits, scale_factor=common_stride,
                              mode='bilinear', align_corners=False)
    return F.cross_entropy(logits_up, targets)


def point_loss(point_logits, point_targets):
    """Потеря point head: CE по сэмплированным точкам

    point_logits:  (B, C, P) — логиты классов в P точках
    point_targets: (B, P)    — метки этих точек из GT-маски
    """
    return F.cross_entropy(point_logits, point_targets)
