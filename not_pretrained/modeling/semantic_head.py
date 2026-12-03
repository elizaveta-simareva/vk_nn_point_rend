"""Semantic-FPN head: каждый уровень приводится к общему stride, затем суммируется."""
import math
import torch.nn as nn
import torch.nn.functional as F
from layers import Conv2d


class _ScaleHead(nn.Module):
    def __init__(self, in_channels, conv_dim, upsample_steps):
        super().__init__()
        self.upsample_steps = upsample_steps
        self.convs = nn.ModuleList()
        channels = in_channels
        # На каждом уровне используем хотя бы одну 3x3 свёртку.
        for _ in range(max(1, upsample_steps)):
            self.convs.append(Conv2d(channels, conv_dim, kernel_size=3, padding=1))
            channels = conv_dim

    def forward(self, x, target_size):
        for index, conv in enumerate(self.convs):
            x = F.relu_(conv(x))
            # Постепенно повышаем разрешение, как в semantic FPN head.
            if index < self.upsample_steps:
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return x


class SemanticFPNHead(nn.Module):
    def __init__(self, in_channels=256, conv_dim=128, num_classes=2,
                 feature_names=("p2", "p3", "p4", "p5"),
                 feature_strides=(4, 8, 16, 32), common_stride=4):
        super().__init__()
        if len(feature_names) != len(feature_strides):
            raise ValueError("Число feature_names и feature_strides должно совпадать")
        self.feature_names = tuple(feature_names)
        self.feature_strides = tuple(feature_strides)
        self.common_stride = common_stride
        self.scale_heads = nn.ModuleDict()
        for name, stride in zip(self.feature_names, self.feature_strides):
            if stride < common_stride or stride % common_stride:
                raise ValueError("Каждый feature stride должен быть кратен common_stride")
            steps = int(math.log2(stride // common_stride))
            self.scale_heads[name] = _ScaleHead(in_channels, conv_dim, steps)
        self.predictor = Conv2d(conv_dim, num_classes, kernel_size=1)

    def forward(self, features, output_size=None):
        missing = [name for name in self.feature_names if name not in features]
        if missing:
            raise KeyError(f"В FPN отсутствуют признаки: {missing}")
        target_size = features[self.feature_names[0]].shape[-2:]
        fused = None
        for name in self.feature_names:
            x = self.scale_heads[name](features[name], target_size)
            fused = x if fused is None else fused + x
        logits = self.predictor(fused)
        if output_size is not None:
            logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        return logits
