"""Feature Pyramid Network: top-down объединение карт признаков ResNet."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import Conv2d


class FPN(nn.Module):
    def __init__(self, in_channels, out_channels=256, feature_names=("res2", "res3", "res4", "res5")):
        super().__init__()
        if len(in_channels) != len(feature_names):
            raise ValueError("Для каждой входной стадии нужно указать число каналов")
        self.feature_names = tuple(feature_names)
        self.lateral_convs = nn.ModuleDict()
        self.output_convs = nn.ModuleDict()
        for name, channels in zip(self.feature_names, in_channels):
            self.lateral_convs[name] = Conv2d(channels, out_channels, kernel_size=1)
            self.output_convs[name] = Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, features):
        missing = [name for name in self.feature_names if name not in features]
        if missing:
            raise KeyError(f"В Backbone отсутствуют признаки: {missing}")
        results = {}
        previous = None
        # Идём от самой глубокой карты к самой мелкой.
        for name in reversed(self.feature_names):
            lateral = self.lateral_convs[name](features[name])
            if previous is not None:
                previous = F.interpolate(previous, size=lateral.shape[-2:], mode="nearest")
                lateral = lateral + previous
            results[name.replace("res", "p")] = self.output_convs[name](lateral)
            previous = lateral
        return {name: results[name] for name in [n.replace("res", "p") for n in self.feature_names]}
