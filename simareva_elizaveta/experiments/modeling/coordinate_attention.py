import torch
import torch.nn as nn


class CoordinateAttention(nn.Module):
    def __init__(self, channels, reduction=32):
        super().__init__()

        hidden_channels = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(
            channels, hidden_channels, kernel_size=1
        )

        self.bn = nn.BatchNorm2d(hidden_channels)
        self.activation = nn.Hardswish()

        self.conv_h = nn.Conv2d(
            hidden_channels, channels, kernel_size=1
        )

        self.conv_w = nn.Conv2d(
            hidden_channels, channels, kernel_size=1
        )

    def forward(self, x):
        _, _, h, w = x.shape

        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True)
        x_w = x_w.transpose(2, 3)

        y = torch.cat([x_h, x_w], dim=2)

        y = self.conv1(y)
        y = self.bn(y)
        y = self.activation(y)

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.transpose(2, 3)

        attention_h = self.conv_h(y_h).sigmoid()
        attention_w = self.conv_w(y_w).sigmoid()

        return x * attention_h * attention_w