"""
бэкбон PointRend: ResNet-50/101 (претрейн на ImageNet) + FPN (256 каналов)

Вход:  (B, 3, 512, 512)
Выход:
P2 = (B, 256, 128, 128)  stride 4   <- детальные признаки (границы), для point head
P3 = (B, 256, 64,  64)   stride 8
P4 = (B, 256, 32,  32)   stride 16
P5 = (B, 256, 16,  16)   stride 32
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Bottleneck(nn.Module):
    """Блок ResNet-50/101: 1x1 (сжатие) -> 3x3 (stride задаётся) -> 1x1 (расширение x4)

    F(x) = conv1x1(in->mid) -> BN -> ReLU -> conv3x3(mid->mid, stride) -> BN -> ReLU
        -> conv1x1(mid->mid*4) -> BN
        out = ReLU(F(x) + downsample(x))
    expansion=4: выходных каналов в 4 раза больше «внутренних» (mid)
    """
    expansion = 4

    def __init__(self, in_ch: int, mid_ch: int, stride: int = 1):
        super().__init__()
        out_ch = mid_ch * self.expansion  # 64 -> 256, 128 -> 512

        self.conv1 = nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        # stride=2 во второй свёртке уменьшает H,W вдвое (как в torchvision/detectron2)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        # shortcut-проекция, если изменились размер ИЛИ число каналов
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)                 # (B, out_ch, H', W')
        out = self.relu(self.bn1(self.conv1(x)))      # (B, mid_ch, H', W')
        out = self.relu(self.bn2(self.conv2(out)))    # (B, mid_ch, H', W')
        out = self.bn3(self.conv3(out))               # (B, out_ch, H', W')
        return self.relu(out + identity)              # остаточная связь


class ResNetFPNBackbone(nn.Module):
    """ResNet-50/101 + FPN. Возвращает {'P2','P3','P4','P5'} - вход для heads.py"""

    _STAGES = {50: (3, 4, 6, 3), 101: (3, 4, 23, 3)}      # блоков в стадиях
    _MID_CHANNELS = (64, 128, 256, 512)                   # «внутренние» каналы стадий

    def __init__(self, depth: int = 50, fpn_channels: int = 256,
                 pretrained: bool = True):
        super().__init__()
        assert depth in self._STAGES, f'Поддерживаются глубины {list(self._STAGES)}'
        self.fpn_channels = fpn_channels

        # stem: (B, 3, 512, 512) -> conv7x7 s2 -> (B, 64, 256, 256)
        #                        -> maxpool s2 -> (B, 64, 128, 128)  => stride 4
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # стадии:
        # layer1 -> (B, 256, 128, 128) stride 4   [C2]
        # layer2 -> (B, 512, 64,  64)  stride 8   [C3]
        # layer3 -> (B, 1024,32,  32)  stride 16  [C4]
        # layer4 -> (B, 2048,16,  16)  stride 32  [C5]
        blocks = self._STAGES[depth]
        stages, in_ch = [], 64
        for i, (mid_ch, n_blocks) in enumerate(zip(self._MID_CHANNELS, blocks)):
            stage = []
            for k in range(n_blocks):
                stride = 2 if (i > 0 and k == 0) else 1   # даунсэмпл первым блоком стадии
                stage.append(Bottleneck(in_ch, mid_ch, stride=stride))
                in_ch = mid_ch * Bottleneck.expansion
            stages.append(nn.Sequential(*stage))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages

        # FPN: lateral 1x1 приводит каналы стадий (256/512/1024/2048) к fpn_channels
        stage_out = [c * Bottleneck.expansion for c in self._MID_CHANNELS]
        self.lateral2 = nn.Conv2d(stage_out[0], fpn_channels, kernel_size=1)
        self.lateral3 = nn.Conv2d(stage_out[1], fpn_channels, kernel_size=1)
        self.lateral4 = nn.Conv2d(stage_out[2], fpn_channels, kernel_size=1)
        self.lateral5 = nn.Conv2d(stage_out[3], fpn_channels, kernel_size=1)

        # выходная 3x3 свёртка применяется К КАЖДОМУ уровню FPN (включая P2)
        self.output2 = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)
        self.output3 = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)
        self.output4 = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)
        self.output5 = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)

        if pretrained:
            # strict=False пропускает FPN-слои - их в torchvision-ResNet нет
            if depth == 50:
                tv = torchvision.models.resnet50(weights='IMAGENET1K_V2')
            else:
                tv = torchvision.models.resnet101(weights='IMAGENET1K_V2')
            self.load_state_dict(tv.state_dict(), strict=False)
            print(f'[backbone] загружен ImageNet-претрейн ResNet-{depth}')
        # FPN-свёртки: MSRA-инициализация (kaiming fan_out), как c2_msra_fill
        for m in [self.lateral2, self.lateral3, self.lateral4, self.lateral5,
                  self.output2, self.output3, self.output4, self.output5]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # ResNet 
        x = self.relu(self.bn1(self.conv1(x)))   # (B, 64, H/2, W/2)
        x = self.maxpool(x)                      # (B, 64, H/4, W/4)
        c2 = self.layer1(x)                      # (B, 256,  H/4,  W/4)
        c3 = self.layer2(c2)                     # (B, 512,  H/8,  W/8)
        c4 = self.layer3(c3)                     # (B, 1024, H/16, W/16)
        c5 = self.layer4(c4)                     # (B, 2048, H/32, W/32)

        # FPN: top-down (от грубого P5 к детальному P2)
        # lateral -> сложение с апсемпленным (nearest x2) верхним уровнем -> 3x3
        p5 = self.output5(self.lateral5(c5))     # (B, 256, H/32, W/32)
        p4 = self.lateral4(c4) + F.interpolate(p5, scale_factor=2, mode='nearest')
        p4 = self.output4(p4)                    # (B, 256, H/16, W/16)
        p3 = self.lateral3(c3) + F.interpolate(p4, scale_factor=2, mode='nearest')
        p3 = self.output3(p3)                    # (B, 256, H/8, W/8)
        p2 = self.lateral2(c2) + F.interpolate(p3, scale_factor=2, mode='nearest')
        p2 = self.output2(p2)                    # (B, 256, H/4, W/4)

        return {'P2': p2, 'P3': p3, 'P4': p4, 'P5': p5}


def freeze_batchnorm(module: nn.Module) -> None:
    """Замораживает BN: eval-режим + requires_grad=False

    статистики BN остаются ImageNet-овскими (рецепт SemanticFPN,
    приложение B статьи)
    """
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)


if __name__ == '__main__':
    backbone = ResNetFPNBackbone(depth=50, pretrained=False)   # без скачивания весов
    x = torch.randn(2, 3, 512, 512)
    for name, f in backbone(x).items():
        print(f'{name}: {tuple(f.shape)}')
    print(f'Параметров: {sum(p.numel() for p in backbone.parameters()):,}')
