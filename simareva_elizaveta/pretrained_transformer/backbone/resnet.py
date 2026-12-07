import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from fvcore.nn import weight_init

from .backbone import Backbone, ShapeSpec
from layers import CNNBlockBase, Conv2d


# работает с признаками
class BasicBlock(CNNBlockBase):
    def __init__(self, in_channels, out_channels, *, stride=1, norm=nn.BatchNorm2d):
        super().__init__(in_channels, out_channels, stride)

        if in_channels != out_channels or stride != 1:
            # shortcut нужен, чтобы размерности входа и выхода совпадали
            self.shortcut = Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
                norm=norm(out_channels),
            )
        else:
            self.shortcut = None

        self.conv1 = Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
            norm=norm(out_channels),
        )

        self.conv2 = Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            norm=norm(out_channels),
        )

        for layer in [self.conv1, self.conv2, self.shortcut]:
            if layer is not None:
                weight_init.c2_msra_fill(layer)

    def forward(self, x):
        out = self.conv1(x)
        out = F.relu_(out)
        out = self.conv2(out)

        if self.shortcut is not None:
            shortcut = self.shortcut(x)
        else:
            shortcut = x

        out += shortcut
        out = F.relu_(out)
        return out


# сужает, обрабатывает и обратно расширяет
class BottleneckBlock(CNNBlockBase):
    def __init__(
        self,
        in_channels,
        out_channels,
        *,
        bottleneck_channels,
        stride=1,
        num_groups=1,
        norm=nn.BatchNorm2d,
        stride_in_1x1=False,
        dilation=1,
    ):
        super().__init__(in_channels, out_channels, stride)

        if in_channels != out_channels or stride != 1:
            self.shortcut = Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
                norm=norm(out_channels),
            )
        else:
            self.shortcut = None

        # определяем, в какой свёртке будет происходить уменьшение разрешения
        stride_1x1, stride_3x3 = (stride, 1) if stride_in_1x1 else (1, stride)

        self.conv1 = Conv2d(
            in_channels,
            bottleneck_channels,
            kernel_size=1,
            stride=stride_1x1,
            bias=False,
            norm=norm(bottleneck_channels),
        )

        self.conv2 = Conv2d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            stride=stride_3x3,
            padding=dilation,
            bias=False,
            groups=num_groups,
            dilation=dilation,
            norm=norm(bottleneck_channels),
        )

        self.conv3 = Conv2d(
            bottleneck_channels,
            out_channels,
            kernel_size=1,
            bias=False,
            norm=norm(out_channels),
        )

        for layer in [self.conv1, self.conv2, self.conv3, self.shortcut]:
            if layer is not None:
                weight_init.c2_msra_fill(layer)

    def forward(self, x):
        out = self.conv1(x)
        out = F.relu_(out)

        out = self.conv2(out)
        out = F.relu_(out)

        out = self.conv3(out)

        if self.shortcut is not None:
            shortcut = self.shortcut(x)
        else:
            shortcut = x

        out += shortcut
        out = F.relu_(out)
        return out


# начальная обработка изображения (извлекаем простые признаки)
class BasicStem(CNNBlockBase):
    def __init__(self, in_channels=3, out_channels=64, norm=nn.BatchNorm2d):
        super().__init__(in_channels, out_channels, 4)  # общий stride stem равен 4
        self.conv1 = Conv2d(
            in_channels,
            out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
            norm=norm(out_channels),
        )
        weight_init.c2_msra_fill(self.conv1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu_(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        return x


class ResNet(Backbone):
    def __init__(self, stem, stages, out_features=None, freeze_at=0):
        super().__init__()
        self.stem = stem
        current_stride = self.stem.stride

        # здесь храним общий stride и число каналов для каждого выхода
        self._out_feature_strides = {"stem": current_stride}
        self._out_feature_channels = {"stem": self.stem.out_channels}

        self.stage_names, self.stages = [], []

        if out_features is not None:
            # не создаём стадии, выходы которых нам не нужны
            num_stages = max(
                [{"res2": 1, "res3": 2, "res4": 3, "res5": 4}.get(f, 0) for f in out_features]
            )
            stages = stages[:num_stages]

        for i, blocks in enumerate(stages):
            assert len(blocks) > 0, len(blocks)
            for block in blocks:
                assert isinstance(block, CNNBlockBase), block

            name = "res" + str(i + 2)
            stage = nn.Sequential(*blocks)

            self.add_module(name, stage)
            self.stage_names.append(name)
            self.stages.append(stage)

            self._out_feature_strides[name] = current_stride = int(
                current_stride * np.prod([block.stride for block in blocks])
            )
            self._out_feature_channels[name] = blocks[-1].out_channels

        self.stage_names = tuple(self.stage_names)

        if out_features is None:
            out_features = [name]
        self._out_features = out_features

        assert len(self._out_features) > 0, "out_features must not be empty"
        children = [name for name, _ in self.named_children()]
        for out_feature in self._out_features:
            assert out_feature in children, (
                f"Unknown out_feature '{out_feature}'. Available: {', '.join(children)}"
            )

        self.freeze(freeze_at)

    def forward(self, x):
        assert x.dim() == 4, f"Expected input shape (N, C, H, W), got {tuple(x.shape)}"
        outputs = {}

        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x

        for name, stage in zip(self.stage_names, self.stages):
            x = stage(x)
            if name in self._out_features:
                outputs[name] = x

        return outputs

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name],
                stride=self._out_feature_strides[name],
            )
            for name in self._out_features
        }

    def freeze(self, freeze_at=0):
        # 0 — ничего не замораживаем; 1 — stem; 2 — stem и res2 и т.д.
        if freeze_at >= 1:
            self.stem.freeze()

        for idx, stage in enumerate(self.stages, start=2):
            if freeze_at >= idx:
                for block in stage.children():
                    block.freeze()
        return self

    @staticmethod
    def make_stage(
        block_class,
        num_blocks,
        *,
        in_channels,
        out_channels,
        **kwargs,
    ):
        blocks = []
        for i in range(num_blocks):
            block_kwargs = {}
            for key, value in kwargs.items():
                if key.endswith("_per_block"):
                    assert len(value) == num_blocks, (
                        f"Argument '{key}' must contain {num_blocks} values"
                    )
                    new_key = key[:-10]
                    block_kwargs[new_key] = value[i]
                else:
                    block_kwargs[key] = value

            blocks.append(
                block_class(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    **block_kwargs,
                )
            )
            in_channels = out_channels

        return blocks

    @staticmethod
    def make_default_stages(depth, block_class=None, **kwargs):
        num_blocks_per_stage = {
            18: [2, 2, 2, 2],
            34: [3, 4, 6, 3],
            50: [3, 4, 6, 3],
            101: [3, 4, 23, 3],
            152: [3, 8, 36, 3],
        }
        if depth not in num_blocks_per_stage:
            raise ValueError(f"Unsupported ResNet depth: {depth}")

        if block_class is None:
            block_class = BasicBlock if depth < 50 else BottleneckBlock

        if depth < 50:
            in_channels = [64, 64, 128, 256]
            out_channels = [64, 128, 256, 512]
        else:
            in_channels = [64, 256, 512, 1024]
            out_channels = [256, 512, 1024, 2048]

        stages = []
        for num_blocks, stride, in_ch, out_ch in zip(
            num_blocks_per_stage[depth], [1, 2, 2, 2], in_channels, out_channels
        ):
            stage_kwargs = dict(kwargs)
            if depth >= 50:
                stage_kwargs["bottleneck_channels"] = out_ch // 4

            stages.append(
                ResNet.make_stage(
                    block_class=block_class,
                    num_blocks=num_blocks,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    stride_per_block=[stride] + [1] * (num_blocks - 1),
                    **stage_kwargs,
                )
            )

        return stages
