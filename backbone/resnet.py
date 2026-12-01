import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from fvcore.nn.weight_init import weight_init
from backbone import Backbone
from ..layers import CNNBlockBase, Conv2d



# работает с признаками
class BasicBlock(CNNBlockBase):
    def __init__(self, in_channels, out_channels, *, stride=1):
        super().__init__(in_channels, out_channels, stride)

        if in_channels != out_channels:
            # shortcut необходим для того, чтобы размерности входа и выхода
            # для skip connection совпадали
            self.shortcut = Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
                norm=nn.BatchNorm2d(out_channels)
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
            norm=nn.BatchNorm2d(out_channels)
        )

        self.conv2 = Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                    norm=nn.BatchNorm2d(out_channels)
                )

        for layer in [self.conv1, self.conv2, self.shortcut]:
            if layer is not None: # shortcut может быть None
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
    def __itit__(self,
                in_channels,
                out_channels,
                *,
                bottleneck_channels,
                stride=1,
                num_groups=1,
                norm=nn.BatchNorm2d,
                stride_in_1x1=False, # в какой свертке будет происходить уменьшение (в первой или второй)
                dilation=1
                ):
        super().__init__(in_channels, out_channels, stride)

        if in_channels != out_channels:
            self.shortcut = Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
                norm=nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = None

        stride_1x1, stride3x3 = (stride, 1) if stride_in_1x1 else (1, stride) 
        # определяем, какой будет stride в зависимости от значения stride_in_1x1
        
        self.conv1 = Conv2d(
            in_channels,
            bottleneck_channels,
            kernel_size=1,
            stride=stride_1x1,
            bias=False,
            norm=norm(bottleneck_channels)
        )

        self.conv2 = Conv2d(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            stride=stride3x3,
            padding=1 * dilation,
            bias=False,
            groups=num_groups,
            dilation=dilation,
            norm=norm(bottleneck_channels)
        )

        self.conv3 = Conv2d(
            bottleneck_channels,
            out_channels,
            kerner_size=1,
            bias=False,
            norm=norm(out_channels)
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
                shortcut = self.shortcut
            else:
                shortcut = x

            out += shortcut
            out = F.relu_(out)
            return out

# начальная обработка изображений (извлекаем простые признаки)
class BasicStem(CNNBlockBase):
    def __init__(self, in_channels=3, out_channels=64, norm=nn.BatchNorm2d):
        super().__init__(in_channels, out_channels, 4) # 4 - это общий stride
        self.in_channels = in_channels
        self.conv1 = Conv2d(
            in_channels,
            out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
            norm=nn.BatchNorm2d(out_channels)
        )
        weight_init.c2_msra_fill(self.conv1)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu_(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        return x

    class ResNet(Backbone):
        def __init__(self, stem, stages,
                     out_features=None, freeze_at=0):
            super().__init__()
            self.stem = stem # передаем экземпляр BasicStem (отвечает за первичную обработку изображения)
            current_stride = self.stem.stride # у экземпляра stem берем атрибут stride(4)
            # словарь хранит информацию о пространственном уменьшении для каждого этапа ResNet
            self._out_feature_strides = {"stem": current_stride}
            # в этом словаре сохраняем количество выходных каналов
            self._out_feature_channels = {"stem": self.stem.out_channels}

            self.stage_names, self.stages = [], [] # названия стадий и сами стадии

            if out_features is not None: # не создаем стадии(residual-блоки), выходы которых нам не нужны
            # out_features - список стадий resnet, выходы которых мы хотим получить
                num_stages = max(
                    [{"res2": 1, "res3": 2, "res4": 3, "res5": 4}.get(f, 0) for f in out_features]
                )
                # словарь делаем для того, чтобы python мог определить, сколько стадий нужно оставить

                stages = stages[:num_stages] # оставляем только стадии до нужной

            for i, blocks in enumerate(stages):
                assert len(blocks) > 0, len(blocks) # проверяем, что стадии непустые
                for block in blocks:
                    assert isinstance(block, CNNBlockBase), block # проверяем принадлежность к классу

                name = "res" + str(i + 2) # каждой стадии создаем имя, тк изначально передаются только стадии без имен
                stage = nn.Sequential(*blocks) # * распаковывает список
                # соединяем несколько слоев так, чтобы данные проходили через них последовательно
                self.add_module(name, stage)
                self.stage_names.append(name)
                self.stages.append(stage)

                self._out_feature_strides[name] = current_stride = int(
                    current_stride * np.prod([k.stride for k in blocks])
                )
                self._out_feature_channels[name] = curr_channels = blocks[-1].out_channels
            self.stage_names = tuple(self.stage_names)


        def forward(self, x):


        def output_shape(self):


        def freeze(self, freeze_at):


        @staticmethod
        def make_stage():

        @staticmethod
        def make_default_stages():

            