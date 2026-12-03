"""Минимальный интерфейс Backbone и описание выходных карт признаков."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch.nn as nn


@dataclass
class ShapeSpec:
    channels: int = None
    height: int = None
    width: int = None
    stride: int = None


class Backbone(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, x):
        """Возвращает словарь {имя_карты: тензор}."""
        raise NotImplementedError

    @property
    def size_divisibility(self):
        """Размер входа желательно делать кратным максимальному stride."""
        return 0

    def output_shape(self):
        raise NotImplementedError
