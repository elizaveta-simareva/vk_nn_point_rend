import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2d(torch.nn.Conv2d):
    def __init__(self, *args, **kwargs):
        norm = kwargs.pop('norm', None)
        activate = kwargs.pop('activate', None)
        super().__init__(*args, **kwargs)

        self.norm = norm
        self.activate = activate

    def forward(self, x):
        x = F.conv2d(x, self.weight, self.bias, 
                     self.stride, self.padding,
                     self.dilation, self.groups)
        if self.norm is not None:
            x = self.norm(x)
        if self.activate is not None:
            x = self.activate(x)
        return x


