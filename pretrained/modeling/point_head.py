"""Point head: MLP в форме Conv1d для классификации выбранных точек."""
import torch
import torch.nn as nn
from utils.point_sampling import point_sample


class PointHead(nn.Module):
    def __init__(self, fine_channels=256, num_classes=2, fc_channels=256, num_fc=3,
                 coarse_pred_each_layer=True):
        super().__init__()
        self.num_classes = num_classes
        self.coarse_pred_each_layer = coarse_pred_each_layer
        self.layers = nn.ModuleList()
        in_channels = fine_channels + num_classes
        for _ in range(num_fc):
            self.layers.append(nn.Conv1d(in_channels, fc_channels, kernel_size=1))
            in_channels = fc_channels + (num_classes if coarse_pred_each_layer else 0)
        self.predictor = nn.Conv1d(in_channels, num_classes, kernel_size=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, fine_features, coarse_logits, point_coords):
        fine = point_sample(fine_features, point_coords)
        coarse = point_sample(coarse_logits, point_coords)
        x = torch.cat([fine, coarse], dim=1)
        for layer in self.layers:
            x = self.activation(layer(x))
            if self.coarse_pred_each_layer:
                x = torch.cat([x, coarse], dim=1)
        return self.predictor(x)
