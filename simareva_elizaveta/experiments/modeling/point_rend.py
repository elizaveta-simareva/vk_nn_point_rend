"""PointRend для семантической сегментации: обучение точек и coarse-to-fine inference."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .point_head import PointHead
from utils.point_sampling import point_sample, get_uncertain_point_coords_with_randomness


class PointRendSemSeg(nn.Module):
    def __init__(self, fine_channels=256, num_classes=2, fc_channels=256, num_fc=3,
                 train_num_points=2048, oversample_ratio=3.0,
                 importance_sample_ratio=0.75, subdivision_steps=2,
                 subdivision_num_points=8192):
        super().__init__()
        self.point_head = PointHead(fine_channels, num_classes, fc_channels, num_fc)
        self.train_num_points = train_num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.subdivision_steps = subdivision_steps
        self.subdivision_num_points = subdivision_num_points

    def training_loss(self, fine_features, coarse_logits, targets):
        # В PointRend обучаем point head на неопределённых и случайных точках.
        coords = get_uncertain_point_coords_with_randomness(
            coarse_logits, self.train_num_points,
            self.oversample_ratio, self.importance_sample_ratio
        )
        point_logits = self.point_head(fine_features, coarse_logits, coords)
        point_targets = point_sample(targets.float().unsqueeze(1), coords, mode="nearest").squeeze(1)
        point_targets = point_targets.long()
        return F.cross_entropy(point_logits, point_targets)

    @torch.no_grad()
    def inference(self, fine_features, coarse_logits, output_size=None):
        logits = coarse_logits
        for _ in range(self.subdivision_steps):
            new_size = (logits.shape[-2] * 2, logits.shape[-1] * 2)
            logits = F.interpolate(logits, size=new_size, mode="bilinear", align_corners=False)
            n, _, h, w = logits.shape
            num_points = min(self.subdivision_num_points, h * w)
            uncertainty = self._uncertainty(logits)
            indices = uncertainty.flatten(2).squeeze(1).topk(num_points, dim=1).indices
            y = (indices // w).float()
            x = (indices % w).float()
            coords = torch.stack(((x + 0.5) / w, (y + 0.5) / h), dim=-1)
            point_logits = self.point_head(fine_features, logits, coords)
            flat = logits.flatten(2)
            flat.scatter_(2, indices.unsqueeze(1).expand(-1, logits.shape[1], -1), point_logits)
            logits = flat.view(n, -1, h, w)
        if output_size is not None:
            logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        return logits

    @staticmethod
    def _uncertainty(logits):
        if logits.shape[1] == 1:
            return -logits.abs()
        top2 = logits.topk(2, dim=1).values
        return -(top2[:, 0:1] - top2[:, 1:2]).abs()
