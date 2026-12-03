"""Функции выборки признаков и логитов в координатах точек."""
import torch
import torch.nn.functional as F


def point_sample(input, point_coords, mode="bilinear", align_corners=False):
    """Выбирает значения карты в нормализованных координатах [0, 1].

    input: (N,C,H,W), point_coords: (N,P,2), координаты в порядке (x,y).
    Возвращает (N,C,P).
    """
    grid = point_coords.mul(2).sub(1).unsqueeze(2)
    sampled = F.grid_sample(input, grid, mode=mode, align_corners=align_corners)
    return sampled.squeeze(-1)


def calculate_uncertainty(logits):
    """Чем меньше разница двух наибольших logits, тем точка неопределённее."""
    if logits.shape[1] == 1:
        return -logits.abs()
    top2 = logits.topk(k=2, dim=1).values
    return -(top2[:, 0:1] - top2[:, 1:2]).abs()


def get_uncertain_point_coords_with_randomness(logits, num_points, oversample_ratio=3.0,
                                                importance_sample_ratio=0.75):
    """Выбирает наиболее неопределённые точки плюс случайные точки."""
    n = logits.shape[0]
    num_candidates = max(int(num_points * oversample_ratio), num_points)
    candidate_coords = torch.rand(n, num_candidates, 2, device=logits.device)
    candidate_logits = point_sample(logits, candidate_coords)
    uncertainty = calculate_uncertainty(candidate_logits)
    num_important = int(num_points * importance_sample_ratio)
    num_random = num_points - num_important
    indices = uncertainty[:, 0].topk(num_important, dim=1).indices
    important_coords = candidate_coords.gather(1, indices.unsqueeze(-1).expand(-1, -1, 2))
    random_coords = torch.rand(n, num_random, 2, device=logits.device)
    return torch.cat([important_coords, random_coords], dim=1)
