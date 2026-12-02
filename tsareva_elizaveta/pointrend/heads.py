"""
головы PointRend для семантической сегментации

Размерности для входа (B, 3, 512, 512), num_classes=2:
P2..P5                   -> (B, 256, 128/64/32/16, ...)        # бэкбон
SemanticFPNHead (coarse) -> (B, 2, 128, 128)   stride 4        # грубая голова
point_sample(P2)         -> (B, 256, P)                        # fine-признаки только с P2
StandardPointHead        -> (B, 2, P)
инференс (subdivision):  128 -> 256 -> 512  (полный размер входа)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import coarse_sem_seg_loss, point_loss


# ======================================================================
# 1. Точечное сэмплирование
# ======================================================================

def point_sample(input, point_coords, mode='bilinear', align_corners=False):
    """Берет признаки из карты (N, C, H, W) в заданных точках

    point_coords: (N, P, 2) - координаты в [0,1]^2: (0,0) левый верх, (1,1) правый низ
    Возвращает:   (N, C, P) - билинейная интерполяция  (п. 3 статьи)

    Обёртка над F.grid_sample: координаты [0,1] -> [-1,1] (2*x-1),
    сетка (N, P, 2) -> (N, P, 1, 2).
    """
    add_dim = False
    if point_coords.dim() == 3:  # (N, P, 2)
        add_dim = True
        point_coords = point_coords.unsqueeze(2)  # (N, P, 1, 2)

    output = F.grid_sample(input, 2.0 * point_coords - 1.0,
                           mode=mode, align_corners=align_corners)  # (N, C, P, 1)

    if add_dim:
        output = output.squeeze(3)  # (N, C, P)
    return output


def calculate_uncertainty(sem_seg_logits):
    """Неуверенность предсказания: разность top-2 логитов (п. 5 статьи)

    sem_seg_logits: (N, C, H, W) -> (N, 1, H, W)
    Чем БЛИЖЕ к нулю (т.е. больше, т.к. значения <= 0), тем меньше разрыв
    между лучшим и вторым классом, тем неувереннее модель. Такие точки
    обычно лежат на границах
    """
    top2_scores = torch.topk(sem_seg_logits, k=2, dim=1)[0]   # (N, 2, H, W)
    return (top2_scores[:, 1] - top2_scores[:, 0]).unsqueeze(1)


def get_uncertain_point_coords_with_randomness(
    coarse_logits, uncertainty_func, num_points,
    oversample_ratio, importance_sample_ratio
):
    """Выбрать точки для ОБУЧЕНИЯ (стратегия п. 3.1: over-generation + importance + coverage)

    1) k*N случайных точек (k = oversample_ratio)
    2) неуверенность по ГРУБОМУ предсказанию в этих точках (не по всей сетке)
    3) beta*N самых неуверенных (importance) + (1-beta)*N случайных (coverage)
    Случайные точки не дают голове приспособиться только к неуверенным местам

    coarse_logits: (N, C, H, W) -> point_coords: (N, P, 2) в [0,1]^2.
    """
    assert oversample_ratio >= 1
    assert 0 <= importance_sample_ratio <= 1

    N = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)  # k*N

    # шаг 1: случайные точки и грубое предсказание в них
    point_coords = torch.rand(N, num_sampled, 2, device=coarse_logits.device)
    point_logits = point_sample(coarse_logits, point_coords)  # (N, C, kN)

    # шаг 2: неуверенность именно в сэмплированных точках
    point_uncertainties = uncertainty_func(point_logits)  # (N, 1, kN)

    # шаг 3: разделение beta*N важных + (1-beta)*N случайных
    num_uncertain_points = int(importance_sample_ratio * num_points)
    num_random_points = num_points - num_uncertain_points

    idx = torch.topk(point_uncertainties[:, 0, :],
                     k=num_uncertain_points, dim=1)[1]  # (N, beta*N)

    # координаты лежат плоским тензором (N*kN, 2) сдвиг индексов для картинки i
    shift = num_sampled * torch.arange(N, dtype=torch.long,
                                       device=coarse_logits.device)
    idx = idx + shift[:, None]

    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(
        N, num_uncertain_points, 2)

    if num_random_points > 0:
        random_coords = torch.rand(N, num_random_points, 2,
                                   device=coarse_logits.device)
        point_coords = torch.cat([point_coords, random_coords], dim=1)

    return point_coords  # (N, P, 2)


def get_uncertain_point_coords_on_grid(uncertainty_map, num_points):
    """Выбирает P самых неуверенных узлов сетки (инференс, subdivision).

    uncertainty_map: (N, 1, H, W).
    Возвращает:
    point_indices: (N, P) - индексы в развёрнутой сетке H*W (для scatter_);
    point_coords:  (N, P, 2) - координаты ЦЕНТРОВ ячеек в [0,1]^2.
    """
    N, _, H, W = uncertainty_map.shape
    h_step = 1.0 / H
    w_step = 1.0 / W

    num_points = min(H * W, num_points)  # не больше числа узлов сетки

    point_indices = torch.topk(uncertainty_map.view(N, H * W),
                               k=num_points, dim=1)[1]  # (N, P)

    # центр ячейки с индексом (row, col): x = (col + 0.5) * w_step, y = (row + 0.5) * h_step
    point_coords = torch.zeros(N, num_points, 2, dtype=torch.float,
                               device=uncertainty_map.device)
    point_coords[:, :, 0] = w_step / 2.0 + (point_indices % W).float() * w_step
    point_coords[:, :, 1] = h_step / 2.0 + (point_indices // W).float() * h_step

    return point_indices, point_coords


# ======================================================================
# 2. Грубая голова: SemanticFPN
# ======================================================================

class SemanticFPNHead(nn.Module):
    """Грубая голова SemanticFPN (coarse head PointRend): выход в 1/4 входа

    У каждого уровня FPN свой conv3x3->GN->ReLU (+Upsample x2 после
    каждого блока, пока stride уровня != common_stride). Все уровни приводятся
    к размеру common_stride и СКЛАДЫВАЮТСЯ, затем 1x1-предиктор

    Для входа 512x512: P2 -> 1 блок (128x128); P3 -> блок+x2+блок (64->128);
    P4 -> блок+x2+блок+x2+блок (32->128); P5 -> 4 блока (16->128).
    Выход: (B, num_classes, 128, 128).
    """
    # stride каждого уровня FPN относительно входа
    STRIDES = {'P2': 4, 'P3': 8, 'P4': 16, 'P5': 32}

    def __init__(self, in_features=('P2', 'P3', 'P4', 'P5'),
                 fpn_channels=256, conv_dims=128, num_classes=2,
                 common_stride=4, norm_groups=32):
        super().__init__()
        self.in_features = in_features
        self.common_stride = common_stride

        self.scale_heads = nn.ModuleDict()
        for name in in_features:
            stride = self.STRIDES[name]
            # длина подъёмника: log2(stride) - log2(common_stride), минимум 1 блок
            head_length = max(1, int(math.log2(stride))
                                 - int(math.log2(common_stride)))
            ops, in_ch = [], fpn_channels
            for _ in range(head_length):
                ops += [
                    nn.Conv2d(in_ch, conv_dims, kernel_size=3, stride=1,
                              padding=1, bias=False),
                    nn.GroupNorm(norm_groups, conv_dims),
                    nn.ReLU(inplace=True),
                ]
                in_ch = conv_dims
                if stride != common_stride:
                    # апсемпл x2 после каждого блока, пока не догнали common_stride
                    ops.append(nn.Upsample(scale_factor=2, mode='bilinear',
                                           align_corners=False))
            self.scale_heads[name] = nn.Sequential(*ops)
            for m in self.scale_heads[name]:
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                            nonlinearity='relu')

        # 1x1-предиктор: conv_dims каналов -> логиты классов
        self.predictor = nn.Conv2d(conv_dims, num_classes, kernel_size=1)
        nn.init.kaiming_normal_(self.predictor.weight, mode='fan_out',
                                nonlinearity='relu')

    def forward(self, features):
        # сложение уровней одинакового размера
        x = None
        for name in self.in_features:                    # P2, P3, P4, P5
            h = self.scale_heads[name](features[name])   # (B, 128, H/4, W/4)
            x = h if x is None else x + h
        return self.predictor(x)                         # (B, C, H/4, W/4)


# ======================================================================
# 3. Point head: MLP над точками
# ======================================================================

class StandardPointHead(nn.Module):
    """MLP предсказывает класс точки по fine-признакам + грубому логиту

    Реализован Conv1d k=1: один и те же веса для всех точек (shared weights,
    как у PointNet - п. 3.2 статьи).

    Вход:
    fine_grained_features: (B, 256, P) - признаки P2, сэмплированные в точках
    coarse_features:       (B, C,   P) - грубые логиты в тех же точках
    Выход: (B, C, P).

    Архитектура (п. 4 статьи): 3 FC-слоя по 256 каналов, ReLU, без нормализации;
    на вход каждого слоя дописываются K грубых логитов (coarse_pred_each_layer).
    Инициализация: FC - MSRA, predictor - N(0, 0.001) (как в коде detectron2)
    """

    def __init__(self, num_fine_channels, num_classes,
                 fc_dim=256, num_fc=3, coarse_pred_each_layer=True):
        super().__init__()
        self.coarse_pred_each_layer = coarse_pred_each_layer

        fc_dim_in = num_fine_channels + num_classes  # 256 + K

        self.fc_layers = nn.ModuleList()
        for k in range(num_fc):
            fc = nn.Conv1d(fc_dim_in, fc_dim, kernel_size=1, bias=True)
            nn.init.kaiming_normal_(fc.weight, mode='fan_out',
                                    nonlinearity='relu')
            self.fc_layers.append(fc)
            # следующему слою: 256 каналов (+ K грубых логитов ещё раз)
            fc_dim_in = fc_dim + (num_classes if coarse_pred_each_layer else 0)

        self.predictor = nn.Conv1d(fc_dim_in, num_classes, kernel_size=1)
        nn.init.normal_(self.predictor.weight, std=0.001)
        nn.init.constant_(self.predictor.bias, 0)

    def forward(self, fine_grained_features, coarse_features):
        x = torch.cat((fine_grained_features, coarse_features), dim=1)  # (B, 256+C, P)
        for layer in self.fc_layers:
            x = F.relu(layer(x))  # (B, 256, P)
            if self.coarse_pred_each_layer:
                x = torch.cat((x, coarse_features), dim=1)
        return self.predictor(x)  # (B, C, P)


# ======================================================================
# 4. Голова PointRend целиком: coarse + point
# ======================================================================

class PointRendSemSegHead(nn.Module):
    """Сборка: грубая голова (SemanticFPN) + point head

    Гиперпараметры - из конфига PointRend для семантической сегментации:
    train_num_points=2048, oversample_ratio=3, importance_sample_ratio=0.75
    subdivision_steps=2, subdivision_num_points=8192

    forward(features, targets):
    self.training=True  -> (None, {'loss_sem_seg_coarse', 'loss_sem_seg_point'})
    self.training=False -> (sem_seg_logits (B, C, H, W) полного разрешения, {})
    """

    def __init__(self, num_classes=2, fpn_channels=256,
                 coarse_in_features=('P2', 'P3', 'P4', 'P5'),
                 point_in_features=('P2',),   # только P2 - §5 статьи
                 train_num_points=2048, oversample_ratio=3,
                 importance_sample_ratio=0.75,
                 subdivision_steps=2, subdivision_num_points=8192,
                 fc_dim=256, num_fc=3, coarse_pred_each_layer=True):
        super().__init__()
        self.num_classes = num_classes
        self.point_in_features = point_in_features
        self.common_stride = 4   # разрешение грубой головы = 1/4 входа

        self.coarse_head = SemanticFPNHead(coarse_in_features, fpn_channels,
                                           num_classes=num_classes)

        # fine-признаки: fpn_channels с каждого уровня point_in_features (только P2 -> 256)
        num_fine_channels = fpn_channels * len(point_in_features)
        self.point_head = StandardPointHead(num_fine_channels, num_classes,
                                            fc_dim=fc_dim, num_fc=num_fc,
                                            coarse_pred_each_layer=coarse_pred_each_layer)

        self.train_num_points = train_num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.subdivision_steps = subdivision_steps
        self.subdivision_num_points = subdivision_num_points

    def forward(self, features, targets=None):
        coarse_logits = self.coarse_head(features)  # (B, C, H/4, W/4)

        if self.training:
            return None, self._forward_train(features, coarse_logits, targets)
        else:
            return self._forward_inference(features, coarse_logits), {}

    #  обучение

    def _forward_train(self, features, coarse_logits, targets):
        losses = {}

        # (1) потеря грубой головы: логиты (B,C,H/4,W/4) апсемплятся до полного
        # разрешения, CE с GT (B,H,W) полного разрешения
        losses['loss_sem_seg_coarse'] = coarse_sem_seg_loss(
            coarse_logits, targets, self.common_stride)

        # (2) point loss. Выбор точек недифференцируем - под torch.no_grad():
        with torch.no_grad():
            point_coords = get_uncertain_point_coords_with_randomness(
                coarse_logits, calculate_uncertainty,
                self.train_num_points, self.oversample_ratio,
                self.importance_sample_ratio)  # (B, P, 2)

        # признаки в выбранных точках: грубые логиты + fine-признаки P2
        coarse_features = point_sample(coarse_logits, point_coords)  # (B, C, P)
        fine_features = torch.cat(
            [point_sample(features[name], point_coords)
             for name in self.point_in_features], dim=1)  # (B, 256, P)

        point_logits = self.point_head(fine_features, coarse_features)  # (B, C, P)

        # подписи точек из GT полного разрешения; nearest метки нельзя
        # интерполировать билинеарно
        with torch.no_grad():
            point_targets = point_sample(
                targets.unsqueeze(1).float(), point_coords,
                mode='nearest').squeeze(1).long()  # (B, P)

        losses['loss_sem_seg_point'] = point_loss(point_logits, point_targets)
        return losses

    #  инференс (subdivision, «рендеринг» маски)

    @torch.no_grad()
    def _forward_inference(self, features, coarse_logits):
        # subdivision_steps раз удваиваем разрешение, на каждом шаге пересчитываем
        # только самые неуверенные узлы новой сетки, остальное - билинейная интерполяция
        # Для входа 512: 128 -> 256 -> 512
        sem_seg_logits = coarse_logits.clone()  # (B, C, H/4, W/4)

        for _ in range(self.subdivision_steps):
            # 1) удвоить разрешение (остальные узлы пока интерполяция)
            sem_seg_logits = F.interpolate(sem_seg_logits, scale_factor=2,
                                           mode='bilinear',
                                           align_corners=False)

            # 2) самые неуверенные узлы новой сетки
            uncertainty_map = calculate_uncertainty(sem_seg_logits)  # (B, 1, H', W')
            point_indices, point_coords = get_uncertain_point_coords_on_grid(
                uncertainty_map, self.subdivision_num_points)  # (B, P), (B, P, 2)

            # 3) точечное предсказание: fine-признаки P2 + грубые логиты из
            # ПЕРВОНАЧАЛЬНОЙ coarse-маски
            coarse_features = point_sample(coarse_logits, point_coords)
            fine_features = torch.cat(
                [point_sample(features[name], point_coords)
                 for name in self.point_in_features], dim=1)
            point_logits = self.point_head(fine_features, coarse_features)  # (B, C, P)

            # 4) вставить точечные логиты вместо интерполированных (scatter_ по H'*W')
            B, C, H, W = sem_seg_logits.shape
            point_indices = point_indices.unsqueeze(1).expand(-1, C, -1)
            sem_seg_logits = (
                sem_seg_logits.reshape(B, C, H * W)
                .scatter_(2, point_indices, point_logits)
                .view(B, C, H, W)
            )

        return sem_seg_logits  # (B, C, H, W) - полный размер входа


# ======================================================================
# 5. Полная модель: бэкбон + голова
# ======================================================================

class PointRendSemSeg(nn.Module):
    """PointRend для семантической сегментации.

    forward(x, targets):
    обучение:  dict потерь {'loss_sem_seg_coarse', 'loss_sem_seg_point'}
    инференс:  логиты (B, C, H, W) полного разрешения
    """

    def __init__(self, num_classes=2, fpn_channels=256,
                 depth=50, pretrained=True, **head_kwargs):
        super().__init__()

        from backbone import ResNetFPNBackbone

        self.backbone = ResNetFPNBackbone(depth=depth,
                                          fpn_channels=fpn_channels,
                                          pretrained=pretrained)
        self.head = PointRendSemSegHead(num_classes=num_classes,
                                        fpn_channels=fpn_channels,
                                        **head_kwargs)

    def forward(self, x, targets=None):
        features = self.backbone(x)  # {'P2'..'P5'}
        logits, losses = self.head(features, targets)
        return losses if self.training else logits
