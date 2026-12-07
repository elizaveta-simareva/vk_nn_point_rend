"""Transformer encoder для высокоуровневых признаков ResNet-101.

Блок подключается после res5 и до FPN. Он сохраняет форму входного тензора,
поэтому существующие FPN, SemanticFPN и PointRend не требуют изменений.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Res5Transformer(nn.Module):
    """Компактный global Transformer для карты признаков ResNet res5.

    Input:  [B, 2048, H, W]
    Output: [B, 2048, H, W]

    ResNet остаётся отдельным ImageNet-предобученным backbone.
    Параметры Transformer и его позиционное кодирование обучаются на задаче
    сегментации Oxford-IIIT Pet.
    """

    def __init__(
        self,
        in_channels=2048,
        embed_dim=256,
        num_heads=8,
        depth=2,
        mlp_ratio=4.0,
        dropout=0.1,
        base_grid_size=16,
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) должен делиться на num_heads ({num_heads})."
            )

        self.input_projection = nn.Conv2d(
            in_channels, embed_dim, kernel_size=1, bias=False
        )

        # Обучаемое двумерное позиционное кодирование.
        self.position_embedding = nn.Parameter(
            torch.zeros(1, embed_dim, base_grid_size, base_grid_size)
        )
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
            norm=nn.LayerNorm(embed_dim),
        )

        self.output_projection = nn.Conv2d(
            embed_dim, in_channels, kernel_size=1, bias=False
        )

        # Малый residual scale позволяет начать с почти неизменённых
        # предобученных признаков ResNet, но градиенты проходят через
        # Transformer уже с первой итерации.
        self.residual_scale = nn.Parameter(torch.tensor(1e-3))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                f"Ожидался тензор [B,C,H,W], получена форма {tuple(x.shape)}."
            )

        identity = x
        x = self.input_projection(x)

        batch_size, channels, height, width = x.shape

        position = F.interpolate(
            self.position_embedding,
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )

        # [B, C, H, W] -> [B, H*W, C]
        tokens = x.flatten(2).transpose(1, 2)
        position = position.flatten(2).transpose(1, 2)
        tokens = tokens + position

        tokens = self.encoder(tokens)

        # [B, H*W, C] -> [B, C, H, W]
        x = tokens.transpose(1, 2).reshape(
            batch_size, channels, height, width
        )
        x = self.output_projection(x)

        # Residual connection сохраняет исходную размерность ResNet.
        return identity + self.residual_scale * x
