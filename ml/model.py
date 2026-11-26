"""Lightweight physics-aware Residual ConvNet for 32x36 daily climate forecasting.

Designed for CPU speed (<25ms per 10-step rollout) and local-to-regional
advection (dilations=(1,2,1,1) without global pooling/spatial norm so Day-1
shocks remain >=60% localized while propagating across Days 4-8).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LocalResBlock(nn.Module):
    """Local 3x3 residual block (configurable dilation) with learnable residual scaling."""

    def __init__(self, channels: int, dilation: int = 1, init_scale: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, padding_mode="replicate"
        )
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, dilation=1, padding_mode="replicate"
        )
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.act(self.conv1(x)))
        return x + self.scale * out


class MonsoonResNet(nn.Module):
    """Predicts next-day normalized climate delta from 3-day history + static + seasonal + coords."""

    def __init__(
        self,
        t_in: int = 3,
        n_dyn: int = 6,
        n_static: int = 2,
        n_time: int = 2,
        n_coord: int = 2,
        hidden_dim: int = 48,
        num_blocks: int = 4,
        dilations: list[int] | tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.t_in = t_in
        self.n_dyn = n_dyn
        in_channels = t_in * n_dyn + n_static + n_time + n_coord
        if dilations is None:
            dilations = [1] * num_blocks

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[LocalResBlock(hidden_dim, dilation=int(d)) for d in dilations])
        self.head = nn.Conv2d(hidden_dim, n_dyn, kernel_size=3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)

    def forward(
        self,
        hist_norm: torch.Tensor,     # [B, 3, 6, 32, 36]
        static_norm: torch.Tensor,   # [B, 2, 32, 36]
        doy_sincos: torch.Tensor,    # [B, 2]
        coord_grid: torch.Tensor,    # [B, 2, 32, 36]
    ) -> torch.Tensor:
        b, _, _, h, w = hist_norm.shape
        dyn_flat = hist_norm.reshape(b, self.t_in * self.n_dyn, h, w)
        doy_map = doy_sincos[:, :, None, None].expand(b, 2, h, w)
        x = torch.cat([dyn_flat, static_norm, doy_map, coord_grid], dim=1)
        feat = self.blocks(self.stem(x))
        delta = self.head(feat)
        return hist_norm[:, -1] + delta
