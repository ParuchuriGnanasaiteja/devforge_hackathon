"""Physics-, heavy-rain-, and anti-blur-aware loss functions for MonsoonResNet."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_lat_weights_tensor(lat_deg: np.ndarray | None = None) -> torch.Tensor:
    if lat_deg is None:
        lat_deg = np.arange(6.5, 37.5 + 1e-9, 1.0)
    w = np.cos(np.deg2rad(lat_deg))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32).view(1, 1, len(lat_deg), 1)


def spatial_gradient_loss(pred: torch.Tensor, target: torch.Tensor, lat_w: torch.Tensor) -> torch.Tensor:
    """L1 penalty on spatial finite differences to prevent forecast blurring."""
    dx_p = pred[..., :, 1:] - pred[..., :, :-1]
    dx_t = target[..., :, 1:] - target[..., :, :-1]
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    loss_x = (torch.abs(dx_p - dx_t) * lat_w).mean()
    loss_y = (torch.abs(dy_p - dy_t) * lat_w[..., 1:, :]).mean()
    return 0.5 * (loss_x + loss_y)


def spatial_variance_floor_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    min_ratio: float = 0.75,
) -> torch.Tensor:
    """One-sided hinge penalizing spatial variance collapse below `min_ratio * target_var`."""
    vp = pred.flatten(-2).var(dim=-1, unbiased=False)
    vt = target.flatten(-2).var(dim=-1, unbiased=False)
    deficit = F.relu(min_ratio * vt - vp) / torch.clamp(vt, min=1e-4)
    return deficit.mean()


class MonsoonRolloutLoss(nn.Module):
    """Latitude-weighted Huber + heavy-rain weighting + gradient & variance-floor loss."""

    def __init__(
        self,
        channel_weights: list[float] | None = None,
        grad_weight: float = 0.20,
        var_weight: float = 0.08,
        var_min_ratio: float = 0.65,
        rain_thresh_norm: float | None = None,
        heavy_rain_boost: float = 2.0,
        huber_beta: float = 1.0,
    ):
        super().__init__()
        self.register_buffer("lat_w", make_lat_weights_tensor())
        cw = channel_weights or [1.0, 1.4, 1.0, 1.0, 1.0, 1.0]
        self.register_buffer("ch_w", torch.tensor(cw, dtype=torch.float32).view(1, 6, 1, 1))
        self.grad_weight = grad_weight
        self.var_weight = var_weight
        self.var_min_ratio = var_min_ratio
        self.rain_thresh_norm = rain_thresh_norm
        self.heavy_rain_boost = heavy_rain_boost
        self.huber_beta = huber_beta

    def forward(self, pred_seq: torch.Tensor, target_seq: torch.Tensor) -> torch.Tensor:
        """pred_seq, target_seq: [B, H, 6, 32, 36] in normalized space."""
        B, H, C, Lat, Lon = pred_seq.shape
        huber = F.smooth_l1_loss(pred_seq, target_seq, reduction="none", beta=self.huber_beta)
        w = self.lat_w.unsqueeze(1) * self.ch_w.unsqueeze(1)  # [1, 1, 6, 32, 1]
        if self.rain_thresh_norm is not None and self.heavy_rain_boost > 1.0:
            heavy = (target_seq[:, :, 1:2] >= self.rain_thresh_norm).float()
            tp_boost = 1.0 + (self.heavy_rain_boost - 1.0) * heavy
            w_full = w.expand(B, H, C, Lat, Lon).clone()
            w_full[:, :, 1:2] = w_full[:, :, 1:2] * tp_boost
            base_loss = (huber * w_full).mean()
        else:
            base_loss = (huber * w).mean()

        loss = base_loss
        if self.grad_weight > 0.0:
            loss = loss + self.grad_weight * spatial_gradient_loss(
                pred_seq.reshape(B * H, C, Lat, Lon),
                target_seq.reshape(B * H, C, Lat, Lon),
                self.lat_w,
            )
        if self.var_weight > 0.0:
            loss = loss + self.var_weight * spatial_variance_floor_loss(pred_seq, target_seq, min_ratio=self.var_min_ratio)
        return loss
