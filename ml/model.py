"""Lightweight physics-aware Residual ConvNet for 32x36 daily climate forecasting.

Designed for CPU speed (<25ms per 10-step rollout) and local-to-regional
advection (dilations=(1,2,1,1) without global pooling/spatial norm so Day-1
shocks remain >=60% localized while propagating across Days 4-8).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DTHETA = 2.0 * math.pi / 365.0
COS_D = math.cos(DTHETA)
SIN_D = math.sin(DTHETA)


def compute_fourier_basis(doy_sincos: torch.Tensor, k_harm: int = 4) -> torch.Tensor:
    """Build [B, 1 + 2*k_harm] smooth seasonal harmonics from [B, 2] (sin, cos)."""
    s1 = doy_sincos[:, 0]
    c1 = doy_sincos[:, 1]
    cols = [torch.ones_like(s1)]
    sk, ck = s1, c1
    for _ in range(k_harm):
        cols.extend([sk, ck])
        sk, ck = sk * c1 + ck * s1, ck * c1 - sk * s1
    return torch.stack(cols, dim=1)


def fit_fourier_climatology(
    train_norm: np.ndarray,
    train_doy_sincos: np.ndarray,
    k_harm: int = 4,
) -> np.ndarray:
    """Fit [1 + 2*k_harm, 6, 32, 36] seasonal Fourier harmonics strictly on training data."""
    with torch.no_grad():
        sc_t = torch.from_numpy(np.asarray(train_doy_sincos, dtype=np.float32))
        basis = compute_fourier_basis(sc_t, k_harm=k_harm).numpy().astype(np.float64)
    y = train_norm.reshape(len(train_norm), -1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    return coef.reshape((1 + 2 * k_harm,) + train_norm.shape[1:]).astype(np.float32)


def _step_doy_tensor(doy_sc: torch.Tensor, steps: int) -> torch.Tensor:
    """Rotate [B, 2] [sin, cos] by `steps` days (+1 or -1)."""
    angle = steps * DTHETA
    c_a, s_a = math.cos(angle), math.sin(angle)
    s, c = doy_sc[:, 0], doy_sc[:, 1]
    return torch.stack([s * c_a + c * s_a, c * c_a - s * s_a], dim=1)


def compute_physics_features(total_t: torch.Tensor, anom_t: torch.Tensor) -> torch.Tensor:
    """Compute strictly local 3x3 central finite-difference atmospheric dynamics features [B, 8, H, W].

    Channels: divergence, relative vorticity, total moisture advection, total thermal advection,
    meridional/zonal MSL pressure gradients, anomaly wind divergence, anomaly moisture advection.
    """
    tp = F.pad(total_t, (1, 1, 1, 1), mode="replicate")
    ap = F.pad(anom_t, (1, 1, 1, 1), mode="replicate")

    def grad_xy(padded: torch.Tensor, ch: int) -> tuple[torch.Tensor, torch.Tensor]:
        dx = 0.5 * (padded[:, ch : ch + 1, 1:-1, 2:] - padded[:, ch : ch + 1, 1:-1, :-2])
        dy = 0.5 * (padded[:, ch : ch + 1, 2:, 1:-1] - padded[:, ch : ch + 1, :-2, 1:-1])
        return dx, dy

    u, v = total_t[:, 2:3], total_t[:, 3:4]
    au, av = anom_t[:, 2:3], anom_t[:, 3:4]

    du_dx, du_dy = grad_xy(tp, 2)
    dv_dx, dv_dy = grad_xy(tp, 3)
    dT_dx, dT_dy = grad_xy(tp, 0)
    dp_dx, dp_dy = grad_xy(tp, 4)
    dq_dx, dq_dy = grad_xy(tp, 5)
    dau_dx, _ = grad_xy(ap, 2)
    _, dav_dy = grad_xy(ap, 3)

    div = du_dx + dv_dy
    vort = dv_dx - du_dy
    adv_q = -(u * dq_dx + v * dq_dy)
    adv_T = -(u * dT_dx + v * dT_dy)
    anom_div = dau_dx + dav_dy
    anom_adv_q = -(au * dq_dx + av * dq_dy)

    feats = torch.cat([div, vort, adv_q, adv_T, dp_dx, dp_dy, anom_div, anom_adv_q], dim=1)
    return torch.tanh(feats * 0.5)


def compute_physics_features_v2(
    total_t: torch.Tensor,
    anom_t: torch.Tensor,
    phys_offsets: torch.Tensor,
) -> torch.Tensor:
    """Enhanced strictly local 3x3 physical advection, vorticity, and moisture flux convergence [B, 13, H, W].

    Uses training mean/std offsets (u_p = u_norm + mean_u/std_u, q_p = max(0, q_norm + mean_q/std_q))
    so advection has true physical sign and moisture flux convergence -div(q V) scales with positive humidity.
    """
    tp = F.pad(total_t, (1, 1, 1, 1), mode="replicate")
    ap = F.pad(anom_t, (1, 1, 1, 1), mode="replicate")

    def grad_xy(padded: torch.Tensor, ch: int) -> tuple[torch.Tensor, torch.Tensor]:
        dx = 0.5 * (padded[:, ch : ch + 1, 1:-1, 2:] - padded[:, ch : ch + 1, 1:-1, :-2])
        dy = 0.5 * (padded[:, ch : ch + 1, 2:, 1:-1] - padded[:, ch : ch + 1, :-2, 1:-1])
        return dx, dy

    u_p = total_t[:, 2:3] + phys_offsets[2]
    v_p = total_t[:, 3:4] + phys_offsets[3]
    q_p = torch.clamp(total_t[:, 5:6] + phys_offsets[5], min=0.0)
    au, av = anom_t[:, 2:3], anom_t[:, 3:4]

    du_dx, du_dy = grad_xy(tp, 2)
    dv_dx, dv_dy = grad_xy(tp, 3)
    dT_dx, dT_dy = grad_xy(tp, 0)
    dp_dx, dp_dy = grad_xy(tp, 4)
    dq_dx, dq_dy = grad_xy(tp, 5)
    dau_dx, dau_dy = grad_xy(ap, 2)
    dav_dx, dav_dy = grad_xy(ap, 3)

    div = du_dx + dv_dy
    vort = dv_dx - du_dy
    adv_q = -(u_p * dq_dx + v_p * dq_dy)
    mfc_q = 0.5 * (adv_q - q_p * div)
    adv_T = -(u_p * dT_dx + v_p * dT_dy)
    anom_div = dau_dx + dav_dy
    anom_vort = dav_dx - dau_dy
    anom_adv_q = -(au * dq_dx + av * dq_dy)
    anom_mfc_q = -0.5 * (q_p * anom_div)
    adv_u = -(u_p * du_dx + v_p * du_dy)
    adv_v = -(u_p * dv_dx + v_p * dv_dy)

    feats = torch.cat(
        [div, vort, adv_q, mfc_q, adv_T, dp_dx, dp_dy, anom_div, anom_vort, anom_adv_q, anom_mfc_q, adv_u, adv_v],
        dim=1,
    )
    return torch.tanh(feats * 0.5)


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


class TemporalGatedFusion(nn.Module):
    """Lightweight 1x1 gated fusion extracting temporal dynamics from 3-day anomalies & tendencies."""

    def __init__(self, n_dyn: int = 6, out_channels: int = 12):
        super().__init__()
        in_ch = 5 * n_dyn  # [x_{t-2}, x_{t-1}, x_t, x_t - x_{t-1}, x_{t-1} - x_{t-2}]
        self.proj = nn.Conv2d(in_ch, out_channels, kernel_size=1)
        self.gate = nn.Conv2d(in_ch, out_channels, kernel_size=1)

    def forward(self, hist_anom: torch.Tensor, dx1: torch.Tensor, dx2: torch.Tensor) -> torch.Tensor:
        t_cat = torch.cat([hist_anom[:, 0], hist_anom[:, 1], hist_anom[:, 2], dx1, dx2], dim=1)
        return F.silu(self.proj(t_cat)) * torch.sigmoid(self.gate(t_cat))


class LocalMultiScaleUNetBackbone(nn.Module):
    """2-level local multi-scale UNet (32x36 <-> 16x18) with zero global pooling."""

    def __init__(self, in_channels: int, hidden_dim: int = 48, out_channels: int = 6, mid_dilation: int = 2):
        super().__init__()
        h2 = int(round(hidden_dim * 1.5))
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
        )
        self.enc1 = LocalResBlock(hidden_dim, dilation=1)
        self.down = nn.AvgPool2d(kernel_size=2, stride=2)
        self.down_proj = nn.Sequential(nn.Conv2d(hidden_dim, h2, kernel_size=1), nn.SiLU())
        self.mid1 = LocalResBlock(h2, dilation=1)
        self.mid2 = LocalResBlock(h2, dilation=mid_dilation)
        self.up_proj = nn.Sequential(nn.Conv2d(hidden_dim + h2, hidden_dim, kernel_size=1), nn.SiLU())
        self.dec1 = LocalResBlock(hidden_dim, dilation=1)
        self.dec2 = LocalResBlock(hidden_dim, dilation=1)
        self.head = nn.Conv2d(hidden_dim, out_channels, kernel_size=3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.enc1(self.stem(x))
        mid = self.mid2(self.mid1(self.down_proj(self.down(enc))))
        up = F.interpolate(mid, size=enc.shape[-2:], mode="bilinear", align_corners=False)
        dec = self.dec2(self.dec1(self.up_proj(torch.cat([enc, up], dim=1))))
        return self.head(dec)


class MonsoonPhysicsNet(nn.Module):
    """Seasonal-anomaly physics-aware model supporting local ResNet or Multi-Scale UNet backbones."""

    def __init__(
        self,
        t_in: int = 3,
        n_dyn: int = 6,
        n_static: int = 2,
        n_time: int = 2,
        n_coord: int = 2,
        hidden_dim: int = 48,
        dilations: list[int] | tuple[int, ...] = (1, 2, 2, 1),
        k_harm: int = 4,
        backbone: str = "unet",
        use_anomaly_space: bool = True,
        use_temporal_gate: bool = True,
        use_physics_features: bool = True,
        use_anom_decay: bool = False,
        mid_dilation: int = 2,
        clim_fourier: np.ndarray | None = None,
        physics_version: int = 1,
        phys_offsets: np.ndarray | list[float] | None = None,
    ):
        super().__init__()
        self.t_in = t_in
        self.n_dyn = n_dyn
        self.k_harm = k_harm
        self.backbone_name = backbone
        self.use_anomaly_space = use_anomaly_space
        self.use_temporal_gate = use_temporal_gate
        self.use_physics_features = use_physics_features
        self.use_anom_decay = use_anom_decay
        self.physics_version = int(physics_version)

        init_coef = (
            torch.from_numpy(np.asarray(clim_fourier, dtype=np.float32))
            if clim_fourier is not None
            else torch.zeros((1 + 2 * k_harm, n_dyn, 32, 36), dtype=torch.float32)
        )
        self.register_buffer("clim_fourier", init_coef)

        # Input channel count: hist (18) + dx1 (6) + dx2 (6) + optional temp_gate (12) +
        # optional physics (8 for v1, 13 for v2) + optional clim_nxt (6) + static (2) + doy (2) + coord (2)
        in_channels = t_in * n_dyn + 2 * n_dyn + n_static + n_time + n_coord
        if use_anomaly_space:
            in_channels += n_dyn  # clim_nxt seasonal background
        if use_temporal_gate:
            self.temp_fusion = TemporalGatedFusion(n_dyn=n_dyn, out_channels=12)
            in_channels += 12
        if use_physics_features:
            if self.physics_version >= 2:
                off = (
                    torch.from_numpy(np.asarray(phys_offsets, dtype=np.float32))
                    if phys_offsets is not None
                    else torch.zeros((n_dyn,), dtype=torch.float32)
                )
                self.register_buffer("phys_offsets", off)
                in_channels += 13
            else:
                in_channels += 8

        if use_anom_decay:
            # Initialize retention near 0.96 (logit ~ 3.2) so anomalies do not die prematurely
            self.anom_decay_logit = nn.Parameter(torch.full((1, n_dyn, 1, 1), 3.2))

        if backbone == "unet":
            self.net = LocalMultiScaleUNetBackbone(
                in_channels, hidden_dim=hidden_dim, out_channels=n_dyn, mid_dilation=mid_dilation
            )
        elif backbone == "resnet":
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
                nn.SiLU(),
            )
            self.blocks = nn.Sequential(*[LocalResBlock(hidden_dim, dilation=int(d)) for d in dilations])
            self.head = nn.Conv2d(hidden_dim, n_dyn, kernel_size=3, padding=1, padding_mode="replicate")
            nn.init.zeros_(self.head.bias)
            nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def _clim_at(self, doy_sc: torch.Tensor) -> torch.Tensor:
        basis = compute_fourier_basis(doy_sc, k_harm=self.k_harm)
        return torch.einsum("bk,kchw->bchw", basis, self.clim_fourier)

    def forward(
        self,
        hist_norm: torch.Tensor,     # [B, 3, 6, 32, 36]
        static_norm: torch.Tensor,   # [B, 2, 32, 36]
        doy_sincos: torch.Tensor,    # [B, 2]
        coord_grid: torch.Tensor,    # [B, 2, 32, 36]
    ) -> torch.Tensor:
        b, _, _, h, w = hist_norm.shape
        if self.use_anomaly_space:
            doy_m1 = _step_doy_tensor(doy_sincos, -1)
            doy_m2 = _step_doy_tensor(doy_sincos, -2)
            doy_p1 = _step_doy_tensor(doy_sincos, 1)
            clim_hist = torch.stack(
                [self._clim_at(doy_m2), self._clim_at(doy_m1), self._clim_at(doy_sincos)], dim=1
            )
            clim_nxt = self._clim_at(doy_p1)
            state_seq = hist_norm - clim_hist
        else:
            clim_nxt = None
            state_seq = hist_norm

        x_t = state_seq[:, -1]
        dx1 = state_seq[:, -1] - state_seq[:, -2]
        dx2 = state_seq[:, -2] - state_seq[:, -3]
        parts = [state_seq.reshape(b, self.t_in * self.n_dyn, h, w), dx1, dx2]

        if self.use_temporal_gate:
            parts.append(self.temp_fusion(state_seq, dx1, dx2))
        if self.use_physics_features:
            if getattr(self, "physics_version", 1) >= 2:
                parts.append(compute_physics_features_v2(hist_norm[:, -1], x_t, self.phys_offsets))
            else:
                parts.append(compute_physics_features(hist_norm[:, -1], x_t))
        if clim_nxt is not None:
            parts.append(clim_nxt)

        doy_map = doy_sincos[:, :, None, None].expand(b, 2, h, w)
        parts.extend([static_norm, doy_map, coord_grid])
        x_in = torch.cat(parts, dim=1)

        if self.backbone_name == "unet":
            delta = self.net(x_in)
        else:
            delta = self.head(self.blocks(self.stem(x_in)))

        if self.use_anom_decay:
            alpha = torch.sigmoid(self.anom_decay_logit)
            nxt_state = alpha * x_t + delta
        else:
            nxt_state = x_t + delta

        return (clim_nxt + nxt_state) if clim_nxt is not None else nxt_state
