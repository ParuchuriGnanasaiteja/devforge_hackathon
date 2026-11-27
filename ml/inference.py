"""Pure-CPU deterministic inference module for MonsoonVerse (repo_scan safe)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ml.model import MonsoonPhysicsNet, MonsoonResNet

LAT_MIN, LAT_MAX = 6.5, 37.5
LON_MIN, LON_MAX = 65.5, 100.5
NLAT, NLON, NC, T_IN = 32, 36, 6, 3
DTHETA = 2.0 * math.pi / 365.0
COS_D = math.cos(DTHETA)
SIN_D = math.sin(DTHETA)


def make_coord_grid() -> np.ndarray:
    """Normalized [-1, 1] lat/lon coordinate channels [2, 32, 36]."""
    lat = np.linspace(-1.0, 1.0, NLAT, dtype=np.float32)
    lon = np.linspace(-1.0, 1.0, NLON, dtype=np.float32)
    lat_g, lon_g = np.meshgrid(lat, lon, indexing="ij")
    return np.stack([lat_g, lon_g], axis=0).astype(np.float32)


def advance_doy_sincos(sin_v: float, cos_v: float) -> tuple[float, float]:
    """Rotate [sin(theta), cos(theta)] forward by +1 day (2*pi/365)."""
    return (sin_v * COS_D + cos_v * SIN_D, cos_v * COS_D - sin_v * SIN_D)


def _assert_no_bools_in_sequence(obj: object, name: str) -> None:
    """Reject Python or NumPy booleans nested inside Python sequences before float coercion."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (bool, np.bool_)):
            raise ValueError(f"{name} must contain numeric values, not booleans")
        if isinstance(cur, np.ndarray) and np.issubdtype(cur.dtype, np.bool_):
            raise ValueError(f"{name} must contain numeric values, not booleans")
        if isinstance(cur, (list, tuple)):
            stack.extend(cur)


def _validate_numeric_array(
    value: object,
    expected_shape: tuple[int, ...],
    name: str,
    dtype: type = np.float32,
) -> np.ndarray:
    """Validate and copy a numeric ndarray or nested sequence with exact shape and finite entries."""
    if value is None or isinstance(value, (str, bytes, dict, set)):
        raise ValueError(f"{name} must be a numeric array or nested sequence of shape {expected_shape}")

    if isinstance(value, np.ndarray):
        raw = value
    else:
        _assert_no_bools_in_sequence(value, name)
        try:
            raw = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a valid nested numeric sequence: {exc}") from exc

    if raw.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {raw.shape}")
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{name} must contain numeric values, not booleans")
    if raw.dtype == object:
        for item in raw.flat:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.number)):
                raise ValueError(f"{name} contains non-numeric or boolean values")
    elif not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(f"{name} must have a real numeric dtype, got {raw.dtype}")

    try:
        arr = np.asarray(raw, dtype=dtype).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to {dtype.__name__}: {exc}") from exc

    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


class MonsoonPredictor:
    """Loads artifacts/model.pt, norm_stats.json, static_fields.npz once for fast CPU rollouts."""

    def __init__(self, artifacts_dir: str | Path = "artifacts"):
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        adir = Path(artifacts_dir)
        if not adir.is_absolute() and not adir.is_dir():
            adir = Path(__file__).resolve().parent.parent / artifacts_dir
        norm_path = adir / "norm_stats.json"
        static_path = adir / "static_fields.npz"
        ckpt_path = adir / "model.pt"

        if not norm_path.is_file():
            raise FileNotFoundError(f"Missing normalization stats: {norm_path}")
        if not static_path.is_file():
            raise FileNotFoundError(f"Missing static fields: {static_path}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing model weights: {ckpt_path}")

        norm_cfg = json.loads(norm_path.read_text())
        self.mean = np.asarray(norm_cfg["mean"], dtype=np.float32)
        self.std = np.asarray(norm_cfg["std"], dtype=np.float32)
        self.static_mean = np.asarray(norm_cfg["static_mean"], dtype=np.float32)
        self.static_std = np.asarray(norm_cfg["static_std"], dtype=np.float32)
        self.log1p_tp = bool(norm_cfg.get("log1p_tp", False))

        # Precompute physical validity bounds in normalized space (t2m in [233.15, 333.15] K, tp >= 0, tcwv >= 0)
        tp_zero_val = 0.0  # log1p(0) == 0 == 0
        self.tp_min_norm = float((tp_zero_val - float(self.mean[1])) / float(self.std[1]))
        self.t2m_min_norm = float((233.15 - float(self.mean[0])) / float(self.std[0]))
        self.t2m_max_norm = float((333.15 - float(self.mean[0])) / float(self.std[0]))
        self.tcwv_min_norm = float((0.0 - float(self.mean[5])) / float(self.std[5]))

        static_raw = np.load(static_path)["static"].astype(np.float32)
        static_norm = (static_raw - self.static_mean[:, None, None]) / self.static_std[:, None, None]
        self.static_t = torch.from_numpy(static_norm[None])  # [1, 2, 32, 36]
        self.coord_t = torch.from_numpy(make_coord_grid()[None])  # [1, 2, 32, 36]

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("model_config", {})
        arch = cfg.get("arch", "resnet")
        if arch == "physics_net":
            self.model = MonsoonPhysicsNet(
                t_in=cfg.get("t_in", T_IN),
                n_dyn=cfg.get("n_dyn", NC),
                n_static=cfg.get("n_static", 2),
                n_time=cfg.get("n_time", 2),
                n_coord=cfg.get("n_coord", 2),
                hidden_dim=cfg.get("hidden_dim", 48),
                dilations=cfg.get("dilations", (1, 2, 2, 1)),
                k_harm=cfg.get("k_harm", 4),
                backbone=cfg.get("backbone", "unet"),
                use_anomaly_space=cfg.get("use_anomaly_space", True),
                use_temporal_gate=cfg.get("use_temporal_gate", True),
                use_physics_features=cfg.get("use_physics_features", True),
                use_anom_decay=cfg.get("use_anom_decay", False),
                mid_dilation=cfg.get("mid_dilation", 2),
                physics_version=cfg.get("physics_version", 1),
            )
        else:
            self.model = MonsoonResNet(
                t_in=cfg.get("t_in", T_IN),
                n_dyn=cfg.get("n_dyn", NC),
                n_static=cfg.get("n_static", 2),
                n_time=cfg.get("n_time", 2),
                n_coord=cfg.get("n_coord", 2),
                hidden_dim=cfg.get("hidden_dim", 64),
                num_blocks=cfg.get("num_blocks", 4),
                dilations=cfg.get("dilations"),
            )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.model_name = ckpt.get("model_name", "MonsoonVerse-ResNet")

    def _normalize_phys(self, phys: np.ndarray) -> np.ndarray:
        arr = np.asarray(phys, dtype=np.float32).copy()
        if self.log1p_tp:
            arr[..., 1, :, :] = np.log1p(np.maximum(arr[..., 1, :, :], 0.0))
        view = (1,) * (arr.ndim - 3) + (NC, 1, 1)
        return ((arr - self.mean.reshape(view)) / self.std.reshape(view)).astype(np.float32)

    def _denormalize_norm(self, norm: np.ndarray) -> np.ndarray:
        arr = np.asarray(norm, dtype=np.float32)
        view = (1,) * (arr.ndim - 3) + (NC, 1, 1)
        out = arr * self.std.reshape(view) + self.mean.reshape(view)
        if self.log1p_tp:
            out[..., 1, :, :] = np.expm1(np.clip(out[..., 1, :, :], 0.0, 6.5))
        else:
            out[..., 1, :, :] = np.maximum(out[..., 1, :, :], 0.0)
        out[..., 0, :, :] = np.clip(out[..., 0, :, :], 233.15, 333.15)
        out[..., 5, :, :] = np.maximum(out[..., 5, :, :], 0.0)
        return out.astype(np.float32)

    @torch.inference_mode()
    def predict_rollout(
        self,
        init_states: np.ndarray,
        doy_sincos: Sequence[float],
        steps: int,
        perturbation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run deterministic physical-unit autoregressive rollout [steps, 6, 32, 36]."""
        hist_phys = _validate_numeric_array(
            init_states, (T_IN, NC, NLAT, NLON), "init_states", dtype=np.float32
        )
        doy_arr = _validate_numeric_array(doy_sincos, (2,), "doy_sincos", dtype=np.float64)

        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)):
            raise ValueError(f"steps must be an integer between 1 and 14, got {type(steps).__name__}")
        n_steps = int(steps)
        if n_steps < 1 or n_steps > 14:
            raise ValueError(f"steps must be between 1 and 14, got {n_steps}")

        if perturbation is not None:
            pert_arr = _validate_numeric_array(
                perturbation, (NC, NLAT, NLON), "perturbation", dtype=np.float32
            )
            hist_phys[-1] = hist_phys[-1] + pert_arr

        hist_norm = self._normalize_phys(hist_phys)
        hist_t = torch.from_numpy(hist_norm[None])  # [1, 3, 6, 32, 36]

        s_val, c_val = float(doy_arr[0]), float(doy_arr[1])
        preds_norm = []

        for _ in range(n_steps):
            doy_t = torch.tensor([[s_val, c_val]], dtype=torch.float32)
            nxt = self.model(hist_t, self.static_t, doy_t, self.coord_t)  # [1, 6, 32, 36]
            if not torch.isfinite(nxt).all():
                raise RuntimeError("Model rollout produced non-finite (NaN or Inf) values")
            # Enforce physical validity bounds smoothly in normalized space (t2m, tp >= 0, tcwv >= 0)
            nxt[:, 1] = torch.clamp(nxt[:, 1], min=self.tp_min_norm)
            nxt[:, 0] = torch.clamp(nxt[:, 0], min=self.t2m_min_norm, max=self.t2m_max_norm)
            nxt[:, 5] = torch.clamp(nxt[:, 5], min=self.tcwv_min_norm)
            preds_norm.append(nxt[0].numpy())

            hist_t = torch.cat([hist_t[:, 1:], nxt.unsqueeze(1)], dim=1)
            s_val, c_val = advance_doy_sincos(s_val, c_val)

        rollout_norm = np.stack(preds_norm, axis=0)
        rollout_phys = self._denormalize_norm(rollout_norm)
        if not np.isfinite(rollout_phys).all():
            raise RuntimeError("Denormalized rollout produced non-finite (NaN or Inf) values")
        return rollout_phys.astype(np.float32)
