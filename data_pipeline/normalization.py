"""Normalization utilities (train-only statistics, optional log1p rainfall transform)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from monsoon_r1.contract import CHANNELS, NC


@dataclass
class Normalizer:
    """Channel-wise physical <-> model-space normalizer."""
    mean: np.ndarray        # [6] float32 (in transformed space if log1p_tp=True)
    std: np.ndarray         # [6] float32
    static_mean: np.ndarray # [2] float32
    static_std: np.ndarray  # [2] float32
    log1p_tp: bool = False

    @classmethod
    def fit(
        cls,
        train_data: np.ndarray,
        static_fields: np.ndarray,
        log1p_tp: bool = False,
    ) -> "Normalizer":
        x = train_data.astype(np.float64, copy=True)
        if log1p_tp:
            x[:, 1] = np.log1p(np.maximum(x[:, 1], 0.0))
        mean = x.mean(axis=(0, 2, 3)).astype(np.float32)
        std = np.maximum(x.std(axis=(0, 2, 3)), 1e-6).astype(np.float32)

        # Keep land_sea_mask in [0, 1] as-is (mean=0, std=1), standardize orography_m
        s_mean = np.array([0.0, float(static_fields[1].mean())], dtype=np.float32)
        s_std = np.array([1.0, max(float(static_fields[1].std()), 1e-6)], dtype=np.float32)
        return cls(mean=mean, std=std, static_mean=s_mean, static_std=s_std, log1p_tp=log1p_tp)

    def normalize(self, phys: np.ndarray) -> np.ndarray:
        """Transform physical [..., 6, H, W] -> normalized float32."""
        arr = np.asarray(phys, dtype=np.float32).copy()
        if self.log1p_tp:
            arr[..., 1, :, :] = np.log1p(np.maximum(arr[..., 1, :, :], 0.0))
        view = (1,) * (arr.ndim - 3) + (NC, 1, 1)
        return ((arr - self.mean.reshape(view)) / self.std.reshape(view)).astype(np.float32)

    def denormalize(self, norm: np.ndarray) -> np.ndarray:
        """Transform normalized [..., 6, H, W] -> physical float32."""
        arr = np.asarray(norm, dtype=np.float32)
        view = (1,) * (arr.ndim - 3) + (NC, 1, 1)
        out = arr * self.std.reshape(view) + self.mean.reshape(view)
        if self.log1p_tp:
            # Cap log1p argument at 6.5 (~664 mm/day) to avoid numerical overflow before expm1
            out[..., 1, :, :] = np.expm1(np.clip(out[..., 1, :, :], 0.0, 6.5))
        else:
            out[..., 1, :, :] = np.maximum(out[..., 1, :, :], 0.0)
        return out.astype(np.float32)

    def normalize_static(self, static: np.ndarray) -> np.ndarray:
        return ((static - self.static_mean[:, None, None]) / self.static_std[:, None, None]).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "channels": list(CHANNELS),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "static_channels": ["land_sea_mask", "orography_m"],
            "static_mean": [float(v) for v in self.static_mean],
            "static_std": [float(v) for v in self.static_std],
            "log1p_tp": bool(self.log1p_tp),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        d = json.loads(Path(path).read_text())
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
            static_mean=np.asarray(d["static_mean"], dtype=np.float32),
            static_std=np.asarray(d["static_std"], dtype=np.float32),
            log1p_tp=bool(d.get("log1p_tp", False)),
        )
