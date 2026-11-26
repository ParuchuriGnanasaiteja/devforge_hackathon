"""Persistence and train-only Climatology baselines aligned to monsoon_r1.stats."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from monsoon_r1.stats import clim_for, climatology


def build_train_climatology(
    train_data: np.ndarray,
    train_dates_int: np.ndarray,
    out_path: str | Path | None = None,
    smooth_days: int = 15,
) -> np.ndarray:
    """Compute [366, 6, 32, 36] circular daily climatology strictly on training data."""
    clim = climatology(train_data, train_dates_int, smooth_days=smooth_days)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, clim)
    return clim


def persistence_rollout(init_states: np.ndarray, steps: int) -> np.ndarray:
    """Repeat init_states[-1] [6, 32, 36] for `steps` days."""
    last = np.asarray(init_states[-1], dtype=np.float32)
    return np.repeat(last[None], steps, axis=0)


def climatology_rollout(clim: np.ndarray, last_input_date: dt.date, steps: int) -> np.ndarray:
    """Lookup smoothed calendar-day climatology for days last_input_date + 1 .. + steps."""
    out = [clim_for(clim, last_input_date + dt.timedelta(days=k + 1)) for k in range(steps)]
    return np.stack(out, axis=0).astype(np.float32)
