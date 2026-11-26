"""Load and validate india_climate_train.nc with chronological train/val splitting."""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from monsoon_r1.contract import CHANNELS, LAT, LON, NC, NLAT, NLON

DEFAULT_NC_PATH = Path(os.environ.get("MONSOONVERSE_DATASET_PATH", "data/india_climate_train.nc"))
TRAIN_END_DATE = dt.date(2019, 12, 31)
VAL_START_DATE = dt.date(2020, 1, 1)


@dataclass
class ClimateArchive:
    data: np.ndarray        # [T, 6, 32, 36] float32 physical units
    static: np.ndarray      # [2, 32, 36] float32 (land_sea_mask, orography_m)
    dates: np.ndarray       # [T] datetime.date objects
    dates_int: np.ndarray   # [T] yyyymmdd int64
    lat: np.ndarray         # [32]
    lon: np.ndarray         # [36]


def load_climate_archive(nc_path: str | Path = DEFAULT_NC_PATH) -> ClimateArchive:
    """Load NetCDF dataset, verify contract dimensions/order/units, and check continuity."""
    nc_path = Path(nc_path)
    if not nc_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {nc_path}")

    with xr.open_dataset(nc_path) as ds:
        if "data" not in ds or "static" not in ds:
            raise ValueError(f"Expected 'data' and 'static' in {nc_path}, got {list(ds.data_vars)}")

        channels = [str(c) for c in ds.coords["channel"].values]
        if tuple(channels) != CHANNELS:
            raise ValueError(f"Channel mismatch: {channels} != {CHANNELS}")

        lat = np.asarray(ds.coords["lat"].values, dtype=np.float32)
        lon = np.asarray(ds.coords["lon"].values, dtype=np.float32)
        if lat.shape != (NLAT,) or not np.allclose(lat, LAT):
            raise ValueError(f"Unexpected lat coords: {lat}")
        if lon.shape != (NLON,) or not np.allclose(lon, LON):
            raise ValueError(f"Unexpected lon coords: {lon}")

        data = np.asarray(ds["data"].values, dtype=np.float32)
        static = np.asarray(ds["static"].values, dtype=np.float32)
        if data.ndim != 4 or data.shape[1:] != (NC, NLAT, NLON):
            raise ValueError(f"Unexpected data shape: {data.shape}")
        if static.shape != (2, NLAT, NLON):
            raise ValueError(f"Unexpected static shape: {static.shape}")

        if not np.isfinite(data).all():
            raise ValueError("Non-finite (NaN/Inf) values found in dynamic data")
        if not np.isfinite(static).all():
            raise ValueError("Non-finite (NaN/Inf) values found in static data")
        if float(data[:, 1].min()) < -1e-6:
            raise ValueError(f"Negative precipitation found: min={data[:, 1].min()}")
        data[:, 1] = np.maximum(data[:, 1], 0.0)

        raw_times = ds.coords["time"].values
        dates = np.array([dt.date.fromisoformat(str(t)[:10]) for t in raw_times], dtype=object)
        dates_int = np.array([int(f"{d:%Y%m%d}") for d in dates], dtype=np.int64)

        # Verify strict 1-day chronological order with zero gaps
        for i in range(len(dates) - 1):
            if (dates[i + 1] - dates[i]).days != 1:
                raise ValueError(f"Time gap or non-monotonic step at index {i}: {dates[i]} -> {dates[i+1]}")

    return ClimateArchive(
        data=data,
        static=static,
        dates=dates,
        dates_int=dates_int,
        lat=lat,
        lon=lon,
    )


def chronological_split_indices(
    dates: np.ndarray,
    train_end: dt.date = TRAIN_END_DATE,
    val_start: dt.date = VAL_START_DATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint contiguous index arrays for train (<= train_end) and val (>= val_start)."""
    train_idx = np.where(dates <= train_end)[0]
    val_idx = np.where(dates >= val_start)[0]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Empty train or validation split")
    if train_idx[-1] >= val_idx[0]:
        raise ValueError("Train/val split overlap detected")
    return train_idx, val_idx


def export_static_fields(archive: ClimateArchive, out_path: str | Path) -> Path:
    """Save static channels [2, 32, 36] for offline inference."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        static=archive.static.astype(np.float32),
        channels=np.array(["land_sea_mask", "orography_m"]),
    )
    return out_path
