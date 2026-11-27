"""Export authentic 3-day ERA5 validation JSON samples & static land-sea mask for frontend demo/testing."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from monsoon_r1.contract import CHANNELS, LAT, LON

REPO_ROOT = Path(__file__).resolve().parent.parent


def export_static_mask(static_npz: Path, out_json: Path) -> None:
    static = np.load(static_npz)["static"].astype(np.float32)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "lat": [float(v) for v in LAT],
        "lon": [float(v) for v in LON],
        "land_sea_mask": [[round(float(x), 4) for x in row] for row in static[0]],
        "orography_m": [[round(float(x), 1) for x in row] for row in static[1]],
    }
    out_json.write_text(json.dumps(payload))


def export_validation_sample(
    nc_path: str | Path,
    target_last_date: dt.date,
    label: str,
    out_json: Path,
) -> None:
    archive = load_climate_archive(nc_path)
    _, val_idx = chronological_split_indices(archive.dates)
    val_data, val_dates = archive.data[val_idx], archive.dates[val_idx]
    matches = np.where(val_dates == target_last_date)[0]
    if len(matches) == 0 or int(matches[0]) < 2:
        raise ValueError(f"Date {target_last_date} with 3-day history not found in validation split")
    idx = int(matches[0])
    init_states = np.round(val_data[idx - 2 : idx + 1].astype(np.float64), 4)
    doy_sc = [round(float(v), 6) for v in date_to_doy_sincos(target_last_date)]
    payload = {
        "init_states": init_states.tolist(),
        "doy_sincos": doy_sc,
        "metadata": {
            "label": label,
            "source": "Held-out chronological validation split (ERA5/WB2)",
            "dates": [str(val_dates[idx - 2]), str(val_dates[idx - 1]), str(val_dates[idx])],
            "channels": list(CHANNELS),
            "shape": [3, 6, 32, 36],
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))
    print(f"Exported {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export real 3-day validation climate samples & static grid mask.")
    ap.add_argument("--nc", default=r"C:\Hackathons\climate-data\india_climate_train.nc")
    args = ap.parse_args()

    export_static_mask(
        REPO_ROOT / "artifacts/static_fields.npz",
        REPO_ROOT / "frontend/src/data/gridLandMask.json",
    )
    export_validation_sample(
        args.nc,
        dt.date(2020, 7, 15),
        "Active SW Monsoon (Jul 13-15, 2020)",
        REPO_ROOT / "frontend/public/samples/era5_val_sw_monsoon.json",
    )
    export_validation_sample(
        args.nc,
        dt.date(2020, 10, 15),
        "Post-Monsoon Transition (Oct 13-15, 2020)",
        REPO_ROOT / "frontend/public/samples/era5_val_post_monsoon.json",
    )


if __name__ == "__main__":
    main()
