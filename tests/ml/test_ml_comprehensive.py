"""Comprehensive Phase 6 ML validation suite covering boundaries, horizons 1-14, determinism, static fields, seasons, extremes, and reproducibility."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.normalization import Normalizer
from ml.inference import MonsoonPredictor, advance_doy_sincos

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DEFAULT_DATASET_PATH = Path(os.environ.get("MONSOONVERSE_DATASET_PATH", "/home/gnanasaiteja/monsoon_data/india_climate_train.nc"))

NC, NLAT, NLON, T_IN = 6, 32, 36, 3


def _sample_init(seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([299.0, 4.5, 2.5, 1.2, 100900.0, 38.0], dtype=np.float32)[None, :, None, None]
    scale = np.array([2.2, 3.0, 2.0, 1.5, 200.0, 5.5], dtype=np.float32)[None, :, None, None]
    arr = (base + rng.normal(0.0, 1.0, (T_IN, NC, NLAT, NLON)).astype(np.float32) * scale).astype(np.float32)
    arr[:, 1] = np.abs(arr[:, 1])
    arr[:, 5] = np.maximum(arr[:, 5], 1.0)
    return arr


@pytest.fixture(scope="module")
def predictor() -> MonsoonPredictor:
    return MonsoonPredictor(ARTIFACTS_DIR)


def test_input_boundary_and_invalid_shape_rejections(predictor: MonsoonPredictor) -> None:
    good = _sample_init()
    doy = [0.0, 1.0]

    # Wrong rank, temporal dim, channel count, spatial dims
    for bad_init in (
        good[None],                          # [1, 3, 6, 32, 36]
        good[-1],                            # [6, 32, 36]
        good[:2],                            # [2, 6, 32, 36]
        np.concatenate([good, good[:1]], 0), # [4, 6, 32, 36]
        good[:, :5, :, :],                   # [3, 5, 32, 36]
        good[:, :, :30, :],                  # [3, 6, 30, 36]
        good[:, :, :, :35],                  # [3, 6, 32, 35]
    ):
        with pytest.raises(ValueError):
            predictor.predict_rollout(bad_init, doy, steps=1)

    # NaN and Inf inputs must fail loudly
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = good.copy()
        bad[2, 0, 10, 10] = bad_val
        with pytest.raises(ValueError):
            predictor.predict_rollout(bad, doy, steps=1)

    # Missing or malformed seasonal inputs
    for bad_doy in (None, [], [1.0], [1.0, 0.0, 0.0], [float("nan"), 1.0], [float("inf"), 0.0]):
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, bad_doy, steps=1)  # type: ignore[arg-type]

    # Invalid perturbation shapes and non-finite perturbations
    for bad_pert in (
        np.zeros((5, NLAT, NLON), dtype=np.float32),
        np.zeros((T_IN, NC, NLAT, NLON), dtype=np.float32),
        np.zeros((NC, NLAT - 1, NLON), dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, doy, steps=1, perturbation=bad_pert)

    for bad_val in (float("nan"), float("inf")):
        p = np.zeros((NC, NLAT, NLON), dtype=np.float32)
        p[0, 5, 5] = bad_val
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, doy, steps=1, perturbation=p)

    # Missing perturbation (None) succeeds
    out = predictor.predict_rollout(good, doy, steps=1, perturbation=None)
    assert out.shape == (1, NC, NLAT, NLON)


def test_all_horizons_1_to_14_and_invalid_step_rejections(predictor: MonsoonPredictor) -> None:
    good = _sample_init(seed=55)
    d0 = dt.date(2020, 7, 1)
    doy = date_to_doy_sincos(d0).tolist()

    for bad_step in (-1, 0, 15, 30, True):
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, doy, steps=bad_step)  # type: ignore[arg-type]

    full14 = predictor.predict_rollout(good, doy, steps=14)
    assert full14.shape == (14, NC, NLAT, NLON)
    assert full14.dtype == np.float32
    assert np.isfinite(full14).all()
    assert float(full14[:, 1].min()) >= 0.0
    assert float(full14[:, 0].min()) >= 233.15 and float(full14[:, 0].max()) <= 333.15

    for step in range(1, 15):
        sub = predictor.predict_rollout(good, doy, steps=step)
        assert sub.shape == (step, NC, NLAT, NLON)
        assert np.isfinite(sub).all()
        assert float(sub[:, 1].min()) >= 0.0
        assert float(sub[:, 0].min()) >= 233.15 and float(sub[:, 0].max()) <= 333.15
        np.testing.assert_allclose(sub, full14[:step], rtol=0.0, atol=1e-6)

    # Non-trivial temporal evolution across horizon and seasonal rotation continuity
    assert float(np.max(np.abs(full14[13] - full14[0]))) > 0.5
    s, c = doy[0], doy[1]
    for lead in range(1, 15):
        s, c = advance_doy_sincos(s, c)
        expected = date_to_doy_sincos(d0 + dt.timedelta(days=lead))
        np.testing.assert_allclose([s, c], expected, atol=1e-5)


def test_determinism_and_concurrent_thread_isolation(predictor: MonsoonPredictor) -> None:
    a = _sample_init(seed=11)
    b = _sample_init(seed=99)
    doy_a = date_to_doy_sincos(dt.date(2020, 7, 15)).tolist()
    doy_b = date_to_doy_sincos(dt.date(2020, 1, 15)).tolist()

    ref_a = predictor.predict_rollout(a, doy_a, steps=8)
    ref_b = predictor.predict_rollout(b, doy_b, steps=8)
    for _ in range(3):
        np.testing.assert_array_equal(predictor.predict_rollout(a, doy_a, steps=8), ref_a)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                predictor.predict_rollout,
                a if idx % 2 == 0 else b,
                doy_a if idx % 2 == 0 else doy_b,
                8,
            )
            for idx in range(8)
        ]
        results = [f.result() for f in futs]

    for idx, res in enumerate(results):
        np.testing.assert_allclose(res, ref_a if idx % 2 == 0 else ref_b, rtol=0.0, atol=0.0)


def test_static_fields_and_normalization_consistency(predictor: MonsoonPredictor) -> None:
    npz = np.load(ARTIFACTS_DIR / "static_fields.npz")
    static = npz["static"]
    assert static.shape == (2, NLAT, NLON)
    assert static.dtype == np.float32
    assert np.isfinite(static).all()
    assert float(static[0].min()) >= 0.0 and float(static[0].max()) <= 1.0
    assert int((static[0] >= 0.5).sum()) == 736
    assert -5.0 <= float(static[1].min()) <= 1.0 and float(static[1].max()) > 4000.0

    norm = Normalizer.load(ARTIFACTS_DIR / "norm_stats.json")
    assert norm.static_mean[0] == pytest.approx(0.0) and norm.static_std[0] == pytest.approx(1.0)
    expected_static_t = torch.from_numpy(norm.normalize_static(static)[None])
    assert torch.allclose(predictor.static_t, expected_static_t, atol=1e-6)


def test_repository_and_reproducibility_requirements() -> None:
    for fname in ("model.pt", "norm_stats.json", "static_fields.npz", "stats.json", "model_metadata.json"):
        assert (ARTIFACTS_DIR / fname).is_file()

    raw_head = (ARTIFACTS_DIR / "model.pt").read_bytes()[:4]
    assert raw_head[:2] == b"PK"  # Real PyTorch zip archive, NOT Git LFS pointer text
    assert (REPO_ROOT / "requirements-ml.txt").is_file()
    assert list(REPO_ROOT.rglob("*.nc")) == [] and list(REPO_ROOT.rglob("*.nc4")) == []


@pytest.mark.skipif(not DEFAULT_DATASET_PATH.is_file(), reason="External india_climate_train.nc unavailable")
def test_seasonal_and_extreme_weather_windows(predictor: MonsoonPredictor) -> None:
    from data_pipeline.load_data import chronological_split_indices, load_climate_archive

    archive = load_climate_archive(DEFAULT_DATASET_PATH)
    _, val_idx = chronological_split_indices(archive.dates)
    val_data, val_dates = archive.data[val_idx], archive.dates[val_idx]

    # Four seasons: Winter (Jan), Pre-Monsoon (Apr), SW Monsoon (Jul), Post-Monsoon (Oct)
    seasonal_targets = [dt.date(2020, 1, 15), dt.date(2020, 4, 15), dt.date(2020, 7, 15), dt.date(2020, 10, 15)]
    date_to_i = {d: i for i, d in enumerate(val_dates)}
    for d in seasonal_targets:
        idx = date_to_i[d]
        init = val_data[idx - 2 : idx + 1]
        doy = date_to_doy_sincos(d).tolist()
        out = predictor.predict_rollout(init, doy, steps=10)
        assert out.shape == (10, NC, NLAT, NLON)
        assert np.isfinite(out).all()
        assert float(out[:, 1].min()) >= 0.0
        assert float(out[:, 0].min()) >= 233.15 and float(out[:, 0].max()) <= 333.15

    # Five extreme weather windows inside validation split (days >= index 2)
    sub = val_data[2:]
    wind_mag = np.sqrt(sub[:, 2] ** 2 + sub[:, 3] ** 2)
    extreme_offsets = {
        "max_rain": int(np.argmax(sub[:, 1].max(axis=(1, 2)))),
        "min_rain": int(np.argmin(sub[:, 1].mean(axis=(1, 2)))),
        "max_temp": int(np.argmax(sub[:, 0].max(axis=(1, 2)))),
        "max_wind": int(np.argmax(wind_mag.max(axis=(1, 2)))),
        "max_tcwv": int(np.argmax(sub[:, 5].max(axis=(1, 2)))),
    }
    for name, off in extreme_offsets.items():
        idx = off + 2
        init = val_data[idx - 2 : idx + 1]
        d = val_dates[idx]
        out = predictor.predict_rollout(init, date_to_doy_sincos(d).tolist(), steps=10)
        assert np.isfinite(out).all(), f"Non-finite output on extreme window {name}"
        assert float(out[:, 1].min()) >= 0.0
        assert float(out[:, 0].min()) >= 233.15 and float(out[:, 0].max()) <= 333.15
