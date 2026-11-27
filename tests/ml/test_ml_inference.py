"""Standalone ML tests for MonsoonVerse-LocalResNet-v3, normalization, and rollout stability."""
from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.normalization import Normalizer
from ml.inference import MonsoonPredictor, advance_doy_sincos

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

CHANNELS = ("t2m", "tp", "u10", "v10", "msl", "tcwv")
NC, NLAT, NLON, T_IN = 6, 32, 36, 3
LAT = np.arange(6.5, 37.5 + 1e-9, 1.0, dtype=np.float32)
LON = np.arange(65.5, 100.5 + 1e-9, 1.0, dtype=np.float32)


def _sample_physical_init(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([298.0, 5.5, 3.0, 1.5, 100750.0, 40.0], dtype=np.float32)[None, :, None, None]
    scale = np.array([2.5, 3.5, 2.0, 1.5, 220.0, 6.0], dtype=np.float32)[None, :, None, None]
    arr = (base + rng.normal(0.0, 1.0, (T_IN, NC, NLAT, NLON)).astype(np.float32) * scale).astype(np.float32)
    arr[:, 1] = np.abs(arr[:, 1])
    arr[:, 5] = np.maximum(arr[:, 5], 1.0)
    return arr


def _doy_sc(doy: int) -> list[float]:
    a = 2.0 * math.pi * float(doy) / 365.0
    return [math.sin(a), math.cos(a)]


def test_required_artifacts_present_and_valid() -> None:
    assert (ARTIFACTS_DIR / "model.pt").is_file()
    assert (ARTIFACTS_DIR / "norm_stats.json").is_file()
    assert (ARTIFACTS_DIR / "static_fields.npz").is_file()
    assert (ARTIFACTS_DIR / "stats.json").is_file()

    stats = json.loads((ARTIFACTS_DIR / "stats.json").read_text())
    assert tuple(stats["channels"]) == CHANNELS
    assert len(stats["mean"]) == NC and len(stats["std"]) == NC

    static = np.load(ARTIFACTS_DIR / "static_fields.npz")["static"]
    assert static.shape == (2, NLAT, NLON)
    assert np.isfinite(static).all()


def test_v4_checkpoint_loads_and_matches_architecture() -> None:
    predictor = MonsoonPredictor(ARTIFACTS_DIR)
    assert predictor.model_name == "MonsoonVerse-PhysicsUNet-v4"
    n_params = sum(p.numel() for p in predictor.model.parameters())
    assert n_params == 351_414
    assert predictor.log1p_tp is False


def test_normalization_and_denormalization_roundtrip() -> None:
    norm = Normalizer.load(ARTIFACTS_DIR / "norm_stats.json")
    sample = _sample_physical_init(seed=9)
    z = norm.normalize(sample)
    assert z.shape == sample.shape
    recovered = norm.denormalize(z)
    np.testing.assert_allclose(recovered, sample, rtol=1e-5, atol=1e-3)

    predictor = MonsoonPredictor(ARTIFACTS_DIR)
    rec_pred = predictor._denormalize_norm(predictor._normalize_phys(sample))
    np.testing.assert_allclose(rec_pred, sample, rtol=1e-5, atol=1e-3)


def test_doy_sincos_rotation_consistency() -> None:
    d0 = dt.date(2021, 6, 15)
    s_cur, c_cur = date_to_doy_sincos(d0).tolist()
    for step in range(1, 15):
        s_cur, c_cur = advance_doy_sincos(s_cur, c_cur)
        exp = date_to_doy_sincos(d0 + dt.timedelta(days=step))
        np.testing.assert_allclose([s_cur, c_cur], exp, atol=1e-5)


@pytest.mark.parametrize("steps", [1, 4, 8, 10])
def test_forecast_horizons_and_physical_bounds(steps: int) -> None:
    predictor = MonsoonPredictor(ARTIFACTS_DIR)
    init = _sample_physical_init(seed=15)
    doy = _doy_sc(196)

    t0 = time.perf_counter()
    out = predictor.predict_rollout(init, doy, steps=steps, perturbation=None)
    elapsed_s = time.perf_counter() - t0

    assert out.shape == (steps, NC, NLAT, NLON)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(out[:, 1].min()) >= 0.0
    assert float(out[:, 0].min()) >= 233.15 and float(out[:, 0].max()) <= 333.15
    assert elapsed_s < 5.0


def test_horizons_prefix_consistency_and_temporal_evolution() -> None:
    predictor = MonsoonPredictor(ARTIFACTS_DIR)
    init = _sample_physical_init(seed=21)
    doy = _doy_sc(180)

    r1 = predictor.predict_rollout(init, doy, steps=1)
    r4 = predictor.predict_rollout(init, doy, steps=4)
    r8 = predictor.predict_rollout(init, doy, steps=8)
    r10 = predictor.predict_rollout(init, doy, steps=10)

    np.testing.assert_allclose(r1, r10[:1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r4, r10[:4], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r8, r10[:8], rtol=1e-6, atol=1e-6)
    assert float(np.abs(r10[3] - r10[0]).max()) > 0.2
    assert float(np.abs(r10[7] - r10[3]).max()) > 0.2
    assert float(np.abs(r10[9] - r10[7]).max()) > 0.05


def test_zero_perturbation_and_physical_shocks() -> None:
    predictor = MonsoonPredictor(ARTIFACTS_DIR)
    stats = json.loads((ARTIFACTS_DIR / "stats.json").read_text())
    std = np.asarray(stats["std"], dtype=np.float32)[None, :, None, None]

    init = _sample_physical_init(seed=33)
    doy = _doy_sc(196)

    base = predictor.predict_rollout(init, doy, steps=10, perturbation=None)
    zeros = np.zeros((NC, NLAT, NLON), dtype=np.float32)
    out_zero = predictor.predict_rollout(init, doy, steps=10, perturbation=zeros)

    max_norm_diff = float(np.max(np.abs(out_zero - base) / std))
    assert max_norm_diff <= 1e-3

    # Warm Bay of Bengal shock (+3.0 K t2m, +15% tcwv in 8..20N, 82..94E)
    bob_mask = ((LAT >= 8.0) & (LAT <= 20.0))[:, None] & ((LON >= 82.0) & (LON <= 94.0))[None, :]
    warm_bob = np.zeros((NC, NLAT, NLON), dtype=np.float32)
    warm_bob[0][bob_mask] = 3.0
    warm_bob[5][bob_mask] = 0.15 * init[-1, 5][bob_mask]
    out_bob = predictor.predict_rollout(init, doy, steps=10, perturbation=warm_bob)
    assert np.isfinite(out_bob).all()
    assert float(np.max(np.abs(out_bob - base) / std)) >= 1e-3

    # Arabian Sea monsoon stall (-40% u10, v10 in 8..20N, 65..75E)
    as_mask = ((LAT >= 8.0) & (LAT <= 20.0))[:, None] & ((LON >= 65.0) & (LON <= 75.0))[None, :]
    stall = np.zeros((NC, NLAT, NLON), dtype=np.float32)
    stall[2][as_mask] = -0.4 * init[-1, 2][as_mask]
    stall[3][as_mask] = -0.4 * init[-1, 3][as_mask]
    out_stall = predictor.predict_rollout(init, doy, steps=10, perturbation=stall)
    assert np.isfinite(out_stall).all()
    assert float(np.max(np.abs(out_stall - base) / std)) >= 1e-3
