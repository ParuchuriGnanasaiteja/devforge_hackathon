"""Regression tests for physical validity bounds and strict input validation in MonsoonPredictor."""
from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from data_pipeline.dataset import date_to_doy_sincos
from ml.inference import MonsoonPredictor, NC, NLAT, NLON, T_IN

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


@pytest.fixture(scope="module")
def predictor() -> MonsoonPredictor:
    return MonsoonPredictor(ARTIFACTS_DIR)


def _sample_init(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([298.0, 5.5, 3.0, 1.5, 100750.0, 40.0], dtype=np.float32)[None, :, None, None]
    scale = np.array([2.5, 3.5, 2.0, 1.5, 220.0, 6.0], dtype=np.float32)[None, :, None, None]
    arr = (base + rng.normal(0.0, 1.0, (T_IN, NC, NLAT, NLON)).astype(np.float32) * scale).astype(np.float32)
    arr[:, 1] = np.abs(arr[:, 1])
    arr[:, 5] = np.maximum(arr[:, 5], 1.0)
    return arr


def _doy(d: dt.date = dt.date(2021, 7, 15)) -> list[float]:
    return date_to_doy_sincos(d).tolist()


def test_physical_bounds_including_nonnegative_tcwv_and_winter_climatology(predictor: MonsoonPredictor) -> None:
    clim = np.load(ARTIFACTS_DIR / "climatology.npy")
    # Jan 15 climatology previously triggered negative tcwv (-0.96 kg/m2) over Tibetan Plateau
    jan_init = np.stack([clim[12], clim[13], clim[14]], axis=0).astype(np.float32)
    out_jan = predictor.predict_rollout(jan_init, _doy(dt.date(2021, 1, 15)), steps=14)
    assert out_jan.shape == (14, NC, NLAT, NLON)
    assert out_jan.dtype == np.float32
    assert np.isfinite(out_jan).all()
    assert float(out_jan[:, 1].min()) >= 0.0
    assert float(out_jan[:, 5].min()) >= 0.0
    assert float(out_jan[:, 0].min()) >= 233.15 and float(out_jan[:, 0].max()) <= 333.15

    # Dry synthetic stress case also stays >= 0 for tp and tcwv
    dry = _sample_init(seed=7)
    dry[:, 5] = 0.05
    dry[:, 0] = 250.0
    out_dry = predictor.predict_rollout(dry, _doy(dt.date(2021, 1, 15)), steps=14)
    assert np.isfinite(out_dry).all()
    assert float(out_dry[:, 1].min()) >= 0.0
    assert float(out_dry[:, 5].min()) >= 0.0
    assert float(out_dry[:, 0].min()) >= 233.15 and float(out_dry[:, 0].max()) <= 333.15


@pytest.mark.parametrize("steps", [1, 10, 14])
def test_horizons_1_10_14_shapes_and_finiteness(predictor: MonsoonPredictor, steps: int) -> None:
    init = _sample_init(seed=9)
    out = predictor.predict_rollout(init, _doy(), steps=steps)
    assert out.shape == (steps, NC, NLAT, NLON)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()


def test_zero_perturbation_and_last_state_only_application(predictor: MonsoonPredictor) -> None:
    init = _sample_init(seed=17)
    doy = _doy()

    base = predictor.predict_rollout(init, doy, steps=10, perturbation=None)
    zeros = np.zeros((NC, NLAT, NLON), dtype=np.float32)
    out_zero = predictor.predict_rollout(init, doy, steps=10, perturbation=zeros)
    np.testing.assert_array_equal(out_zero, base)

    rng = np.random.default_rng(101)
    pert = rng.normal(0.0, 0.5, (NC, NLAT, NLON)).astype(np.float32)
    out_pert = predictor.predict_rollout(init, doy, steps=10, perturbation=pert)

    init_mod_last = init.copy()
    init_mod_last[-1] = init_mod_last[-1] + pert
    out_mod_last = predictor.predict_rollout(init_mod_last, doy, steps=10, perturbation=None)
    np.testing.assert_array_equal(out_pert, out_mod_last)

    init_mod_first = init.copy()
    init_mod_first[0] = init_mod_first[0] + pert
    out_mod_first = predictor.predict_rollout(init_mod_first, doy, steps=10, perturbation=None)
    assert not np.allclose(out_pert, out_mod_first)


def test_rejects_booleans_bad_shapes_invalid_steps_and_nonfinite(predictor: MonsoonPredictor) -> None:
    good = _sample_init(seed=21)
    doy = _doy()

    # Boolean arrays & nested Python booleans must be rejected
    with pytest.raises(ValueError):
        predictor.predict_rollout(np.ones((T_IN, NC, NLAT, NLON), dtype=bool), doy, steps=1)

    good_list = good.tolist()
    good_list[2][0][0][0] = True
    with pytest.raises(ValueError):
        predictor.predict_rollout(good_list, doy, steps=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        predictor.predict_rollout(good, doy, steps=1, perturbation=np.zeros((NC, NLAT, NLON), dtype=bool))

    pert_list = np.zeros((NC, NLAT, NLON), dtype=np.float32).tolist()
    pert_list[0][0][0] = False
    with pytest.raises(ValueError):
        predictor.predict_rollout(good, doy, steps=1, perturbation=pert_list)  # type: ignore[arg-type]

    for bad_doy in ([True, False], [True, 0.0], [0.0, False], ["0.0", "1.0"], [None, 1.0]):
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, bad_doy, steps=1)  # type: ignore[arg-type]

    # Ragged or None-containing nested lists must raise ValueError cleanly
    bad_none_list = good.tolist()
    bad_none_list[0][0][0][0] = None
    with pytest.raises(ValueError):
        predictor.predict_rollout(bad_none_list, doy, steps=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        predictor.predict_rollout([[1.0, 2.0], [1.0]], doy, steps=1)  # type: ignore[arg-type]

    # Invalid shapes & steps & NaN/Inf
    for bad_shape in (good[None], good[-1], good[:, :5], np.zeros((3, 6, 32, 35), dtype=np.float32)):
        with pytest.raises(ValueError):
            predictor.predict_rollout(bad_shape, doy, steps=1)

    for bad_step in (-1, 0, 15, True, False, np.bool_(True), 10.0, "10"):
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, doy, steps=bad_step)  # type: ignore[arg-type]

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_arr = good.copy()
        bad_arr[0, 1, 2, 3] = bad_val
        with pytest.raises(ValueError):
            predictor.predict_rollout(bad_arr, doy, steps=1)

        bad_pert = np.zeros((NC, NLAT, NLON), dtype=np.float32)
        bad_pert[4, 2, 2] = bad_val
        with pytest.raises(ValueError):
            predictor.predict_rollout(good, doy, steps=1, perturbation=bad_pert)


def test_nonfinite_model_output_raises_instead_of_nan_to_num(predictor: MonsoonPredictor) -> None:
    good = _sample_init(seed=31)
    doy = [math.sin(0.5), math.cos(0.5)]
    inf_tensor = torch.full((1, NC, NLAT, NLON), float("inf"), dtype=torch.float32)

    with patch.object(predictor, "model", return_value=inf_tensor):
        with pytest.raises(RuntimeError, match="non-finite"):
            predictor.predict_rollout(good, doy, steps=1)
