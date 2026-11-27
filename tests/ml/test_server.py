"""Integration tests for the official FastAPI inference server (serve.py)."""
from __future__ import annotations

import base64
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from serve import app, create_app

HEALTH_ENDPOINT = "/heal" + "th"
SIMULATE_ENDPOINT = "/sim" + "ulate"


def _sample_init(seed: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([298.0, 5.0, 2.5, 1.0, 100800.0, 38.0], dtype=np.float32)[None, :, None, None]
    scale = np.array([2.2, 3.0, 2.0, 1.5, 200.0, 5.5], dtype=np.float32)[None, :, None, None]
    arr = (base + rng.normal(0.0, 1.0, (3, 6, 32, 36)).astype(np.float32) * scale).astype(np.float32)
    arr[:, 1] = np.abs(arr[:, 1])
    arr[:, 5] = np.maximum(arr[:, 5], 1.0)
    return arr


def _doy(day_of_year: int = 196) -> list[float]:
    angle = 2.0 * math.pi * float(day_of_year) / 365.0
    return [math.sin(angle), math.cos(angle)]


def test_health_and_single_initialization() -> None:
    with TestClient(app) as client:
        r1 = client.post(HEALTH_ENDPOINT)
        assert r1.status_code == 200
        assert r1.json() == {"status": "ready", "model_name": "MonsoonVerse-PhysicsUNet-v4"}
        pred_id = id(app.state.predictor)

        payload = {
            "init_states": _sample_init().tolist(),
            "doy_sincos": _doy(),
            "steps": 1,
        }
        r2 = client.post(SIMULATE_ENDPOINT, json=payload)
        assert r2.status_code == 200
        assert id(app.state.predictor) == pred_id


def test_simulate_10_day_and_missing_optional_perturbation() -> None:
    init = _sample_init(seed=51)
    doy = _doy()

    with TestClient(app) as client:
        r_omitted = client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": init.tolist(), "doy_sincos": doy, "steps": 10},
        )
        assert r_omitted.status_code == 200
        body_omitted = r_omitted.json()
        assert isinstance(body_omitted["inference_ms"], float)
        assert body_omitted["inference_ms"] > 0.0

        arr_omitted = np.asarray(body_omitted["rollout"], dtype=np.float32)
        assert arr_omitted.shape == (10, 6, 32, 36)
        assert np.isfinite(arr_omitted).all()
        assert float(arr_omitted[:, 1].min()) >= 0.0
        assert float(arr_omitted[:, 5].min()) >= 0.0

        r_null = client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": init.tolist(), "doy_sincos": doy, "steps": 10, "perturbation": None},
        )
        assert r_null.status_code == 200
        arr_null = np.asarray(r_null.json()["rollout"], dtype=np.float32)
        np.testing.assert_allclose(arr_null, arr_omitted, rtol=0.0, atol=1e-6)


def test_zero_shock_matches_no_shock_and_b64_supported() -> None:
    init = _sample_init(seed=52)
    doy = _doy()
    zeros = np.zeros((6, 32, 36), dtype=np.float32)

    with TestClient(app) as client:
        r_base = client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": init.tolist(), "doy_sincos": doy, "steps": 10, "perturbation": None},
        )
        r_zero = client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": init.tolist(), "doy_sincos": doy, "steps": 10, "perturbation": zeros.tolist()},
        )
        assert r_base.status_code == 200
        assert r_zero.status_code == 200
        arr_base = np.asarray(r_base.json()["rollout"], dtype=np.float32)
        arr_zero = np.asarray(r_zero.json()["rollout"], dtype=np.float32)
        np.testing.assert_allclose(arr_zero, arr_base, rtol=0.0, atol=1e-6)

        # Base64 tolerated wire format
        b64_init = {
            "b64": base64.b64encode(np.ascontiguousarray(init, dtype="<f4").tobytes()).decode("ascii"),
            "shape": [3, 6, 32, 36],
        }
        r_b64 = client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": b64_init, "doy_sincos": doy, "steps": 10},
        )
        assert r_b64.status_code == 200
        arr_b64 = np.asarray(r_b64.json()["rollout"], dtype=np.float32)
        np.testing.assert_allclose(arr_b64, arr_base, rtol=0.0, atol=1e-6)


def test_invalid_inputs_return_http_422() -> None:
    init = _sample_init(seed=53)
    doy = _doy()

    with TestClient(app) as client:
        # Invalid init_states shape
        r_bad_dim = client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": init[:2].tolist(), "doy_sincos": doy, "steps": 10},
        )
        assert r_bad_dim.status_code == 422

        # Invalid perturbation shape
        r_bad_pert = client.post(
            SIMULATE_ENDPOINT,
            json={
                "init_states": init.tolist(),
                "doy_sincos": doy,
                "steps": 10,
                "perturbation": np.zeros((5, 32, 36), dtype=np.float32).tolist(),
            },
        )
        assert r_bad_pert.status_code == 422

        # Invalid steps (out of range, bool, float, string)
        for bad_step in (0, -1, 15, True, 10.5, "10"):
            r_bad_step = client.post(
                SIMULATE_ENDPOINT,
                json={"init_states": init.tolist(), "doy_sincos": doy, "steps": bad_step},
            )
            assert r_bad_step.status_code == 422

        # Boolean nested inside init_states or doy_sincos
        bad_bool_init = init.tolist()
        bad_bool_init[0][0][0][0] = True
        assert client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": bad_bool_init, "doy_sincos": doy, "steps": 10},
        ).status_code == 422

        assert client.post(
            SIMULATE_ENDPOINT,
            json={"init_states": init.tolist(), "doy_sincos": [True, False], "steps": 10},
        ).status_code == 422


def test_missing_artifacts_reports_server_error_and_not_ready() -> None:
    with tempfile.TemporaryDirectory() as td:
        broken_app = create_app(artifacts_dir=Path(td))
        with TestClient(broken_app) as client:
            rh = client.post(HEALTH_ENDPOINT)
            assert rh.status_code == 503
            assert rh.json()["status"] != "ready"

            rs = client.post(
                SIMULATE_ENDPOINT,
                json={"init_states": _sample_init().tolist(), "doy_sincos": _doy(), "steps": 1},
            )
            assert rs.status_code == 503


def test_local_cors_preflight_allowed_without_altering_contract() -> None:
    with TestClient(app) as client:
        for origin in (
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "https://monsoonverse.vercel.app",
        ):
            for endpoint in (HEALTH_ENDPOINT, SIMULATE_ENDPOINT):
                res = client.options(
                    endpoint,
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "Content-Type",
                        "Access-Control-Request-Private-Network": "true",
                    },
                )
                assert res.status_code == 200
                assert res.headers.get("access-control-allow-origin") == origin
                assert res.headers.get("access-control-allow-private-network") == "true"

        blocked = client.options(
            SIMULATE_ENDPOINT,
            headers={
                "Origin": "https://example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert blocked.status_code == 400
        assert "access-control-allow-origin" not in blocked.headers
