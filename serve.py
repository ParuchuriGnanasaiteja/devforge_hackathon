"""Official offline CPU FastAPI server for MonsoonVerse-PhysicsUNet-v4."""
from __future__ import annotations

import argparse
import base64
import math
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from ml.inference import MonsoonPredictor, NC, NLAT, NLON, T_IN

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MAX_ARRAY_ELEMENTS = 20_000_000


class SimulateRequest(BaseModel):
    """Official /simulate JSON contract."""

    init_states: Any
    doy_sincos: Any
    steps: int
    perturbation: Any = None

    @field_validator("steps", mode="before")
    @classmethod
    def _validate_steps(cls, v: Any) -> int:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError("steps must be an integer between 1 and 14")
        n = int(v)
        if n < 1 or n > 14:
            raise ValueError(f"steps must be between 1 and 14, got {n}")
        return n


def _decode_wire_array(value: Any, expected_shape: tuple[int, ...], name: str) -> Any:
    """Decode {'b64', 'shape'} compact wire format or pass nested JSON lists to MonsoonPredictor."""
    if isinstance(value, dict):
        if "b64" not in value or "shape" not in value:
            raise ValueError(f"{name} dict payload requires 'b64' and 'shape'")
        shape_raw = value["shape"]
        if not isinstance(shape_raw, list) or any(
            isinstance(s, bool) or not isinstance(s, int) for s in shape_raw
        ):
            raise ValueError(f"{name} 'shape' must be a list of integers")
        shape = tuple(int(s) for s in shape_raw)
        if any(s < 0 or s > 100_000 for s in shape) or math.prod(shape) > MAX_ARRAY_ELEMENTS:
            raise ValueError(f"{name} shape exceeds allowed limits")
        if shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {shape}")
        b64_data = value["b64"]
        if not isinstance(b64_data, str):
            raise ValueError(f"{name} 'b64' must be a base64 string")
        try:
            raw = base64.b64decode(b64_data, validate=True)
        except Exception as exc:
            raise ValueError(f"{name} contains invalid base64 data: {exc}") from exc
        expected_bytes = math.prod(shape) * 4
        if len(raw) != expected_bytes:
            raise ValueError(f"{name} decoded byte length {len(raw)} does not match shape {shape}")
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    return value


def _ensure_loaded(app: FastAPI, artifacts_dir: Path) -> None:
    """Initialize MonsoonPredictor exactly once during lifespan (or first request fallback)."""
    if getattr(app.state, "initialized", False):
        return
    with app.state.init_lock:
        if app.state.initialized:
            return
        try:
            app.state.predictor = MonsoonPredictor(artifacts_dir=artifacts_dir)
            app.state.load_error = None
        except Exception as exc:
            app.state.predictor = None
            app.state.load_error = f"{type(exc).__name__}: {exc}"
        finally:
            app.state.initialized = True


def create_app(artifacts_dir: str | Path | None = None) -> FastAPI:
    """Create the MonsoonVerse FastAPI application."""
    resolved_artifacts = Path(artifacts_dir) if artifacts_dir is not None else DEFAULT_ARTIFACTS_DIR

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _ensure_loaded(application, resolved_artifacts)
        yield

    application = FastAPI(title="MonsoonVerse Inference API", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^https://[a-zA-Z0-9-]+\.vercel\.app$",
        allow_credentials=False,
        allow_methods=["POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        allow_private_network=True,
    )
    application.state.predictor = None
    application.state.load_error = None
    application.state.initialized = False
    application.state.init_lock = threading.Lock()

    @application.post("/health")
    def health() -> JSONResponse:
        _ensure_loaded(application, resolved_artifacts)
        predictor: MonsoonPredictor | None = application.state.predictor
        if predictor is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "detail": application.state.load_error or "Model predictor failed to initialize",
                },
            )
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "model_name": predictor.model_name},
        )

    @application.post("/simulate")
    async def simulate_endpoint(payload: SimulateRequest) -> dict[str, Any]:
        _ensure_loaded(application, resolved_artifacts)
        predictor: MonsoonPredictor | None = application.state.predictor
        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail=application.state.load_error or "Model predictor failed to initialize",
            )

        t0 = time.perf_counter()
        try:
            init_states = _decode_wire_array(
                payload.init_states, (T_IN, NC, NLAT, NLON), "init_states"
            )
            perturbation = (
                None
                if payload.perturbation is None
                else _decode_wire_array(payload.perturbation, (NC, NLAT, NLON), "perturbation")
            )
            rollout = predictor.predict_rollout(
                init_states=init_states,
                doy_sincos=payload.doy_sincos,
                steps=payload.steps,
                perturbation=perturbation,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if rollout.dtype != np.float32 or not np.isfinite(rollout).all():
            raise HTTPException(status_code=500, detail="Model produced invalid non-finite output")

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "rollout": np.asarray(rollout, dtype=np.float32).tolist(),
            "inference_ms": float(inference_ms),
        }

    return application


app = create_app()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run MonsoonVerse inference server")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
