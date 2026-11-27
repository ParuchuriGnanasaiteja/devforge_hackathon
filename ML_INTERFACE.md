# MonsoonVerse ML Inference Interface (`ML -> Backend / API` Contract)

This document specifies the interface contract used by [serve.py](serve.py) and `ml/inference.py` to load and run the active **`MonsoonVerse-PhysicsUNet-v4`** forecasting model.

---

## 1. Initialization (Startup / Lifespan Only)

Load `MonsoonPredictor` **once** during FastAPI startup (`lifespan`), never inside a per-request handler:

```python
from pathlib import Path
from ml.inference import MonsoonPredictor

predictor = MonsoonPredictor(artifacts_dir=Path(__file__).resolve().parent / "artifacts")
```

### Required Bundled Artifacts (`artifacts/`)
| File | Purpose | Shape / Contents |
|---|---|---|
| `artifacts/model.pt` | Trained `MonsoonVerse-PhysicsUNet-v4` weights & config | `1,666,009` bytes (`physics_net`, `unet` backbone, `hidden_dim=48`, `mid_dilation=2`, `351,414` params) |
| `artifacts/norm_stats.json` | Train-only (`2005–2019`) normalization stats | `mean[6]`, `std[6]`, `static_mean[2]`, `static_std[2]`, `log1p_tp=false` |
| `artifacts/static_fields.npz` | Geographic context (`land_sea_mask`, `orography_m`) | `static`: `(2, 32, 36)` `float32` |
| `artifacts/stats.json` | Physical channel mean/std (evaluation/checks) | `channels[6]`, `mean[6]`, `std[6]` |

`MonsoonPredictor.__init__` automatically caps PyTorch intra-op threads (`<= 4`) for CPU offline deployment, loads `static_fields.npz`, builds the `[-1, 1]` lat/lon coordinate grid, sets `model.eval()`, and exposes:
- `predictor.model_name` -> `"MonsoonVerse-PhysicsUNet-v4"`

---

## 2. FastAPI HTTP Endpoints (`serve.py`)

### `POST /health`
- Returns `200`: `{"status": "ready", "model_name": "MonsoonVerse-PhysicsUNet-v4"}`
- Returns `503`: `{"status": "error", "detail": "..."}` if artifact loading failed.

### `POST /simulate`
Request JSON fields:
- `init_states`: shape `(3, 6, 32, 36)` in raw physical units (`nested JSON lists` or `{"b64": "<base64-f4>", "shape": [3, 6, 32, 36]}`).
- `doy_sincos`: length-`2` array `[sin(2π*doy/365), cos(2π*doy/365)]` matching `init_states[-1]`.
- `steps`: integer `1..14`.
- `perturbation`: `null` (omitted) or shape `(6, 32, 36)` (`nested JSON lists` or `{"b64": ..., "shape": [6, 3, 2, 36]}`), raw physical delta.

Response JSON (`200`):
- `rollout`: shape `(steps, 6, 32, 36)` float values in physical units (`nested JSON lists`).
- `inference_ms`: float wall-clock inference latency in milliseconds.

Invalid shapes, non-finite (`NaN`/`Inf`) entries, booleans, or invalid `steps` return `422`.

---

## 3. Physical Grid, Channel Order & Units

All inputs and outputs are strictly in **raw physical units** (normalization/denormalization and Fourier seasonal climatology decomposition occur inside `MonsoonPredictor`):

- **Spatial Grid:** `(32, 36)` at `1°` centres:
  - `LAT` (axis `-2`): `6.5, 7.5, ..., 37.5°N` (index `0` = South, index `31` = North)
  - `LON` (axis `-1`): `65.5, 66.5, ..., 100.5°E` (index `0` = West, index `35` = East)
- **Channel Order (axis `1`, fixed):**
  | Index | Name | Meaning | Unit | Physical Constraint |
  |---|---|---|---|---|
  | `0` | `t2m` | 2 m temperature | `K` | `[233.15, 333.15]` K (`-40°C` to `+60°C`) |
  | `1` | `tp` | Daily total precipitation | `mm/day` | `>= 0.0` |
  | `2` | `u10` | 10 m eastward wind | `m/s` | finite |
  | `3` | `v10` | 10 m northward wind | `m/s` | finite |
  | `4` | `msl` | Mean sea-level pressure | `Pa` | finite |
  | `5` | `tcwv` | Total column water vapour | `kg/m²` | `>= 0.0` |

---

## 4. Perturbation, Time Progression & Determinism Guarantees

1. **Perturbation Semantics:** If `perturbation` is provided, `MonsoonPredictor` adds `perturbation` (`[6, 32, 36]`) **only to `init_states[-1]`** in physical units **before** normalizing.
   - *Warm Bay of Bengal (`8–20°N, 82–94°E`):* `+3.0 K` on `t2m` (`ch 0`), `+0.15 * init_states[-1, 5]` on `tcwv` (`ch 5`).
   - *Arabian Sea Monsoon Stall (`8–20°N, 65–75°E`):* `-0.40 * init_states[-1, 2..3]` on `u10, v10` (`ch 2, 3`).
2. **Seasonal Encoding (`doy_sincos`):** Input `doy_sincos` corresponds to `init_states[-1]`. Step `k=0` (`rollout[0]`, day `doy + 1`) uses `doy_sincos`, and each subsequent step rotates `[sin, cos]` forward by `2π / 365`.
3. **Zero-Shock Consistency:** `perturbation = zeros(6, 32, 36)` matches `perturbation = None` deterministically (`max |diff| == 0.0`).
4. **Offline Compliance:** `ml/inference.py` and `ml/model.py` import only `json`, `math`, `pathlib`, `numpy`, and `torch`, keeping `ml/train.py` and `data_pipeline/` cleanly outside the `/simulate` import graph.
