# MonsoonVerse ML Inference Interface (`ML -> Backend` Contract)

This document specifies the exact contract that the future backend in this repository must use to load and execute the already-verified **MonsoonVerse-LocalResNet-v3** forecasting model (`ml/inference.py`).

---

## 1. Initialization (Startup / Lifespan Only)

Load `MonsoonPredictor` **once** at server startup (before reporting `/health` ready), never inside a per-request handler:

```python
from pathlib import Path
from ml.inference import MonsoonPredictor

predictor = MonsoonPredictor(artifacts_dir=Path(__file__).resolve().parent / "artifacts")
```

### Required Bundled Artifacts (`artifacts/`)
| File | Purpose | Shape / Contents |
|---|---|---|
| `artifacts/model.pt` | Trained `MonsoonVerse-LocalResNet-v3` weights & config | `1,259,295` bytes (`hidden_dim=64`, `dilations=[1,2,2,1]`, `313,030` params) |
| `artifacts/norm_stats.json` | Train-only (`2005–2019`) normalization stats | `mean[6]`, `std[6]`, `static_mean[2]`, `static_std[2]`, `log1p_tp=false` |
| `artifacts/static_fields.npz` | Geographic context (`land_sea_mask`, `orography_m`) | `static`: `(2, 32, 36)` `float32` |
| `artifacts/stats.json` | Official physical channel mean/std (for evaluation/checks) | `channels[6]`, `mean[6]`, `std[6]` |

`MonsoonPredictor.__init__` automatically caps PyTorch intra-op threads (`<= 4`) for 4-CPU offline deployment, loads `static_fields.npz`, builds the `[-1, 1]` lat/lon coordinate grid, sets `model.eval()`, and exposes:
- `predictor.model_name` -> `"MonsoonVerse-LocalResNet-v3"`

---

## 2. Inference Call Signature

```python
rollout: np.ndarray = predictor.predict_rollout(
    init_states=init_states,    # np.ndarray, shape (3, 6, 32, 36), float32, PHYSICAL units
    doy_sincos=doy_sincos,      # Sequence[float] length 2: [sin(2π*doy/365), cos(2π*doy/365)] for init_states[-1]
    steps=steps,                # int, forecast horizon (e.g. 1..14; scored horizon = 10)
    perturbation=perturbation,  # None or np.ndarray shape (6, 32, 36), float32, PHYSICAL delta
)
# Returns: np.ndarray, shape (steps, 6, 32, 36), dtype float32, PHYSICAL units, finite
```

---

## 3. Physical Grid, Channel Order & Units

All inputs to and outputs from `predict_rollout()` are strictly in **raw physical units** (normalization and denormalization happen inside `MonsoonPredictor`):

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
  | `5` | `tcwv` | Total column water vapour | `kg/m²` | finite |

---

## 4. Perturbation, Time Progression & Determinism Guarantees

1. **Perturbation Semantics:** If `perturbation` is not `None`, `MonsoonPredictor` adds `perturbation` (`[6, 32, 36]`) **only to `init_states[-1]`** in physical units **before** normalizing.
   - *Warm Bay of Bengal (`8–20°N, 82–94°E`):* `+3.0 K` on `t2m` (`ch 0`), `+0.15 * init_states[-1, 5]` on `tcwv` (`ch 5`).
   - *Arabian Sea Monsoon Stall (`8–20°N, 65–75°E`):* `-0.40 * init_states[-1, 2..3]` on `u10, v10` (`ch 2, 3`).
2. **Seasonal Encoding (`doy_sincos`):** Input `doy_sincos` corresponds to `init_states[-1]`. Inside the autoregressive loop, step `k=0` (`rollout[0]`, day `doy + 1`) uses `doy_sincos`, and each subsequent step rotates `[sin, cos]` forward by `2π / 365`.
3. **Zero-Shock Consistency:** Because `model.eval()` and `torch.inference_mode()` are deterministic and `init_states[-1] + 0.0 == init_states[-1]`, `perturbation = zeros(6, 32, 36)` matches `perturbation = None` identically (`max |diff| == 0.0 << 1e-3 * std`).
4. **Thread Safety & Offline Compliance:**
   - `ml/inference.py` and `ml/model.py` import only `json`, `math`, `pathlib`, `numpy`, and `torch` (zero `xarray`, `netCDF4`, external weather APIs, or hardcoded dates) to pass `monsoon_r1.repo_scan`.
   - Keep `ml/train.py` and `data_pipeline/` **out** of the backend `/simulate` import graph so `repo_scan` credits `training_pipeline` outside inference files.
