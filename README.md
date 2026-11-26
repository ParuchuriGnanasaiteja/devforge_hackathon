# devforge_hackathon

## MonsoonVerse ML Component (`MonsoonVerse-LocalResNet-v3`)

This repository includes the verified **MonsoonVerse-LocalResNet-v3** regional climate forecasting and perturbation simulation ML component (`6.5°N–37.5°N`, `65.5°E–100.5°E`, `32 × 36` `1°` grid over India).

### Architecture & Artifacts
- **Model:** `MonsoonVerse-LocalResNet-v3` (`hidden_dim=64`, `dilations=[1, 2, 2, 1]`, `313,030` parameters)
- **Inference module:** `ml/inference.py` (`MonsoonPredictor("artifacts").predict_rollout(...)`)
- **Required artifacts (`artifacts/`):**
  - `artifacts/model.pt` (`1,259,295` bytes, plain Git binary checkpoint)
  - `artifacts/norm_stats.json` (train-only `2005–2019` normalization statistics)
  - `artifacts/static_fields.npz` (`[2, 32, 36]` `land_sea_mask` and `orography_m`)
  - Supporting evaluation files: `artifacts/stats.json`, `artifacts/climatology.npy`, `artifacts/model_metadata.json`

### Setup & ML Tests
Install ML dependencies (`requirements-ml.txt`):
```bash
pip install -r requirements-ml.txt
pytest -v tests/ml/
```

### Backend Integration Contract
See [`ML_INTERFACE.md`](ML_INTERFACE.md) for the exact `MonsoonPredictor` constructor, `predict_rollout()` signature, `[t2m, tp, u10, v10, msl, tcwv]` physical units, thread safety (`<= 4` CPU threads), and perturbation definitions (`warm_ocean`, `monsoon_stall`).

### Verified Offline Validation (`2020–2021`, 52 Windows — [`reports/final_model_comparison.md`](reports/final_model_comparison.md))
| Model Variant | Overall (`/70`) | RMSE Skill (`/30`) | Heavy-Rain CSI (`/15`) | Anti-Blur (`/10`) | Causality (`/15`) |
|---|---|---|---|---|---|
| `v1` | 50.26 | 24.56 | 2.72 | 10.00 | 12.98 |
| `v2` | 60.14 | 22.16 | 14.99 | 10.00 | 12.98 |
| **`v3` (Selected)** | **64.93** | **27.24** | **15.00** | **10.00** | **12.69** |

- **Known Limitation:** `warm_ocean` passes Day 4–8 outward propagation in `76.9%` of evaluation windows while `monsoon_stall` achieves `0%` on the formal Day 4–8 outward-propagation rate threshold (`late > 0.02 * peak`), even though it satisfies Day-1 localization (`99.4%`), stability (`100%`), and nonzero response checks.
- **Dataset Attribution:** Historical fields derived from ERA5 / WeatherBench 2 (CC BY 4.0). Do not commit raw NetCDF datasets (`india_climate_train.nc`).
