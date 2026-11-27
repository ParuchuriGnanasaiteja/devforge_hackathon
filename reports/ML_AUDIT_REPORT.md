# MonsoonVerse ML System Technical Audit Report (`MonsoonVerse-LocalResNet-v3`)

**Audit Date:** 2026-11-27  
**Repository Audited:** `devforge_hackathon` (commit `edc6aa824e7a2c9b03ba39c92ec9898e47ffc688`)  
**Model Audited:** `MonsoonVerse-LocalResNet-v3` (`artifacts/model.pt`, `313,030` parameters)  
**Target Environment:** Offline CPU-only container (`4 CPU cores`, `6 GB RAM`, `< 5.0 s` per 10-day rollout, `POST /health` + `POST /simulate`)

---

## 1. Executive Summary

An end-to-end technical audit was performed on the ML core, artifacts, data pipeline, evaluation scripts, tests, physical consistency, perturbation behavior, CPU runtime footprint, and FastAPI integration readiness of **MonsoonVerse-LocalResNet-v3** (`ml/`, `data_pipeline/`, `evaluation/`, `artifacts/`, `tests/ml/`, `ML_INTERFACE.md`), cross-checked against the hackathon evaluation contract in `yug-monsoon-kit` (`monsoon_r1`).

**Overall Verdict: `READY FOR INTEGRATION`** *(for FastAPI backend integration via `MonsoonPredictor`; **NOT YET `READY FOR HACKATHON SUBMISSION`** until Critical/High submission items below are completed).*

### Key Conclusions
- **What Works Today:** The standalone ML inference module (`ml/inference.py` + `ml/model.py` + `artifacts/`) is deterministic, thread-safe, purely offline, and conforms cleanly to `ML_INTERFACE.md`. On local Windows hardware (capped at `4` intra-op CPU threads), cold model loading takes `12.05–34.02 ms`, warm 10-day inference averages `54.17–54.83 ms` (full JSON roundtrip `65.61 ms` vs `5,000 ms` limit), and peak process memory reaches `297.34 MB` (~5% of the `6 GB` limit). The existing test suite passes `15/16` tests (`1` skipped).
- **What Remains Unverified (`BLOCKED`):** The raw climate archive `india_climate_train.nc` is not present locally. Independent local verification of forecast accuracy on real held-out `2020–2021` ERA5 data is therefore **BLOCKED** (`test_seasonal_and_extreme_weather_windows` skipped; `evaluation.test_pipeline` failed with `FileNotFoundError`). Pre-existing accuracy metrics in `reports/` (`64.93 / 70` proxy score) cannot be independently reproduced in this environment.
- **What Is Missing / Broken for Hackathon Submission:**
  1. **`CRITICAL`:** No root `serve.py` implementing `POST /health` and `POST /simulate` exists yet, and `fastapi`/`uvicorn` are missing from `requirements-ml.txt` and `devforge-venv`. `monsoon_r1.repo_scan` currently scores **`4.0 / 15`** with a `critical` flag (`"no file serves /simulate"`).
  2. **`HIGH` (Scientific Validity):** `MonsoonPredictor` does not enforce `tcwv >= 0.0`, producing **physically impossible negative total column water vapour** (`-0.961 kg/m²` over the Tibetan Plateau in January climatology rollouts, and down to `-13.46 kg/m²` under extreme heat stress).
  3. **`HIGH` (Causality & Long-Range Accuracy):** Independent perturbation sweeps on 12 seasonal climatology windows confirm `monsoon_stall` (`-40%` Arabian Sea wind) fails outward propagation **`0%` (0/12 months)** (`0%–3.85%` in existing repo diagnostics), while existing reports show Day 8–14 RMSE crossing below climatology (`SS = -0.0012` at Day 8 to `-0.0340` at Day 14 across `715` windows) and severe compression of extreme rainfall (`>= 50 mm/day` mean `14.84` vs `67.12 mm/day` at Day 4).

---

## 2. Repository and Architecture Findings

### Verified Architecture (`ml/model.py`, `ml/inference.py`)
- **Model Topology:** `MonsoonResNet` takes `24` input channels (`3 * 6` dynamic normalized history + `2` static fields + `2` repeated `[sin, cos]` DOY + `2` normalized `[-1, 1]` lat/lon coordinates), applies a `3×3` conv stem (`hidden_dim=64`, `SiLU`), `4` `LocalResBlock` modules (`dilations=[1, 2, 2, 1]`, `padding_mode="replicate"`, learnable per-channel residual `scale` initialized to `0.25`), and a `3×3` residual `head` predicting normalized next-day delta (`hist_norm[:, -1] + delta`).
- **Checkpoint Integrity:** `artifacts/model.pt` (`1,259,295` bytes) is a real PyTorch zip archive (`PK` header, SHA256 `91820434e4a5b66fd8796a068b17e235518714871fe220afa9296176f8598063`) matching `artifacts/model_metadata.json` (`313,030` parameters, `hidden_dim=64`, `dilations=[1, 2, 2, 1]`).
- **Execution & Device Behavior:** Loaded via `torch.load(..., map_location="cpu", weights_only=True)`, `self.model.eval()`, and `@torch.inference_mode()`. No GPU/CUDA assumptions, no mutable buffers (`BatchNorm`/`Dropout` absent), and no unintended weight updates.
- **Import Isolation:** AST inspection confirms `ml/model.py` imports only `__future__`, `torch`, `torch.nn`; `ml/inference.py` imports only `__future__`, `json`, `math`, `ml.model`, `numpy`, `pathlib`, `torch`, `typing`. Zero training (`ml/train.py`, `ml/loss.py`), dataset (`xarray`, `netCDF4`, `data_pipeline`), or network dependencies are imported at inference time.

### Architectural Weaknesses Identified
1. **Local-Only Receptive Field & Over-Damped Momentum (`ml/model.py`):** Per-step spatial receptive field radius is `12` grid cells (`25×25` kernel equivalent) with no multi-scale downsampling (`UNet`) or attention. Combined with single-frame shock application (`init[-1]`), localized wind anomalies (`u10`, `v10`) relax back toward the unperturbed `init[-3], init[-2]` history and fail to trigger outward barotropic/moisture adjustment (`monsoon_stall` propagation `0%`).
2. **8-Day Training Horizon Drift (`ml/train.py`, `artifacts/model_metadata.json`):** Stage 2 autoregressive training stopped at `rollout_horizon_train=8`. Extending rollouts to Days 9–14 relies purely on out-of-distribution extrapolation, manifesting as compounding negative `msl` and `tcwv` drift and RMSE regression past climatology by Day 8.
3. **Default Config Mismatch (`ml/model.py`):** `MonsoonResNet.__init__` defaults to `hidden_dim=48` and its docstring cites `dilations=(1,2,1,1)` (`v1`), whereas `v3` uses `hidden_dim=64, dilations=[1, 2, 2, 1]`. Safe when instantiated via `MonsoonPredictor` (which passes `ckpt["model_config"]`), but brittle if instantiated directly.
4. **Silent `nan_to_num` Masking (`ml/inference.py:164`):** `np.nan_to_num(rollout_phys, nan=0.0, posinf=333.15, neginf=0.0)` maps `posinf` across *any* channel (e.g., `msl` or `tp`) to `333.15` (the temperature upper bound) and `nan` to `0.0` rather than failing loudly or clamping per-channel bounds.
5. **Missing Lower Bound on `tcwv` (`ml/inference.py:155-156`, `ml/train.py:51-53`):** Only `t2m` and `tp` are clamped during rollout; `tcwv` (column water vapour mass, `kg/m²`) has no `>= 0.0` enforcement.

---

## 3. Dataset and Preprocessing Findings

### Inspected Pipeline (`data_pipeline/`, `ml/train.py`, `evaluation/baselines.py`, `yug-monsoon-kit/monsoon_r1/build_dataset.py`)
- **Contract Alignment:** `data_pipeline/load_data.py` validates `"data"` and `"static"` variables, enforces exact channel ordering `("t2m", "tp", "u10", "v10", "msl", "tcwv")`, checks `LAT` (`6.5..37.5`, `32`) and `LON` (`65.5..100.5`, `36`), rejects non-finite values, rejects precipitation `< -1e-6`, clamps `[-1e-6, 0.0)` ERA5 regridding noise to `0.0`, and asserts strict 1-day continuity with zero missing days.
- **Train / Validation Separation & Leakage Audit:**
  - `chronological_split_indices` enforces disjoint splits: `train <= 2019-12-31` (`5,478` days) and `val >= 2020-01-01` (`731` days).
  - `MonsoonWindowDataset` builds sliding windows strictly inside a single split, eliminating cross-boundary leakage.
  - **Artifact Leakage Check Passed:** `artifacts/norm_stats.json` (`mean=[292.3389, 3.6031, 0.9036, 0.1963, 101118.65, 29.9132]`) matches `artifacts/climatology.npy` global means (`[292.3317, 3.5973, 0.9012, 0.1948, 101119.19, 29.8895]`) and differs properly from `artifacts/stats.json` (`[292.3568, 3.6181, 0.8877, 0.1913, 101122.08, 30.0335]`, computed over full `2005–2021`). Static `orography_m` in `artifacts/static_fields.npz` (`mean=1215.95556640625`, `std=1763.9840087890625`) matches `norm_stats.json` identically.
- **Training vs Inference Consistency:** Coordinate grid (`make_coord_grid()`), static normalization (`land_sea_mask` untouched, `orography_m` standardized), `doy_sincos` convention (`init_states[-1]`), `2*pi/365` daily rotation (`advance_doy_sincos`), physical bounds (`tp >= 0`, `t2m in [233.15, 333.15]`), and `log1p_tp=false` match identically between `ml/train.py` and `ml/inference.py`.
- **No Synthetic Training/Eval Abuse:** No synthetic or placeholder data is used in training or validation scripts (`tests/ml/` uses synthetic Gaussian fields strictly for unit/stability tests).

### Preprocessing & Data Risks
1. **No Independent Local Test Set:** `2020–2021` (`val`) served simultaneously for Stage 1/Stage 2 best-epoch checkpointing (`ml/train.py`), `v1/v2/v3` architecture selection (`evaluation/compare_models.py`), and reported validation scores (`reports/`). True out-of-sample generalization rests on unseen `2023+` blind judge windows.
2. **Cross-Dataset Source Shift Risk:** Per `monsoon_r1/build_dataset.py`, `2005–2021` training/validation data derives from WeatherBench2 conservative 1° ERA5, whereas post-`2023-01-10` evaluation windows derive from ARCO-ERA5 0.25° hourly fields box-averaged with `[0.5, 1, 1, 1, 0.5]/4`. Subtle regridding distribution shifts cannot be checked locally.
3. **Hardcoded Linux Paths & Missing Hyperparameter Provenance:** `ml/train.py`, `evaluation/evaluate.py`, and `tests/ml/test_ml_comprehensive.py` default to `/home/gnanasaiteja/monsoon_data/india_climate_train.nc` (unlike `data_pipeline/load_data.py` which uses `MONSOONVERSE_DATASET_PATH` / `data/india_climate_train.nc`). Also, `ml/train.py` defaults correspond to `v1` while `model_metadata.json` omits `var_weight`, `var_min_ratio`, `heavy_rain_boost`, `s2_stride`, `batch_size`, `lr`, and `seed` used for `v3`.
4. **Leap-Year `doy_sincos` Boundary:** `date_to_doy_sincos` uses `tm_yday` (`1..366`), whereas `advance_doy_sincos` rotates by fixed `2*pi/365`, introducing a `~0.017 rad` (`1`-day) seasonal phase offset across `Dec 31` of leap years.

---

## 4. Test Results

### Existing Suite (`pytest -vv tests/ml/`)
- **Result:** **`15 PASSED, 1 SKIPPED`** in `2.96s` (`C:\Hackathons\devforge-venv\Scripts\pytest.exe`).
- **Passed (`15`):** Artifact presence/validity, `v3` architecture/parameter count (`313,030`), normalization roundtrip, `doy_sincos` rotation, horizons `1/4/8/10` + `1..14` prefix consistency, input shape/NaN/Inf/step/doy/perturbation rejection, determinism + 4-worker thread isolation, static fields consistency, repo reproducibility, zero-perturbation and synthetic shock sanity.
- **Skipped (`1`):** `tests/ml/test_ml_comprehensive.py::test_seasonal_and_extreme_weather_windows` — **`BLOCKED`** (`Reason: External india_climate_train.nc unavailable`).

### Additional Audit Commands Executed
- `python -m evaluation.test_pipeline`: **`BLOCKED` / Failed (`EXIT=1`)** with `FileNotFoundError: Dataset not found: data\india_climate_train.nc`.
- `monsoon_r1.repo_scan.scan(".")`: **`4.0 / 15` (`anti_cheat_points: 0.0`, `code_health_points: 4.0`)** — flagged **`critical: "no file serves /simulate"`**, `frontend_present: false`, `server_separate_from_ui: false`.
- Independent Phase 5, 6, and 7 verification scripts (`audit_phase5.py`, `audit_phase6.py`, `audit_phase7.py` in scratch): **All executed and verified**.

---

## 5. Model Accuracy and Baseline Comparison

> **VERIFICATION STATUS — `BLOCKED` LOCALLY:**  
> Because `india_climate_train.nc` is unavailable in the local workspace, **independent model accuracy could NOT be measured on real climate observations**. No real forecast accuracy is claimed from synthetic or climatology inputs. The metrics summarized below are extracted from **pre-existing repository diagnostic files** (`reports/validation_results.json`, `reports/ml_diagnostics/forecast_accuracy.json`) produced on the training host and remain **unverified independently**.

### Reported Validation Summary (`2020–2021`, Pre-Existing Repo Reports)
- **52 Stride-14 Windows (`reports/validation_results.json`):** Estimated Track 2 ML Proxy Score = **`64.93 / 70`** (RMSE Skill `27.24 / 30` [`mean_ss = 0.1090`], Heavy-Rain CSI `15.00 / 15` [`mean_csi_skill = 0.1032`], Anti-Blur `10.00 / 10`, Causality `12.69 / 15`). Day-4 beats persistence across all 6 channels (`mean_ss_persist = +0.2601`).
- **All 715 Sliding Windows (`reports/ml_diagnostics/forecast_accuracy.json`):** Note that `forecast_accuracy.json` provides `RMSE`, `MAE`, `Bias`, `SS_vs_persist`, `SS_vs_clim`, `SS_vs_best_ref`, and pooled `CSI (>10 mm/day)` for Days 1–14, but **does not contain per-channel temporal correlation (`ACC` / Pearson `r`)** (it only reports Day-1/4/8 rainfall spatial pattern correlation and cross-channel residual correlation).

| Lead Day | Mean `SS_vs_persist` | Mean `SS_vs_clim` | Mean `SS_vs_best` | `v3` CSI (`>10mm`) | Persist CSI | Clim CSI | `t2m` RMSE (Clim) | `tp` RMSE (Clim) | `msl` Bias (Pa) | `tcwv` Bias (kg/m²) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Day 1** | `+0.2451` | `+0.4744` | **`+0.2451`** | `0.5303` | `0.4295` | `0.2678` | `0.850` (`1.754`) | `4.477` (`6.797`) | `-4.50` | `-0.201` |
| **Day 3** | `+0.2545` | `+0.1420` | **`+0.1420`** | `0.3748` | `0.2388` | `0.2678` | `1.486` (`1.757`) | `6.174` (`6.797`) | `-23.56` | `-0.371` |
| **Day 4** | `+0.2534` | `+0.0872` | **`+0.0872`** | `0.3480` | `0.2179` | `0.2679` | `1.610` (`1.757`) | `6.436` (`6.796`) | `-29.64` | `-0.427` |
| **Day 5** | `+0.2523` | `+0.0513` | **`+0.0513`** | `0.3310` | `0.2076` | `0.2679` | `1.691` (`1.758`) | `6.587` (`6.796`) | `-33.86` | `-0.477` |
| **Day 7** | `+0.2494` | `+0.0109` | **`+0.0109`** | `0.3132` | `0.2048` | `0.2680` | `1.797` (`1.759`) | `6.709` (`6.795`) | `-39.40` | `-0.562` |
| **Day 8** | `+0.2479` | `-0.0012` | **`-0.0012`** | `0.3077` | `0.2036` | `0.2680` | `1.834` (`1.758`) | `6.743` (`6.795`) | `-40.79` | `-0.596` |
| **Day 10** | `+0.2526` | `-0.0175` | **`-0.0175`** | `0.3000` | `0.2009` | `0.2682` | `1.892` (`1.757`) | `6.779` (`6.794`) | `-43.26` | `-0.643` |
| **Day 14** | `+0.2684` | `-0.0340` | **`-0.0340`** | `0.2962` | `0.1836` | `0.2681` | `1.949` (`1.756`) | `6.805` (`6.793`) | `-48.64` | `-0.688` |

*Per-channel MAE on 715w (Day 1 -> Day 14):* `t2m` `0.579 -> 1.389 K`; `tp` `1.997 -> 3.239 mm/d`; `u10` `0.590 -> 1.174 m/s`; `v10` `0.568 -> 1.032 m/s`; `msl` `93.2 -> 208.4 Pa`; `tcwv` `2.148 -> 4.758 kg/m²`.

### Reported Precipitation & Regime Caveats
- **Extreme Tail Compression:** Per `reports/ml_diagnostics/v3_complete_report.md` (and `rainfall_analysis.json`), at Day 4 `>= 50 mm/day` events average `14.84 mm/day` predicted vs `67.12 mm/day` observed (`-52.28 mm/day` bias), while light rain (`0.5–5 mm/day`) is overpredicted (`+2.24 mm/day`, Day-8 `FAR = 0.551`).
- **Day 8+ Crossover & Regimes:** Across `715` windows, `v3` beats persistence (`+0.245..+0.268`) at all leads, but crosses below climatology RMSE at **Day 8** (`370/715 = 51.7%` of windows lose to climatology at Day 8; `t2m` degrades to `SS = -0.1102` at Day 14). Winter western disturbances (`n=107`) report Day-4 `CSI = 0.0478` (`FAR = 0.878`), and monsoon onset windows (`n=27`) drop to `Day-8 mean_ss = -0.0722`.

---

## 6. Physical Consistency Findings

Tested directly locally using `MonsoonPredictor("artifacts")` across **12 monthly climatology 14-day rollouts** (`artifacts/climatology.npy`), **10 synthetic random rollouts**, and **6 extreme boundary scenarios**:

| Check | Observed Result | Physical Assessment |
| --- | --- | --- |
| **NaN / Inf** | `0` across all 12 climatology, 10 synthetic, and 6 extreme 14-day rollouts | **PASS** |
| **`t2m` Bounds** | `[247.72, 310.00] K` across 12 seasonal rollouts; clamped `[233.15, 333.15] K` on `220 K` extreme input | **PASS** |
| **`tp` Non-Negativity & Range** | Strictly `>= 0.0` (`max 28.31 mm/day` on climatology, `110.45 mm/day` on cyclone synthetic) | **PASS** (note negative *input* `tp=-10` is not rejected/sanitized before normalization) |
| **`msl` & Wind Speeds** | `msl` `[99,456, 103,101] Pa`; max wind `11.96 m/s` (climatology); `-26.0 Pa` mean 14d `msl` drift | **PASS** (exhibits systematic negative pressure drift) |
| **`tcwv` Non-Negativity** | **FAILED:** Jan 15 (`-0.961 kg/m²`, `87` cells), Feb 15 (`-0.186`, `22` cells), Nov 15 (`-0.061`, `8` cells), Dec 15 (`-0.840`, `42` cells), 10 synthetic (`34` cells), extreme heat (`-13.46`, `741` cells) | **DEFECT (`HIGH`):** Negative water vapour mass occurs over Tibetan Plateau (`35.5–36.5°N, 89.5–90.5°E`) starting Lead Day 4 |
| **Spatial Continuity** | Jul 15 Day-14 edge/interior `dy` ratio `[2.513, 0.613, 0.868, 1.320, 1.569, 0.876]` closely matches input `[2.392, 0.426, 1.190, 1.145, 1.904, 0.695]` | **PASS** (steep northern `t2m`/`msl` gradient is Himalayan topography, not padding artifact) |
| **14-Day Temporal Stability** | Normalized step-to-step RMS change smoothly decays `0.0345 std` (`D1->D2`) -> `0.0156 std` (`D13->D14`) | **PASS** (contractive, no divergence) |

**Scientific Justification for Physical Correction:** Enforcing `tcwv >= 0.0` (`kg/m²`) inside the autoregressive rollout (both during inference and differentiable training) is physically mandatory because column-integrated water vapour mass cannot be negative. However, clamping alone masks dry bias if not paired with bias diagnostics; it should be logged/audited during evaluation rather than hiding dry drift over high terrain.

---

## 7. Perturbation Test Results

All perturbation tests were verified directly against `MonsoonPredictor("artifacts")` and `monsoon_r1.scoring`:

1. **Contract & Isolation Semantics:**
   - Perturbation shape `(6, 32, 36)` and channel order `[t2m, tp, u10, v10, msl, tcwv]` verified.
   - Modifying `init_states[-1]` directly vs passing `perturbation`: **`max_abs_diff = 0.0` (exact match)**; modifying `init_states[0]` differs (`max_abs_diff = 68.0859`), proving shocks apply strictly to `init_states[-1]`.
   - Zero perturbation `np.zeros((6, 32, 36))` vs `perturbation=None`: **`max_abs_diff = 0.0`** (passes `NULL_TOL = 1e-3`).
2. **Single-Channel Coupling (`+1.0 std` in Bay of Bengal on Jul 15 climatology):**
   - `t2m` shock excites convective precipitation (`tp` RMS `0.177 -> 0.263 std` D1->D8) and circulation (`u10: 0.099 -> 0.256`, `v10: 0.101 -> 0.285`).
   - `msl` shock immediately generates geostrophic/ageostrophic winds (`u10: 0.187`, `v10: 0.258`) and `tp` (`0.266`) on Day 1.
   - `tcwv` shock induces sustained `tp` response (`0.165 -> 0.140`).
   - `u10` / `v10` shocks trigger Day-1 `tp` (`0.140 / 0.158`) but collapse rapidly (`u10: 0.350 -> 0.083 std` by Day 8) with weak `msl` feedback (`0.027`).
3. **Official Shocks Across 12 Monthly Climatology Windows:**
   - **`warm_ocean` (`+3.0 K t2m`, `+15% tcwv` over BoB):** `nonzero = 100%`, `localized = 100%` (D1 `near_frac = 0.983`), **`propagates = 100%` (12/12)**, `no_teleport = 100%` (`far_max = 0.0`), `stable = 100%` (`max_std = 1.221`). *(Note: `reports/ml_diagnostics/v3_complete_report.md` line 186 contains a typo stating `+3.5 K t2m`, whereas `perturbation_analysis.json` and `monsoon_r1.scoring` use `+3.0 K`.)*
   - **`monsoon_stall` (`-40% u10, v10` over Arabian Sea):** `nonzero = 100%`, `localized = 100%` (D1 `near_frac = 0.993`), **`propagates = 0%` (0/12 months)**, `no_teleport = 100%`, `stable = 100%` (`max_std = 1.862`). Because `init[-3], init[-2]` retain full jet winds and `v3` lacks pressure-wind coupling persistence, the single-day wind anomaly damps locally instead of propagating downstream. *(Still clears the Round 2 hard gate, which requires localized non-zero response on at least one shock.)*
4. **Small, Moderate & Extreme Magnitude Sweep (Jul 15, 14-day rollouts):**
   - `warm_ocean` at `0.1x, 0.5x, 1.0x, 3.0x, 10x` and `monsoon_stall` at `0.25x, 1.0x, 2.0x, 3.0x, 10x`, plus extreme shocks (`msl -5000 Pa`, `tp +100 mm/d`, `tcwv -60 kg/m²`, `t2m -60 K`), all remained **100% finite** with `max_std_14d == max_std_10d` (zero runaway temporal instability). Only extreme `3x–10x` / `-5000 Pa` / `+100 mm/d` shocks exceeded `STABLE_MAX_STD = 5.0` simply because the injected shock magnitude itself was `> 5 std`, while `tcwv -60 kg/m²` induced `5` negative `tcwv` cells.

---

## 8. CPU Performance and Memory Results

Measured directly on local Windows hardware (`Windows 11 AMD64`, `16` logical processors, `Python 3.14.0`, `torch 2.15.0` CPU) — **note that the hackathon evaluation container is constrained to `4 CPU cores` and `6 GB RAM` on Linux**, so absolute timings may vary modestly while remaining orders of magnitude inside limits:

| Metric | Measured Value (Local Windows) | Target Constraint | Status |
| --- | --- | --- | --- |
| Cold import (`torch` + `ml.inference`) | `2,148.35 ms` | Startup only (`/health` 120 s) | **PASS** |
| Model load (`MonsoonPredictor("artifacts")`) | `12.05 ms` (cold) / `34.02 ms` (warm) | Startup only | **PASS** |
| Cold-start first 10-day inference | `32.48 ms` | `< 5,000 ms` | **PASS** |
| Warm **1-day** inference (`4` threads, `N=50`) | mean `5.83–6.04 ms` (p95 `6.56–6.75 ms`, max `8.02 ms`) | — | **PASS** |
| Warm **10-day** inference (`4` threads, `N=50`) | mean `54.17–54.83 ms` (p95 `55.83–59.16 ms`, max `63.38 ms`) | `< 5,000 ms` | **PASS** (~90× margin) |
| Warm **14-day** inference (`4` threads, `N=50`) | mean `73.95–76.57 ms` (p95 `77.28–80.34 ms`, max `83.64 ms`) | — | **PASS** |
| Warm **10-day / 14-day** (`1` thread fallback) | 10d mean `94.99 ms` (max `109.98 ms`); 14d mean `141.16 ms` | `< 5,000 ms` | **PASS** |
| End-to-end 10d JSON wire roundtrip | decode `4.28 ms` + ML `23.90 ms` + encode `37.43 ms` = **`65.61 ms`** (`1,261.3 KB` out) | `< 5,000 ms`, `< 80 MB` | **PASS** |
| Process RSS Memory | Python+NumPy `32.08 MB` -> `torch` `269.65 MB` -> Model `275.47 MB` -> Peak **`297.34 MB`** | `<= 6,144 MB` (`6 GB`) | **PASS** (< 5% budget) |
| Thread Configuration | `torch.get_num_threads() == 4` after `__init__` (`min(4, max(1, ...))`) | `4` CPU cores | **PASS** |

---

## 9. Offline Readiness

- **ML Core Offline Compatibility (`PASS`):** `ml/model.py`, `ml/inference.py`, and all required runtime artifacts (`artifacts/model.pt`, `artifacts/norm_stats.json`, `artifacts/static_fields.npz`) are local files inside the repo. No Hugging Face downloads, external climate APIs, or network calls occur during startup or inference.
- **Repository Offline Submission Scan (`FAIL`):** `monsoon_r1.repo_scan.scan(".")` currently yields **`4.0 / 15`** (`anti_cheat_points = 0.0`, `code_health_points = 4.0`) solely because **no `serve.py` / `/simulate` endpoint exists yet** (`"no file serves /simulate"`). Once `serve.py` imports only `ml.inference` (avoiding `ml/train.py`, `data_pipeline/`, `xarray`, `netCDF4`, and hardcoded dates), anti-cheat checks will pass `8.0 / 8.0`.

---

## 10. API Integration Readiness

### `MonsoonPredictor` Interface Verification (`ML_INTERFACE.md`)
- `predict_rollout(init_states, doy_sincos, steps, perturbation=None)` returns `np.ndarray` of shape `(steps, 6, 32, 36)` and `dtype == float32` in physical units.
- **Repeated & Concurrent Stability:** `max_abs_diff = 0.0` across `100` sequential repeats and `16` concurrent calls across a 4-worker `ThreadPoolExecutor`. Re-instantiating `MonsoonPredictor` after parallel inference also succeeds cleanly.
- **Tested Error Handling:**
  - Wrong shapes/ranks for `init_states` and `perturbation`: raises `ValueError`.
  - `NaN`/`Inf` in `init_states`, `doy_sincos`, or `perturbation`: raises `ValueError`.
  - Invalid `steps` (`-1`, `0`, `15`, `True`, `10.0`, `"10"`): raises `ValueError`; `np.int64(10)` accepted cleanly.
  - Missing `model.pt`, `norm_stats.json`, or `static_fields.npz`: raises `FileNotFoundError`.
  - Nested Python lists (`float32` / `float64`) matching JSON wire format: accepted cleanly.
- **Edge-Case Validation Gaps Found (Non-Breaking Fixes Recommended):**
  - `doy_sincos=[True, False]` and unnormalized vectors like `[0.0, 0.0]` or `[5.0, 5.0]` are accepted silently.
  - `dtype=bool` arrays for `init_states` / `perturbation` are accepted silently.
  - Nested lists containing `None` raise `TypeError` (from `np.asarray`) instead of `ValueError` — FastAPI must validate via Pydantic / catch `(ValueError, TypeError)`.
  - Physically invalid negative `tp` or `tcwv` inputs are not rejected or sanitized before model normalization.

### Official FastAPI Contract Status (`POST /health`, `POST /simulate`)
- **Missing Server Implementation:** `serve.py` is absent at the repository root, and `fastapi`/`uvicorn`/`pydantic` are absent from `requirements-ml.txt` and `devforge-venv`.
- **Integration Guidance:** Implement `serve.py` at repo root following `yug-monsoon-kit/monsoon_r1/template/serve.py` and `ML_INTERFACE.md`: load `MonsoonPredictor("artifacts")` **once** at startup/lifespan before `/health` reports `{"status": "ready", "model_name": predictor.model_name}`, support both nested JSON lists (canonical) and `{"b64": ..., "shape": [...]}` input arrays via `decode_array`, return `{"rollout": ..., "inference_ms": ...}`, and verify with `python -m monsoon_r1.schema_validator http://localhost:8000` and `monsoon_r1.repo_scan.scan(".")`.

---

## 11. Critical and High Issues

### Issue 1 (`CRITICAL`): Missing FastAPI Server (`serve.py`) and Serving Dependencies
1. **File & Function:** Repository root (`serve.py` missing); `requirements-ml.txt`.
2. **Exact Problem:** No FastAPI server exposes `POST /health` or `POST /simulate`, `fastapi`/`uvicorn` are not in `requirements-ml.txt` or `devforge-venv`, and `monsoon_r1.repo_scan` scores `4.0 / 15` (`anti_cheat_points: 0.0`, `critical: "no file serves /simulate"`).
3. **Why It Matters:** Automated judging requires `python serve.py --port 8000` listening on `0.0.0.0` offline and passing `monsoon_r1.schema_validator` and `monsoon_r1.repo_scan`.
4. **Recommended Solution:** Add root `serve.py` instantiating `MonsoonPredictor("artifacts")` once at startup/lifespan, implementing `POST /health` and `POST /simulate` (accepting nested JSON lists and optional `{"b64", "shape"}` payloads, catching `(ValueError, TypeError)` cleanly with HTTP `400`/`422`), and add `fastapi` and `uvicorn` to requirements. Keep `ml/train.py` and `data_pipeline/` completely out of `serve.py`'s import graph.
5. **Necessary Before Hackathon Submission:** **YES (Mandatory).**

### Issue 2 (`HIGH`): Local Forecast Accuracy Verification Is `BLOCKED`
1. **File & Function:** `data_pipeline/load_data.py::load_climate_archive`, `evaluation/evaluate.py::evaluate_model`, `tests/ml/test_ml_comprehensive.py::test_seasonal_and_extreme_weather_windows`.
2. **Exact Problem:** `india_climate_train.nc` is missing locally; `test_seasonal_and_extreme_weather_windows` is skipped and `evaluation/test_pipeline.py` fails with `FileNotFoundError`. Real-data forecast accuracy reported in `reports/` (`64.93 / 70`) could not be independently reproduced here.
3. **Why It Matters:** Running inference cleanly on synthetic data does not verify real forecast skill or the Day-4 persistence gate on held-out ERA5 data.
4. **Recommended Solution:** Obtain `india_climate_train.nc` on the integration/evaluation machine, set `MONSOONVERSE_DATASET_PATH`, and re-run `pytest -vv tests/ml/`, `python -m evaluation.test_pipeline`, and `python -m evaluation.evaluate` to independently verify all validation metrics before submission.
5. **Necessary Before Hackathon Submission:** **YES (Mandatory for verification).**

### Issue 3 (`HIGH`): Physically Impossible Negative Total Column Water Vapour (`tcwv < 0`)
1. **File & Function:** `ml/inference.py::MonsoonPredictor.__init__`, `predict_rollout` (lines 61–65, 154–156), `_denormalize_norm` (lines 95–104); `ml/train.py::rollout_forward` (lines 50–53).
2. **Exact Problem:** `MonsoonPredictor` clamps `tp >= 0.0` and `t2m in [233.15, 333.15]`, but never enforces `tcwv >= 0.0`. Rollouts on winter climatology (`Jan 15`, `Feb 15`, `Nov 15`, `Dec 15`) produce negative `tcwv` down to `-0.961 kg/m²` over the Tibetan Plateau (`87` cells in Jan 15 alone), and `-13.46 kg/m²` under extreme heat scenarios.
3. **Why It Matters:** Negative atmospheric column water vapour violates physical mass conservation, degrades scientific credibility in UI maps, and can propagate spurious drying errors in 14-day rollouts.
4. **Recommended Solution:** Precompute `self.tcwv_min_norm = float((0.0 - self.mean[5]) / self.std[5])` in `MonsoonPredictor.__init__`, clamp `nxt[:, 5] = torch.clamp(nxt[:, 5], min=self.tcwv_min_norm)` inside the autoregressive loop, and floor `out[..., 5, :, :] = np.maximum(out[..., 5, :, :], 0.0)` in `_denormalize_norm`. *(Note: does not alter `ML_INTERFACE.md` signatures, though any pre-existing validation metrics would need quick re-check if re-scored.)*
5. **Necessary Before Hackathon Submission:** **YES (Recommended before final submission, verify no regression on `evaluation/evaluate.py`).**

### Issue 4 (`HIGH`): Arabian Sea `monsoon_stall` Outward Propagation Failure (`0%` Pass Rate)
1. **File & Function:** `ml/model.py::MonsoonResNet`, `ml/inference.py::MonsoonPredictor.predict_rollout` (line 143), `ml/train.py` (`rollout_forward` / loss).
2. **Exact Problem:** Under the official `monsoon_stall` perturbation (`-40% u10, v10` on `init_states[-1]` over `8–20°N, 65–75°E`), the model fails `monsoon_r1.scoring.causality_checks["propagates"]` on `12/12` seasonal climatology windows (`0%`; matching `0%` on 13 stride-14 and `3.85%` on 52 validation windows in `reports/`). Wind anomaly energy collapses locally (`~89%` decay by Day 8) instead of coupling into pressure/moisture advection.
3. **Why It Matters:** Costs `~1.95–2.31 / 15` points on the causality component of Track 2 scoring and limits physical realism of wind-perturbation "what-if" scenarios in the UI.
4. **Recommended Solution:** Post-integration (for model `v4` if retraining is approved), add multi-scale receptive fields (`dilations=[1,2,4,2,1]` or lightweight UNet) and a directional counterfactual tangent/propagation auxiliary loss + vorticity/divergence coupling. Do **not** alter `v3` weights without full retraining and re-evaluation.
5. **Necessary Before Hackathon Submission:** **NO** (Round 2 hard gate requires propagation/localization on at least one shock, which `warm_ocean` passes; fix only if pursuing a higher causality score via retraining).

---

## 12. Recommended Improvements (Medium & Low)

### Issue 5 (`MEDIUM`): Day 8–14 Forecast Skill Regression Below Climatology & Extreme Rainfall Compression
1. **File & Function:** `ml/train.py::main` (`rollout_horizon=8`, `log1p_tp=False`), `ml/loss.py::MonsoonRolloutLoss`.
2. **Exact Problem:** Pre-existing validation diagnostics (`715` windows) show `SS_vs_best_ref` dropping below climatology at Day 8 (`-0.0012`) through Day 14 (`-0.0340`), compounding `msl` (`-48.6 Pa`) and `tcwv` (`-0.69 kg/m²`) drift, and severe compression of `>= 50 mm/day` rainfall (`14.84` vs `67.12 mm/day` at Day 4).
3. **Why It Matters:** Reduces 10–14 day forecast utility and understates extreme monsoon deluge magnitudes.
4. **Recommended Solution:** For a future `v4` training iteration (only with approval), formulate predictions as anomalies over `climatology.npy`, extend Stage-2 curriculum rollout to `10–12` days, and evaluate `log1p_tp=True` with calibrated dry/heavy loss terms.
5. **Necessary Before Hackathon Submission:** **NO** (official scored horizon is Days `1, 4, 8`; `v3` already scores `64.93 / 70` in pre-existing reports).

### Issue 6 (`MEDIUM`): Incomplete Input Sanitization & Type Guards in `predict_rollout`
1. **File & Function:** `ml/inference.py::MonsoonPredictor.predict_rollout` (lines 115–144, 164).
2. **Exact Problem:** (a) `doy_sincos` accepts `[True, False]` booleans and unnormalized vectors like `[0.0, 0.0]` or `[5.0, 5.0]`; (b) `init_states` and `perturbation` accept `dtype=bool` arrays and physically negative `tp`/`tcwv` inputs; (c) nested lists containing `None` raise `TypeError` instead of `ValueError`; (d) line 164 `np.nan_to_num(..., posinf=333.15)` maps infinities on any channel to `333.15`.
3. **Why It Matters:** FastAPI handlers catching only `ValueError` could return HTTP 500 on `TypeError`, and bad UI/client payloads (`tp < 0`, `bool`, `doy=[0,0]`) silently run inference.
4. **Recommended Solution:** Reject `bool` dtypes and non-numeric object arrays explicitly (raising `ValueError`), verify `0.95 <= hypot(sin, cos) <= 1.05` (or normalize/warn cleanly), sanitize/reject negative `tp`/`tcwv` inputs (`< -1e-6`), and raise `RuntimeError` if non-finite values ever emerge inside rollout instead of masking with `nan_to_num(..., posinf=333.15)`.
5. **Necessary Before Hackathon Submission:** **YES (Recommended hardening in `ml/inference.py` and `serve.py` input validation).**

### Issue 7 (`LOW`): Hardcoded Linux Paths, Metadata Provenance & Leap-Year DOY Rotation
1. **File & Function:** `ml/train.py` (lines 131, 259), `evaluation/evaluate.py` (line 271), `tests/ml/test_ml_comprehensive.py` (line 21), `ml/model.py` (lines 4, 42), `ml/inference.py` (`advance_doy_sincos`), `reports/ml_diagnostics/v3_complete_report.md` (line 186).
2. **Exact Problem:** (a) Several scripts hardcode `/home/gnanasaiteja/monsoon_data/india_climate_train.nc` instead of sharing `data_pipeline.load_data.DEFAULT_NC_PATH`; (b) `model_metadata.json` omits `var_weight`, `var_min_ratio`, `heavy_rain_boost`, `s2_stride`, `batch_size`, `lr`, and `seed`; (c) `ml/model.py` defaults to `v1` (`hidden_dim=48`, docstring `(1,2,1,1)`) instead of `v3` (`64`, `[1,2,2,1]`); (d) `advance_doy_sincos` rotates by `2*pi/365` across leap-year Dec 31 (`tm_yday=366`); (e) `v3_complete_report.md` line 186 typos `+3.5 K` instead of `+3.0 K`.
3. **Why It Matters:** Minor reproducibility, portability, and documentation clarity friction.
4. **Recommended Solution:** Unify `DEFAULT_NC_PATH` usage, log full CLI `vars(args)` in `model_metadata.json`, update `ml/model.py` docstring/defaults or document explicitly, and fix the `+3.0 K` typo in `v3_complete_report.md`.
5. **Necessary Before Hackathon Submission:** **NO.**

---

## 13. Final Readiness Verdict

**Verdict: `READY FOR INTEGRATION`**

- **FastAPI Backend Integration (`READY`):** `MonsoonPredictor` (`ml/inference.py`) satisfies the documented `ML_INTERFACE.md` contract (`predict_rollout`), loads artifacts once in `12–34 ms`, executes 10-day forecasts in `~54 ms` on 4 CPU threads (`65.61 ms` full JSON wire roundtrip vs `5,000 ms` limit) using `< 300 MB` RAM (`vs 6 GB` limit), is completely offline and deterministic (`0.0` diff across sequential & multi-threaded execution), and passes all 15 non-data tests. Backend integration (`serve.py`) can begin immediately without altering `MonsoonPredictor`'s API signature.
- **Hackathon Evaluation & Submission (`NOT YET READY`):** Before final submission, the team **must** (1) build root `serve.py` (`POST /health`, `POST /simulate`) and add `fastapi`/`uvicorn` to dependencies, passing `monsoon_r1.schema_validator` and `monsoon_r1.repo_scan`; (2) enforce `tcwv >= 0.0` clamping and tighten input type/dtype guards; and (3) run `pytest -vv tests/ml/`, `python -m evaluation.test_pipeline`, and `python -m evaluation.evaluate` with `india_climate_train.nc` present to independently confirm held-out forecast accuracy.
