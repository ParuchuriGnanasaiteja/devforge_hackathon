# MonsoonVerse-LocalResNet-v3 — ML Improvement Investigation & Diagnostic Audit

**Repository:** `C:\Hackathons\devforge_hackathon`  
**Dataset Verified:** `data/india_climate_train.nc` (`6,209` days: `2005-01-01` to `2021-12-31`, `32 × 36`, `6` dynamic + `2` static channels)  
**Chronological Splits:** Train `2005–2019` (`5,478` days), Validation `2020–2021` (`731` days, `52` stride-14 evaluation windows)  
**Baseline Backup:** `experiments/v3_baseline_backup/` (SHA256 `91820434e4a5b66fd8796a068b17e235518714871fe220afa9296176f8598063`)

---

## 1. Current System Inspection

### 1.1 Exact Baseline Architecture (`ml/model.py`, `ml/inference.py`)
- **Model:** `MonsoonResNet` (`hidden_dim=64`, `num_blocks=4`, `dilations=[1, 2, 2, 1]`, `313,030` parameters).
- **Inputs (`24` channels at `32 × 36`):**
  - `hist_norm`: `[B, 3, 6, 32, 36]` flattened directly to `18` spatial channels (`t-2, t-1, t` concatenated without explicit temporal convolution or tendency differences).
  - `static_norm`: `[B, 2, 32, 36]` (`land_sea_mask` unstandardized `[0, 1]`, `orography_m` standardized).
  - `doy_map`: `[B, 2, 32, 36]` broadcast `[sin(2π·doy/365), cos(2π·doy/365)]` of `init_states[-1]`.
  - `coord_grid`: `[B, 2, 32, 36]` normalized `[-1, 1]` lat/lon grid.
- **Prediction Head:** Predicts normalized next-day delta (`hist_norm[:, -1] + delta`) on raw physical states (no anomaly decomposition relative to seasonal climatology).
- **Rollout Constraints:** Clamps `t2m in [233.15, 333.15] K`, `tp >= 0.0`, and (added in safety fix) `tcwv >= 0.0`.

### 1.2 Normalization, Pipeline, and Training Audit
- **Normalization Alignment:** Verified bit-for-bit (`max diff = 0.0`) that `Normalizer.fit(train_phys, static, log1p_tp=False)` on `2005–2019` reproduces `artifacts/norm_stats.json`, and `build_train_climatology` reproduces `artifacts/climatology.npy` (`max diff = 0.0`). Inference and training use identical statistics, coordinate grids, and DOY rotation (`2π/365`).
- **Training Pipeline (`ml/train.py`, `ml/loss.py`):**
  - Stage 1: `14` epochs at `horizon=1` (`5,475` train windows).
  - Stage 2: `8` epochs at `horizon=8` (`stride=3`, `1,823` train windows).
  - **Gap:** Zero training supervision beyond Day 8 (`Days 9–14` are pure out-of-horizon extrapolation).
  - **Loss (`MonsoonRolloutLoss`):** Latitude-weighted `SmoothL1` (`beta=1.0`), `ch_w=[1.0, 1.4, 1.0, 1.0, 1.0, 1.0]`, heavy-rain boost (`2.2×` above `10 mm/day`), spatial gradient L1 (`grad_weight=0.14`), and variance floor (`var_weight=0.08`, `min_ratio=0.65`). **Missing:** domain-mean bias/drift control, multi-horizon weighting, extreme rainfall / CSI structure supervision, and explicit dynamical/advective coupling.

---

## 2. Empirical Baseline Performance of `v3` (`data/india_climate_train.nc`, 52 Stride-14 Windows)

*(Note: slight `0.0001` differences vs `reports/validation_results.json` come from the `tcwv >= 0.0` safety floor in `ml/inference.py`.)*

| Lead Day | Mean `SS_best` | Mean `SS_persist` | Mean `SS_clim` | Heavy-Rain CSI (`>10mm`) | `t2m` RMSE (`SS_best`) | `tp` RMSE (`SS_best`) | `u10` RMSE (`SS_best`) | `v10` RMSE (`SS_best`) | `msl` RMSE (`SS_best`) | `tcwv` RMSE (`SS_best`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Day 1** | `+0.2320` | `+0.2320` | `+0.4694` | `0.5339` (`+0.1405`) | `0.8643` (`+0.1824`) | `4.1740` (`+0.2567`) | `0.7895` (`+0.2380`) | `0.7846` (`+0.2490`) | `150.95` (`+0.2751`) | `2.8933` (`+0.1906`) |
| **Day 4** | `+0.0784` | `+0.2601` | `+0.0784` | `0.3753` (`+0.1245`) | `1.6307` (`+0.0522`) | `6.1630` (`+0.0623`) | `1.5107` (`+0.0942`) | `1.3658` (`+0.0449`) | `257.79` (`+0.1145`) | `5.6376` (`+0.1020`) |
| **Day 8** | `+0.0166` | `+0.2339` | `+0.0166` | `0.2685` (`+0.0445`) | `1.8392` (**`-0.0113`**) | `7.0414` (`+0.0092`) | `1.7240` (`+0.0160`) | `1.4726` (`+0.0055`) | `300.06` (`+0.0394`) | `6.4159` (`+0.0409`) |
| **Day 10** | **`-0.0014`** | `+0.2570` | **`-0.0014`** | `0.2989` (`+0.0468`) | `1.8982` (**`-0.0759`**) | `7.2351` (`+0.0080`) | `1.6847` (`+0.0223`) | `1.5501` (`+0.0123`) | `279.15` (`+0.0011`) | `6.5338` (`+0.0236`) |
| **Day 14** | **`-0.0396`** | `+0.2748` | **`-0.0396`** | `0.3115` (`+0.0414`) | `2.0354` (**`-0.1296`**) | `6.3130` (`+0.0046`) | `1.6250` (**`-0.0205`**) | `1.4847` (**`-0.0373`**) | `299.24` (**`-0.0432`**) | `6.5046` (**`-0.0117`**) |

- **Systematic Drift Over 14 Days (52w):** Mean `msl` drifts `-7.33 Pa` (D1) -> `-33.42 Pa` (D4) -> `-54.69 Pa` (D8) -> `-44.40 Pa` (D14); mean `tcwv` drifts `-0.12` -> `-0.39` -> `-1.06 kg/m²` (D8/D10) -> `-0.57 kg/m²` (D14); `u10` drifts `+0.205 m/s` (D8).

---

## 3. Root-Cause Diagnosis of `v3` Failures

### 3.1 Why Forecast Quality Degrades Below Climatology at Days 8–14
1. **Predicting Total Fields Without Seasonal Decomposition:** `v3` predicts `X_{t+1} = X_t + delta` directly in total normalized physical space while being handed `coord_grid` and `doy_sincos`. As synoptic predictability decays past Day 5–7, any error in learning the seasonal baseline causes cumulative systematic drift (`-54.7 Pa` in `msl`, `-1.06 kg/m²` in `tcwv`, `-0.13` `t2m` skill at Day 14) instead of cleanly relaxing back toward the exact seasonal climatology `C(doy)`.
2. **8-Day Training Horizon Cutoff:** Training stopped at `H=8`; Days 9–14 are completely unsupervised during training, allowing drift and phase errors to compound unchecked.
3. **Flat History Representation:** Concatenating `t-2, t-1, t` blindly lacks explicit tendency (`x_t - x_{t-1}`) and curvature/acceleration features. Input Jacobian saliency shows `msl` relies almost equally on `t-1` (`0.453`) and `t` (`0.434`), whereas `tp` (`0.642`) and `v10` (`0.610`) are heavily anchored to `t` with weak multi-day trend filtering.

### 3.2 Why `monsoon_stall` Fails Propagation (`3.8%` across 52w, `0%` on 13 shock windows)
Empirical probe across all `52` stride-14 validation windows (`BOX_ARABIAN_SEA`, `-40%` on `u10, v10`):
- **Official 1-Frame Shock:** `propagates = 3.8%` (`cond1: late > 1.5*out_e[0]` = `36.5%`; `cond2: late > 0.02*peak` = `3.8%`). Inside `near_mask`, energy collapses monotonically (`92.33 -> 66.13 -> 46.86 -> 33.63 -> 26.03 -> 21.93 -> 19.75 -> 18.11` from D1 to D8), while outside `near_mask` energy stagnates at `[0.50, 1.11, 1.18, 1.05, 0.99, 1.04, 1.14, 1.20]` (failing `0.02 * 92.8 = 1.86`). At Day 8, outside response in `tcwv` (`0.050`) and `msl` (`0.056`) is virtually zero!
- **3-Frame Probe (`t-2, t-1, t` all shocked):** `cond1` jumps `36.5% -> 71.2%` and `propagates` increases `4×` (`3.8% -> 15.4%`), proving two distinct mechanisms:
  1. **Temporal Rebound to Unperturbed History:** Because `v3` sees `t-2, t-1` unperturbed and `u10/v10` assign `39–45%` saliency to `t-2` and `t-1`, single-frame wind shocks partially snap back toward `t-1`.
  2. **Missing Physical Wind-Moisture-Pressure Advection Coupling + Climatological Restoring Force:** Standard `3×3` conv layers lack bilinear advection terms (`u·∂q/∂x + v·∂q/∂y`, horizontal divergence `∇·V`, vorticity `ζ`), and raw-state training lets the network memorize the local climatological Somali jet speed at `(lat, lon, doy)` — actively damping wind anomalies inside the box rather than advecting reduced moisture flux eastward over peninsular India!

---

## 4. Scientific Hypothesis & Experimental Plan

To address **both** Day 8–14 skill collapse and `monsoon_stall` dynamical propagation without sacrificing Day 1–4 accuracy or CPU budget (`<= 4` threads, `< 5 s`, `< 6 GB`):

1. **Smooth Seasonal Anomaly Formulation (`X_t = C_fourier(doy_t) + X'_t`):**
   - Fit a smooth **4-harmonic circular Fourier climatology** strictly on `2005–2019` training data (`mean + sum_{k=1..4} [a_k sin(k·θ) + b_k cos(k·θ)]`, only `9 × 6 × 32 × 36` floats = `~240 KB`, continuous for any `[sin, cos]` without leap-year indexing jumps and valid under `repo_scan`).
   - Predict **anomaly dynamics** `X'_{t+1} = damps * X'_t + delta_theta(...)` (with physical `tp >= 0, tcwv >= 0, t2m in [233.15, 333.15]` enforced in reconstructed state), plus pass normalized `C(doy)` context so convection/winds remain state-dependent!
   - **Expected Benefit:** Eliminates Day 8–14 seasonal drift (`msl`, `tcwv`, `t2m`), keeps Day 10–14 skill positive vs climatology, and **removes the local climatological restoring drag on wind shocks** so `monsoon_stall` wind anomalies can advect!
2. **Physics-Aware Local Advection & Divergence/Vorticity Features (`Section 5B`):**
   - Compute purely local `3×3` central finite differences inside the model forward pass (`∂u/∂x + ∂v/∂y`, `∂v/∂x - ∂u/∂y`, moisture advection `u·∂q/∂x + v·∂q/∂y`, pressure gradient `∇msl`) and feed them alongside anomaly history. Strictly local (`radius=1`), zero global pooling, zero teleportation.
3. **Temporal Tendency + Multi-Scale Local Architecture (`Section 5A, 5B`):**
   - Compare **Flat Physics-Anomaly ResNet** (`dilations=[1,2,2,1]`, explicit `[x'_t, dx'_1, dx'_2]` + gated temporal fusion) vs **2-Level Local Multi-Scale UNet** (`32×36 -> 16×18 -> 32×36`, faster CPU runtime and faster synoptic wave propagation).
4. **Horizon-Weighted Physics Loss + 14-Day Curriculum (`Section 5C, 5D`):**
   - Add domain-mean drift penalty (`mean_err^2`), differentiable heavy-rain Soft-CSI / focal tail term, and extend rollout training to **`H=14`**!
   - Also test general (non-box-hardcoded!) **local dynamical perturbation consistency** if needed in an explicit ablation.

### Planned Controlled Experiments (`experiments/`)
- `v3_baseline_backup`: Reference `MonsoonVerse-LocalResNet-v3` (`313,030` params).
- `v4_anom_base`: Anomaly-space ResNet (`dilations=[1,2,2,1]`) + explicit temporal diffs (`dx1, dx2`) + `H=8` baseline loss (isolates anomaly formulation + temporal features).
- `v4_anom_phys`: `v4_anom_base` + local physics advection/divergence/vorticity features + drift/Soft-CSI loss (ablation on physics features + loss).
- `v4_multiscale_unet`: 2-level Local Multi-Scale UNet (`32×36 <-> 16×18`) + physics features + temporal gating (ablation on multi-scale spatial propagation).
- `v4_multihorizon_14d`: Winning architecture fine-tuned with **14-day curriculum (`H=14`)** and horizon-balanced loss (ablation on 14-day rollout training).
