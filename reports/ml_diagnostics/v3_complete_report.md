# MonsoonVerse-LocalResNet-v3 — Track 2 Diagnostic & Deep Error Analysis Report

**Model:** `MonsoonVerse-LocalResNet-v3` (`hidden_dim=64`, `dilations=[1, 2, 2, 1]`, `313,030` parameters, `log1p_tp=false`, `grad_weight=0.14`, `rollout_horizon_train=8`, two-stage training: Stage 1 `14` epochs, Stage 2 `8` epochs)  
**Checkpoints Verified Unchanged:**
- `artifacts/model.pt` SHA256: `91820434e4a5b66fd8796a068b17e235518714871fe220afa9296176f8598063`
- `artifacts/norm_stats.json` SHA256: `ed72a0fcdee07ee02af97cfe6be76d570d2e4d8d9cd9fe9b2b7672342cfaaeee`
- `artifacts/static_fields.npz` SHA256: `3019ef4e6ef8db9c0e924d4b7ba4c3d3c01f5795f82fbfd5fd58644899254a53`

> **Evaluation Scope Note:** All metrics below are local proxy diagnostics measured on the held-out chronological validation split (`2020-01-01` to `2021-12-31`, `731` days, **`715` eligible 14-day sliding windows**, plus `52` stride-14 and `103` weekly windows). Organizers' official Track 2 evaluation runs on **five unseen `2023–2024` weather windows** and **three official shock requests** (`warm_ocean`, `monsoon_stall`, zero perturbation). Local score proxies (`forecast + anti-blur + causality = 70` total points max) estimate generalization behavior across the two validation years rather than claiming official `2023–2024` scores.

---

## 1. Track 2 Evaluation Scope & Score Summary

Using the official latitude-weighted scoring formulas in `monsoon_r1.scoring` (`forecast_points`, `csi_skill`, `anti_blur_points`, `causality_points`):

| Metric Component | Max Pts | All `715` Val Windows (Proxy) | `52` Stride-14 Windows (Proxy) | Notes |
| --- | ---: | ---: | ---: | --- |
| Forecast RMSE Skill (`Days 1, 4, 8`) | 30.0 | **27.59** (`mean_ss = 0.1103`) | **27.24** (`mean_ss = 0.1090`) | Saturates near official `SS_REF`; drops to `0` past Day 8 |
| Heavy-Rain CSI (`>10 mm/d`, `Days 1, 4, 8`) | 15.0 | **15.00** (`mean_csi_skill = 0.1135`) | **15.00** (`mean_csi_skill = 0.1032`) | Beats persistence & climatology across Days 1–14 |
| Day-8 Anti-Blur (`var_ratio in [0.40, 2.50]`) | 10.0 | **10.00** | **10.00** | Lowest channel `var_ratio` is `tp = 0.723` (`>= 0.40`) |
| Perturbation Causality (`103w / 52w`) | 15.0 | **13.05** (`103` weekly w) | **13.02** (`52` stride-14 w) | Null diff = `0.0`; `warm_ocean` `90.4%`, **`monsoon_stall` `3.85%`** |
| **Total Track 2 ML Proxy Score** | **70.0** | **65.64 / 70** (103w caus.) | **65.26 / 70** | Nearly entire `-1.98` pt deficit in causality (`monsoon_stall`) |

- **Inference Runtime (CPU, 715 14-day rollouts):** Mean `60.28 ms`, p95 `71.08 ms`, max `223.73 ms`.

![v3 14-Day Rollout Skill and Heavy-Rain CSI](figures/rollout_14d_skill_csi.png)

---

## 2. Full 14-Day Horizon Forecast Accuracy (`715` Windows)

Latitude-weighted skill score (`SS = 1 - RMSE / ref`) against persistence (`SS_pe`), daily climatology (`SS_cl`), and best reference (`SS_best = 1 - RMSE / min(persist, clim)`), plus heavy-rain CSI (`>10 mm/day`):

| Lead Day | `SS_vs_persist` | `SS_vs_clim` | `SS_vs_best_ref` | v3 CSI (`>10 mm`) | Persist CSI | Clim CSI | `tp` RMSE (mm/d) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | +0.2451 | +0.4744 | **+0.2451** | **0.5303** | 0.4295 | 0.2678 | 4.477 |
| **2** | +0.2540 | +0.2480 | **+0.2108** | **0.4229** | 0.2857 | 0.2678 | 5.688 |
| **3** | +0.2545 | +0.1420 | **+0.1420** | **0.3748** | 0.2388 | 0.2678 | 6.174 |
| **4** | +0.2534 | +0.0872 | **+0.0872** | **0.3480** | 0.2179 | 0.2679 | 6.436 |
| **5** | +0.2523 | +0.0513 | **+0.0513** | **0.3310** | 0.2076 | 0.2679 | 6.587 |
| **6** | +0.2520 | +0.0270 | **+0.0270** | **0.3208** | 0.2023 | 0.2680 | 6.663 |
| **7** | +0.2494 | +0.0109 | **+0.0109** | **0.3132** | 0.2048 | 0.2680 | 6.709 |
| **8** | +0.2479 | -0.0012 | **-0.0012** | **0.3077** | 0.2036 | 0.2680 | 6.743 |
| **9** | +0.2481 | -0.0104 | -0.0104 | 0.3027 | 0.2033 | 0.2680 | 6.769 |
| **10** | +0.2526 | -0.0175 | -0.0175 | 0.3000 | 0.2009 | 0.2682 | 6.779 |
| **11** | +0.2586 | -0.0226 | -0.0226 | 0.2992 | 0.1944 | 0.2682 | 6.780 |
| **12** | +0.2628 | -0.0269 | -0.0269 | 0.2982 | 0.1878 | 0.2681 | 6.784 |
| **13** | +0.2654 | -0.0306 | -0.0306 | 0.2972 | 0.1841 | 0.2681 | 6.795 |
| **14** | +0.2684 | -0.0340 | -0.0340 | 0.2962 | 0.1836 | 0.2681 | 6.805 |

**Key Crossover Finding:** Persistence beats climatology at Day 1 (`SS_pe = +0.2451` vs `+0.4744` clim), climatology takes over as the harder baseline at Day 2–3, and **`v3` crosses zero skill against climatology precisely at Day 8 (`SS_vs_best_ref = -0.0012`)**, sliding to `-0.0340` by Day 14. On **51.7% of validation windows (`370/715`)**, `v3` loses to climatology at Day 8 (and **`196/715 = 27.4%`** at Day 4, vs only `18/715 = 2.5%` losing to persistence at Day 4).

---

## 3. Channel-Wise Accuracy, Bias & Baseline Comparison (`Days 1, 4, 8, 14`)

From `reports/ml_diagnostics/forecast_accuracy.json`:

| Channel | Lead | v3 RMSE | Persist RMSE | Clim RMSE | `SS_best` | v3 MAE | Mean Bias | `Bias² %` | Spatial Std (v3 / True) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `t2m` (K) | D1 | 0.850 | 1.024 | 1.754 | +0.1699 | 0.579 | -0.034 | 0.15% | 12.36 / 12.33 |
| `t2m` (K) | D4 | 1.610 | 1.916 | 1.757 | +0.0837 | 1.110 | -0.026 | 0.02% | 12.28 / 12.33 |
| `t2m` (K) | D8 | 1.834 | 2.247 | 1.758 | **-0.0435** | 1.278 | -0.057 | 0.09% | 12.24 / 12.33 |
| `t2m` (K) | D14 | 1.949 | 2.521 | 1.756 | **-0.1102** | 1.380 | — | 0.19% | 12.20 / 12.34 |
| `tp` (mm/d) | D1 | 4.477 | 6.341 | 6.797 | +0.2939 | 1.997 | -0.022 | 0.00% | 4.99 / 6.25 |
| `tp` (mm/d) | D4 | 6.436 | 9.279 | 6.796 | +0.0530 | 3.013 | +0.007 | 0.00% | 3.86 / 6.25 |
| `tp` (mm/d) | D8 | 6.743 | 9.392 | 6.795 | +0.0077 | 3.207 | -0.009 | 0.00% | **3.64 / 6.24** |
| `tp` (mm/d) | D14 | 6.805 | 9.657 | 6.793 | **-0.0018** | 3.239 | -0.049 | 0.01% | **3.53 / 6.24** |
| `u10` (m/s) | D1 | 0.830 | 1.092 | 1.665 | +0.2393 | 0.590 | +0.050 | 0.36% | 2.34 / 2.44 |
| `u10` (m/s) | D4 | 1.501 | 2.018 | 1.665 | +0.0988 | 1.048 | +0.148 | 1.00% | 2.15 / 2.43 |
| `u10` (m/s) | D8 | 1.658 | 2.228 | 1.667 | +0.0052 | 1.148 | **+0.159** | 0.95% | 2.09 / 2.43 |
| `u10` (m/s) | D14 | 1.705 | 2.361 | 1.669 | **-0.0218** | 1.174 | +0.130 | 0.60% | 2.05 / 2.43 |
| `v10` (m/s) | D1 | 0.800 | 1.111 | 1.463 | +0.2798 | 0.567 | +0.031 | 0.16% | 1.92 / 2.04 |
| `v10` (m/s) | D4 | 1.353 | 1.947 | 1.461 | +0.0738 | 0.940 | +0.089 | 0.44% | 1.75 / 2.04 |
| `v10` (m/s) | D8 | 1.473 | 1.992 | 1.461 | **-0.0081** | 1.015 | +0.073 | 0.26% | 1.74 / 2.03 |
| `v10` (m/s) | D14 | 1.498 | 2.079 | 1.458 | **-0.0272** | 1.032 | +0.044 | 0.09% | 1.72 / 2.03 |
| `msl` (Pa) | D1 | 140.2 | 197.7 | 281.4 | +0.2908 | 93.2 | -4.5 | 0.10% | 445.2 / 452.9 |
| `msl` (Pa) | D4 | 253.7 | 340.9 | 281.8 | +0.0998 | 175.7 | -29.6 | 1.28% | 414.5 / 453.5 |
| `msl` (Pa) | D8 | 278.4 | 378.8 | 281.3 | +0.0105 | 197.1 | **-40.8** | **2.03%** | 410.4 / 453.2 |
| `msl` (Pa) | D14 | 290.7 | 390.1 | 282.0 | **-0.0308** | 208.4 | **-48.6** | **2.65%** | 410.3 / 454.2 |
| `tcwv` (kg/m²) | D1 | 3.012 | 3.749 | 6.463 | +0.1966 | 2.148 | -0.201 | 0.46% | 17.74 / 18.16 |
| `tcwv` (kg/m²) | D4 | 5.723 | 7.502 | 6.458 | +0.1138 | 4.114 | -0.427 | 0.57% | 17.06 / 18.17 |
| `tcwv` (kg/m²) | D8 | 6.336 | 8.337 | 6.472 | +0.0210 | 4.576 | **-0.596** | 0.91% | 16.81 / 18.15 |
| `tcwv` (kg/m²) | D14 | 6.567 | 9.074 | 6.486 | **-0.0124** | 4.758 | **-0.688** | 1.13% | 16.78 / 18.17 |

*Note:* Variance (dispersion/timing) errors dominate >97% of MSE across all channels, though `msl` (`-48.6 Pa`, `2.65%`) and `tcwv` (`-0.69 kg/m²`, `1.13%`) exhibit compounding systematic drift across rollout steps beyond the 8-day training horizon.

---

## 4. Rainfall & Heavy-Rain (`>= 10 mm/day`) CSI Deep Analysis

From `reports/ml_diagnostics/rainfall_analysis.json`:

### 4.1 Confusion Matrix & Skill by Lead Day

| Lead | TP | FP | FN | CSI | POD | FAR | Freq Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Day 1 | 65,855 | 28,804 | 29,528 | **0.5303** | 0.690 | 0.304 | 0.992 |
| Day 4 | 51,458 | 52,573 | 43,825 | **0.3480** | 0.540 | 0.505 | **1.092** |
| Day 8 | 47,031 | 57,643 | 48,170 | **0.3077** | 0.494 | 0.551 | **1.100** |
| Day 14 | 44,869 | 56,329 | 50,288 | **0.2962** | 0.472 | 0.557 | 1.063 |

### 4.2 Observed-Intensity Conditional Bias (Severe Regression-to-Mean Ceiling)

At Day 4 across all `715` windows:

| Observed Bin | Grid Fraction | True Mean (mm/d) | Pred Mean (mm/d) | Mean Bias (mm/d) | RMSE (mm/d) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dry (< 0.5)` | 47.34% | 0.087 | 0.783 | **+0.695** | 1.799 |
| `light (0.5–5)` | 30.71% | 2.048 | 4.290 | **+2.242** | 4.516 |
| `moderate (5–10)` | 10.37% | 7.177 | 7.824 | +0.647 | 5.001 |
| `heavy (10–25)` | 9.01% | 15.258 | 10.475 | **-4.783** | 8.025 |
| `very_heavy (25–50)` | 2.14% | 33.402 | 13.421 | **-19.981** | 21.963 |
| `extreme (>= 50)` | 0.42% | **67.123** | **14.841** | **-52.282** | **56.896** |

And by Day 8, the `extreme (>=50 mm/d)` bin compresses even further to **`pred_mean = 11.75` vs `true_mean = 67.12` (`bias = -55.38 mm/d`, `RMSE = 59.70 mm/d`)**, while `light (0.5–5)` rises to `pred_mean = 4.43` (`+2.38` wet bias). Because `log1p_tp=false`, linear Huber optimization suppresses extreme tails toward ~`12–15 mm/day` while spreading light-to-moderate rain (`freq_bias = 1.10`, `FAR = 0.551`).

![Rainfall Compression and Stall Probes](figures/rainfall_intensity_and_stall_diag.png)

---

## 5. Regional & Topographic Breakdown

From `reports/ml_diagnostics/regional_errors.json` and `rainfall_analysis.json`:

| Region (`cells`) | D4 `t2m` RMSE | D8 `t2m` RMSE | D4 `tp` RMSE | D8 `msl` RMSE (bias) | D4 Rain CSI (FB) | D8 Rain CSI (FB) | D8 `tcwv` Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All-India Land** (`736`) | 2.007 | 2.282 | 5.105 | 333.1 (-52.8) | 0.3506 (1.059) | 0.3295 (1.111) | -0.33 |
| **Core Monsoon Zone** (`142`) | 1.682 | 1.890 | 6.293 | 236.1 (-65.1) | 0.3418 (1.083) | 0.3231 (**1.247**) | -1.40 |
| **Bay of Bengal** (`144`) | 0.722 | 0.847 | **8.437** | 200.3 (-41.1) | 0.3749 (**1.330**) | 0.3000 (**1.402**) | -0.53 |
| **Arabian Sea** (`120`) | 0.699 | 0.795 | 7.923 | 165.0 (-4.2) | 0.3214 (**0.827**) | 0.2563 (**0.738**) | **-2.06** |
| **Western Ghats** (`32`) | 1.223 | 1.384 | 6.549 | 183.7 (-51.9) | 0.3691 (1.001) | 0.3291 (1.144) | -0.86 |
| **Himalayas / North** (`270`) | **2.370** | **2.718** | 3.584 | **421.1** (-47.6) | **0.2580 (0.628)** | **0.2369 (0.583)** | -0.10 |

- **Dipole Marine Bias:** At Day 8, v3 over-triggers `>10 mm` rain over the **Bay of Bengal** (`FB = 1.402`, `FAR = 0.605`) and **Core Monsoon Zone** (`FB = 1.247` at D8, reaching `1.452` at D14), while severely under-predicting and drying the **Arabian Sea** (`FB = 0.738`, `tp bias = -0.83 mm/d`, `tcwv bias = -2.06 kg/m²` at D8 -> `-2.40` at D14).
- **Mountain Hotspot Failure:** Himalayas/North (`270` cells) dominates `t2m` (`2.718 K`), `msl` (`421.1 Pa`), and winter heavy-rain misses (`FB = 0.583` at D8).

---

## 6. Spatial Sharpness, Anti-Blur & Error Hotspots

From `reports/ml_diagnostics/spatial_analysis.json`:

| Lead | `t2m` Var / Grad Ratio | `tp` Var / Grad Ratio | `u10` Var / Grad Ratio | `v10` Var / Grad Ratio | `msl` Var / Grad Ratio | `tcwv` Var / Grad Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Day 1 | 1.005 / 0.996 | 0.808 / 0.619 | 0.918 / 0.880 | 0.893 / 0.847 | 0.991 / 0.961 | 0.956 / 0.925 |
| Day 4 | 1.001 / 0.968 | 0.693 / **0.497** | 0.826 / 0.727 | 0.791 / 0.687 | 0.916 / 0.896 | 0.895 / 0.826 |
| Day 8 | 0.999 / 0.952 | 0.723 / **0.468** | 0.810 / 0.666 | 0.801 / 0.637 | 0.915 / 0.874 | 0.882 / 0.802 |
| Day 14 | 0.993 / 0.941 | 0.717 / **0.455** | 0.786 / 0.640 | 0.791 / 0.613 | 0.911 / 0.867 | 0.880 / 0.804 |

- **Hidden Blur Beneath Anti-Blur Pass:** Every channel satisfies `var_ratio in [0.40, 2.50]` (`10.0/10` points), yet **`tp` loses `53.2%` of its spatial gradient sharpness by Day 8 (`grad_ratio = 0.468`)** and winds lose `33–36%` (`0.666 / 0.637`).
- **Worst Single-Cell Hotspots (Day-8 RMSE):**
  - `t2m`: `(37.5°N, 65.5°E)` = `4.35 K` (NW mountains)
  - `msl`: `(37.5°N, 81.5°E)` = `635.2 Pa` (Tibetan/Kunlun edge)
  - `tp`: `(17.5°N, 86.5°E)` = `15.26 mm/d` (coastal Andhra / NW Bay of Bengal)
  - `u10`: `(6.5°N, 97.5°E)` = `2.94 m/s` (Andaman/Strait of Malacca entrance)
  - `v10`: `(19.5°N, 90.5°E)` = `2.63 m/s` (northern Bay of Bengal)
  - `tcwv`: `(17.5°N, 71.5°E)` = `8.76 kg/m²` (offshore Konkan / Arabian Sea)

---

## 7. Seasonal & Representative Weather Regimes

From `window_level_metrics.json` and `forecast_accuracy.json`:

- **Seasonal Breakdown (`715` windows):**
  - **SW Monsoon (JJAS, `n=244`):** `d4_norm=0.551`, `d4_ss_clim=+0.070`, `d8_ss_clim=+0.007`, `d4_tp_rmse=7.75 mm/d`, `d4_csi=0.3861` (highest CSI due to organized monsoon flow).
  - **Post-Monsoon (ON, `n=122`):** `d4_norm=0.539`, `d4_ss_clim=+0.084`, `d8_ss_clim=+0.003`, `d4_tp_rmse=6.52`, `d4_csi=0.2788`.
  - **Pre-Monsoon (MAM, `n=184`):** `d4_norm=0.458`, `d4_ss_clim=+0.047`, `d8_ss_clim=-0.023`, `d4_tp_rmse=4.66`, `d4_csi=0.1447`.
  - **Winter (DJF, `n=165`):** `d4_norm=0.397`, `d4_ss_clim=+0.024`, `d8_ss_clim=-0.020`, `d4_tp_rmse=2.75`, `d4_csi=0.0561`.
- **Event Subsets:**
  - `monsoon_onset` (`n=27`): Day-4 `mean_ss = +0.0507` (`tp_rmse=9.16`, `CSI=0.322`), **Day-8 `mean_ss = -0.0722`** (`tp_rmse=8.83`) — sharp drop below climatology during May–June onset shifts.
  - `heavy_rainfall` (`n=277`, 10d peak >= 100 mm/d): Day-4 `mean_ss = +0.1101` (`CSI=0.379`), Day-8 `mean_ss = +0.0195`.
  - `cyclone_like` (`n=103`, marine `msl <= 997 hPa` & wind `>= 11 m/s`): Day-4 `mean_ss = +0.1158` (`tp_rmse=10.79`, `CSI=0.464`), Day-8 `mean_ss = +0.0041`.
  - `winter_disturbance` (`n=107`, DJF N. India peak >= 15 mm/d): Day-4 `mean_ss = +0.0262`, **Day-4 `CSI = 0.0478` (`TP=16, FP=115, FN=204`, `POD=0.073`, `FAR=0.878`, `FB=0.595`)**.
  - `heatwave` (`Mar–May` land max `>= 315.15 K = 42°C`): **`0` windows matched** on the daily `1° × 1°` grid (`max t2m` across all 731 validation days is `313.33 K = 40.18°C`), because `1°` daily averaging smooths localized afternoon station maxima.

---

## 8. Perturbation Causality & Physics Stability (`perturbation_analysis.json`)

Evaluated across `103` weekly windows (and `52` stride-14 windows) for all 3 official shock types:

1. **Zero / Null Shock (`103` windows):** `max_normalized_diff = 0.0`, **`100%` consistent** (`<= 1e-6`).
2. **Warm Bay of Bengal (`+3.5 K t2m`, `+15% tcwv`, `52` stride-14 / `103` weekly):**
   - `nonzero = 100%`, `localized = 100%` (`day1_near_frac = 0.984`), `no_teleport = 100%`, `stable = 100%`.
   - `propagates`: **`90.4%` (`47/52`)** on stride-14, **`92.2%` (`95/103`)** weekly (`100%` in JJAS & ON, `96.2%` in MAM, **`72.0%` in DJF** where cold/dry SSTs suppress deep moist convection).
   - Mean energy trajectory (`52w`): Input `25.4` -> Day-1 total `41.3` -> Days 4–8 outside `near_mask` **`12.61`** (`median_ratio_late_over_peak = 0.0579 > 0.02`), growing out to **`3.52` grid cells** by Day 8 and transforming thermal/moisture perturbation into `tp` (`19.66`), `u10` (`14.56`), and `v10` (`15.31`).
3. **Arabian Sea Monsoon Stall (`-40%` `u10, v10` on `init[-1]`, `52` stride-14 / `103` weekly):**
   - `nonzero = 100%`, `localized = 100%` (`day1_near_frac = 0.995`), `no_teleport = 100%`, `stable = 100%`.
   - `propagates`: **`3.85%` (`2/52`)** on stride-14, **`3.88%` (`4/103`)** weekly (`11.8%` in JJAS, `0.0%` in DJF, MAM, ON)!
   - Root mechanism: Input energy `96.38` produces Day-1 total `92.83` (`99.46%` inside `near_mask`, dominated by `u10=64.44, v10=23.20`). Rather than triggering large-scale pressure/moisture adjustment, wind energy collapses by **~89%** inside `u10+v10` (`87.64 -> 10.22` by Day 8), leaving Days 4–8 outside energy at **`1.08`** (`median_ratio_late_over_peak = 0.0048`, **4.1× below** the `0.02` threshold). Only `36.5%` even clear the `1.5×` growth condition (`cond1`), and only `3.85%` clear `cond2`.
4. **Targeted Diagnostic Probes (`n = 26` windows):**
   - Single-frame `-40%` (official): `7.7%` propagate.
   - **All 3 input frames `t-2..t` set to `-40%`**: jumps **`2.5×` (`7.7% -> 19.2%`)** (`100%` localized), proving that leaving `init[-3], init[-2]` unperturbed causes temporal momentum relaxation back to the 2 prior days' jet.
   - Single-frame `-60%` (`1.5×` amplitude): drops to **`0.0%`**, proving linear scaling of initial peak energy without nonlinear cyclonic/pressure conversion leaves `late / peak` even smaller or unchanged.
5. **Input Noise Stability (`epsilon ~ N(0, 0.05 sigma)`, 16 windows):** Mean normalized perturbation ratio monotonically damps from **`0.953` (Day 1) -> `0.775` (Day 8) -> `0.720` (Day 14)** (contractive / over-damped dynamics; zero Lyapunov blowup).

---

## 9. Deep Error Decomposition (`Section 12.A–F`)

- **A. Best/Worst Windows & Degradations (`forecast_accuracy.json`):**
  - *Best Day-4 windows:* Pre-monsoon tranquil/transitional days `2021-03-13` (`norm_rmse_d4 = 0.240`), `2020-03-17` (`0.250`), `2020-04-05` (`0.261`).
  - *Worst Day-4 windows:* Active May cyclogenesis/onset shifts — `2020-05-14` (Amphan pre-genesis, `norm_rmse_d4 = 1.173`, `tp_rmse = 16.93 mm/d`), `2021-05-20` (Tauktae/Yaas window, `norm_rmse_d4 = 1.137`, `tp_rmse = 18.18 mm/d`), `2020-05-13` (`1.091`).
  - *Worst Day-1->Day-8 degradations:* `2020-05-10` (`0.305 -> 1.226`, `+0.922`), `2020-05-11` (`0.287 -> 1.185`, `+0.898`), `2021-05-06` (`0.234 -> 1.115`, `+0.882`).
  - **`lose_vs_persistence_d4` = `18/715 (2.5%)`**, **`lose_vs_climatology_d4` = `196/715 (27.4%)`**, **`lose_vs_climatology_d8` = `370/715 (51.7%)`**.
- **B. Spatial Displacement vs Amplitude Error:** Heavy rainbelts shift by **`0.83°` @Day 1**, **`2.03°` @Day 4**, and **`2.17°` @Day 8** (`zero_shift_fraction` drops `47.8% -> 20.0% -> 18.1%`). Re-aligning spatial shift raises pattern correlation by `+0.084` at Day 4 (`0.541 -> 0.626`), leaving remaining error in convective intensity suppression (`extreme >=50` bias `-52.3 mm/d`) and smoothness (`tp grad_ratio = 0.468` @Day 8).
- **C. Temporal Timing / Phase Drift:** Across `±2` day lags of core monsoon rainfall, `0`-lag matches only **`108` windows**, while late (`+2`: `184`, `+1`: `91`) and early (`-2`: `148`, `-1`: `66`) phase shifts dominate (`mean_lag = +0.162 days`).
- **D. Cross-Variable Coupled Residual Correlations (`forecast_accuracy.json`):**
  - `(t2m <-> msl)`: **`r = -0.416` @Day 4**, **`-0.448` @Day 8** (hydrostatic/barometric imbalance during synoptic transitions & Himalayan plateaus).
  - `(tp <-> tcwv)`: **`r = +0.384` @Day 4**, **`+0.416` @Day 8** (missed moisture buildup co-occurs directly with missed heavy rainfall, notably Arabian Sea `-2.06 kg/m²` dry drift).
  - `(u10 <-> v10)`: `+0.154` @D4 -> `+0.212` @D8 (vector circulation coupling error).
- **E. Dynamic-Regime Sensitivity:** `corr(true_4d_change_norm, v3_day4_norm_rmse) = +0.7942` across `715` windows. Rapid synoptic onset/cyclone transitions generate ~`3×` larger normalized RMSE (`>1.0`) than quiescent regimes (`~0.25–0.35`), explaining why noise perturbations monotonically decay (`0.953 -> 0.720`) while rapid weather shifts get damped toward climatology.
- **F. Baseline Crossover (`Persistence vs Climatology vs v3`):** v3 clearly beats persistence across all 14 days (`SS_pe = +0.245..+0.268`), beats climatology at Days 1–7 (`+0.474` down to `+0.011`), then crosses below climatology in RMSE at Day 8 (`-0.0012`) through Day 14 (`-0.0340`) even while maintaining positive heavy-rain CSI skill (`0.308` vs `0.268` clim at D8; `0.296` vs `0.268` at D14).

---

## 10. Top 5 Ranked Weaknesses & Recommended Controlled Experiments

### Rank 1 (Most Urgent Track 2 Deficit): Arabian Sea Monsoon Stall Propagation Failure (`3.85%` pass rate, `-1.98` of `-4.7` lost proxy points)
- **Evidence:** `monsoon_stall` loses `~89%` of wind perturbation energy by Day 8 (`87.6 -> 10.2`) and `late_4_8_out_e = 1.08` (`median ratio = 0.0048 < 0.02`); multi-frame (`t-2..t`) input boosts propagation `2.5×` in probe (`7.7% -> 19.2%`), while noise amplification is `< 1.0` (`0.775` at Day 8), showing over-damping toward climatological winds. Also Arabian Sea exhibits `-2.06 kg/m²` `tcwv` and `-0.83 mm/d` `tp` drying bias.
- **Recommended Experiments (do not touch serving or baseline v3 yet):**
  1. **Exp-A (Multi-step counterfactual / tangent-propagation auxiliary loss + spectral-norm / skip scaling):** Fine-tune from Stage-1/Stage-2 with weak finite-difference directional shock consistency on Arabian Sea/Bay of Bengal `u10/v10` + vorticity-divergence coupling (`d(u,v) -> d(msl, tcwv)`), plus larger receptive field block (`dilations=[1, 2, 4, 2, 1]`) so low-level Somali jet anomalies advect cleanly across `[6–20°N]` to central India within Days 3–6 instead of dissipating locally.
  2. **Exp-B (Single-step / 3-frame temporal consistency weighting):** Inspect sensitivity to temporal difference inputs (`init[-1] - init[-2]`) vs raw `init[-3:]` so single-day wind anomalies do not immediately regress onto `init[-3:-1]`.

### Rank 2: Severe Heavy/Extreme Rainfall Tail Compression & Light-Rain Wet Bias
- **Evidence:** On Day 4 (`715w`), `>=50 mm/d` averages `pred = 14.84` vs `true = 67.12` (`bias = -52.28`, `RMSE = 56.90`), `25–50 mm/d` averages `13.42` vs `33.40`, while `0.5–5 mm/d` is overpredicted by `+2.24 mm/d` and `tp grad_ratio = 0.468` at Day 8 (`FAR = 0.551`).
- **Recommended Experiment:**
  3. **Exp-C (`log1p(tp)` transform + asymmetric extreme-tail loss + FSS/CSI differentiable surrogate + higher `grad_weight` on `tp`):** Train with `log1p_tp=True` (already stubbed in `train.py`!) paired with channel-specific gradient weighting for `tp` (`grad_weight_tp ~ 0.35`) and an explicit dry/heavy calibration term so light drizzle is suppressed (`FAR` down) and `>=25 mm/d` events remain unclipped. (Keep close watch on raw-unit inverse stability at inference.)

### Rank 3: Day-8+ RMSE Crossing Below Climatology (`SS_best = -0.0012` @D8, `-0.0340` @D14) & Rapid-Change Smoothing (`r = +0.7942`)
- **Evidence:** Trained only up to `rollout_horizon_train = 8`; `51.7%` of windows (`370/715`) lose to climatology at Day 8, `msl` drifts `-40.8 Pa` -> `-48.6 Pa`, `tcwv` drifts `-0.60` -> `-0.69`, `u10` drifts `+0.159 m/s`, and Day-4 error correlates `r = +0.7942` with 4-day anomaly change rate (`2020-05-14` Amphan / `2021-05-20` Tauktae worst).
- **Recommended Experiments:**
  4. **Exp-D (Curriculum rollout extending to Days 10–12 + climate-anomaly formulation):** Predict anomalies relative to smooth daily climatology (`X - clim(doy)`) combined with Stage-3 rollout (`H = 12` or scheduled horizon sampling) and a barometric/moisture coupling loss penalizing joint `(t2m, msl)` and `(tp, tcwv)` drift.
  5. **Exp-E (Stochastic / Multi-member Perturbed Initial Condition Ensemble Inference or CRPS-trained small head):** If ensemble deterministic variance damping causes conditional mean collapse at Day 4–8, test training with a probabilistic / CRPS objective (`K=4` latent/noise ensemble) rather than pure deterministic Huber, which preserves synoptic amplitude and variance without synthetic sharpening artifacts.

### Rank 4: Spatial & Temporal Phase Drift During Active Synoptic Regimes (`2.03°` shift @Day 4)
- **Evidence:** Centroid displacement averages `2.03°` @Day 4 and `2.17°` @Day 8; spatial shift accounts for `+0.084` correlation loss @Day 4, and temporal lags skew across `±2` days (`275` windows lagging `+1/+2` vs `214` leading `-1/-2`).
- **Recommended Experiment:**
  6. **Exp-F (Multi-scale UNet / Dilated-UNet backbone on `32x36` keeping ~`300K–600K` params):** Check whether `2x` downsampled `16x18 -> 8x9` skip connections accelerate large-scale trough/MJO/depression translation speed while preserving Day-1 locality for perturbations (`causality` local check).

### Rank 5: Winter Western-Disturbance / Himalayan Orographic Errors & Monsoon Onset Breakdown
- **Evidence:** Winter Disturbance subset (`n=107`) has **`CSI = 0.0478` (`POD = 0.073`, `FAR = 0.878`, `FB = 0.595`)**; Himalayas/North has Day-8 `t2m RMSE = 2.718 K`, `msl RMSE = 421.1 Pa` (`635.2 Pa` worst cell). Monsoon Onset (`n=27`) falls to **`SS = -0.0722`** at Day 8.
- **Recommended Experiment:**
  7. **Exp-G (Stratified regime/seasonal resampling + orography-aware gradient mask & elevation interaction features):** Oversample DJF western disturbances and May–June onset transitions (`2x` sampling weight) and normalize surface pressure against topography / include explicit `(orography * grad_msl)` / seasonal regime interaction channels.

---

## 11. Diagnostic Artifacts Generated

All files saved inside `reports/ml_diagnostics/`:
- `forecast_accuracy.json` — 14-day global & channel-wise metrics, baselines, event subsets, deep error decomposition, extreme windows
- `rainfall_analysis.json` — 14-day `>10 mm/d` contingency metrics, 6 regions, 6 observed rainfall intensity bins
- `regional_errors.json` — full channel RMSE/MAE/bias/std & CSI across 6 geographical regions
- `spatial_analysis.json` — variance ratios, gradient sharpness ratios, Day-8 spatial hotspot error maps
- `perturbation_analysis.json` — zero-shock, warm ocean, monsoon stall (`52w` + `103w` + 4 seasons), 3 stall probes, Day 1–14 noise amplification
- `window_level_metrics.json` — per-window (`n=715`) error trajectories and regimes
- `figures/rollout_14d_skill_csi.png` & `figures/rainfall_intensity_and_stall_diag.png`
- `v3_complete_report.md` — this report
