# MonsoonVerse Final V4 Optimization Sprint Report

**Repository:** `C:\Hackathons\devforge_hackathon`  
**Training & Evaluation Archive:** `C:\Hackathons\climate-data\india_climate_train.nc` (`6,209` days: Train `2005–2019` `5,478`d; Validation `2020–2021` `731`d, `52` stride-14 windows)  
**Baseline Immutable Backup:** `experiments/v4_baseline_backup/` (`MonsoonVerse-PhysicsUNet-v4`, SHA256 `335246960B2F87C496DF54AC1CD3B9D88AE3440CE84F1869E037F10602BF0281`)  
**V3 Backup Preserved:** `experiments/v3_baseline_backup/` (SHA256 `91820434E4A5B66FD8796A068B17E235518714871FE220AFA9296176F8598063`)  
**Machine-Readable Comparison:** [`experiments/final_optimization/comparison_summary.json`](comparison_summary.json)

---

## 1. Executive Decision

**Decision: RETAIN original `MonsoonVerse-PhysicsUNet-v4` (`artifacts/model.pt`, SHA256 `335246960B2F87C496DF54AC1CD3B9D88AE3440CE84F1869E037F10602BF0281`) as the active deployment model.**

Across `7` controlled experimental runs (`exp1`–`exp7`) targeting shock causality and long-horizon forecasting:
- Our best new candidate (`exp6_v4_s3_balanced`) reached **`67.45 / 70`** (`13w` causality) / **`67.56 / 70`** (`52w` causality) vs **`67.15 / 70`** for `V4`, lifting Forecast RMSE score from `29.17 -> 29.62 / 30`, Day 1 (`+0.2336 -> +0.2369`), Day 4 (`+0.0902 -> +0.0943`), `2021` subset RMSE score (`27.67 -> 28.30`), and odd-half RMSE score (`27.76 -> 28.15`).
- However, under the strict Acceptance Criteria (`Section 8`):
  1. Neither `exp6` (`+0.30` pts on `13w`, `+0.41` pts on `52w`) nor `exp7_swa_a50` (`+0.18` / `+0.29` pts) meets the preferred **`+0.50` point** threshold needed to justify replacing a validated model.
  2. **`exp6` and `exp7` regressed shock causality** (`Causality 13w: 12.98 -> 12.84`, losing `1` of `13` `warm_ocean` windows: `92.3% -> 84.6%`, `52w: 88.5% -> 86.5%`) and slightly trailed `V4` at **Days 8–14** (`D8 +0.0243 vs +0.0263`, `D10 +0.0110 vs +0.0131`, `D14 -0.0102 vs -0.0076`).
- All experimental checkpoints, configs, and metrics remain archived reproducibly under `experiments/final_optimization/`, while the active `artifacts/model.pt` was never overwritten.

---

## 2. Baseline Reproduction & Deep Diagnostic Audit

### 2.1 Baseline Reproduction (`exp1_v4_repro`)
Re-running `experiments/eval_suite.py` against `experiments/v4_baseline_backup/artifacts` on `C:\Hackathons\climate-data\india_climate_train.nc` matched the reported `V4` baseline to 13 decimal places (`total_70 = 67.1532305136346`):
- **Component Scores:** RMSE `29.1725 / 30` (`mean_ss = 0.11669`), Heavy-Rain CSI `15.00 / 15` (`mean_csi_skill = 0.12210`), Anti-Blur `10.00 / 10`, Causality `12.9808 / 15` (`13w` and `52w` identical).
- **Leads (`mean_ss_best`):** Day 1 `+0.2336`, Day 4 `+0.0902`, Day 8 `+0.0263` (`t2m` `+0.0243`), Day 10 `+0.0131`, Day 14 `-0.0076`.
- **Causality (`52w` / `13w`):** `warm_ocean` `88.5%` / `92.3%`, `monsoon_stall` `3.8%` / `0.0%`, `null` `100.0%`. All `52` forecasts and shocks passed physical validity (`validity_all_pass = true`).
- **4-Thread CPU Footprint (isolated subprocess):** `43.29 ms` mean `10d` latency (`51.92 ms` p95), `61.95 ms` `14d` mean, `226.0 MB` peak RSS.

### 2.2 Priority A Diagnostics: Why `monsoon_stall` Is Weak While `warm_ocean` Propagates
Diagnostic probes ([`v4_deep_diagnostics.json`](exp1_v4_repro/v4_deep_diagnostics.json), [`stall_coupling_probe.json`](exp1_v4_repro/stall_coupling_probe.json)) established four physical facts:
1. **Unperturbed Pressure/Moisture Conditioning Explains Wind-Only Stall Damping (ERA5 & V4):**
   In real JJAS ERA5 data (`2005–2021`), natural weak Arabian Sea wind days (`-4.60 m/s u10`) co-occur with `+241.9 Pa` `msl` anomaly and `-1.81 kg/m²` `tcwv` drying. Conversely, `make_shock("monsoon_stall")` weakens `u10, v10` by `-40%` on `init[-1]` ONLY while holding `msl`, `tcwv`, `t2m`, and days `t-2, t-1` unperturbed.
2. **Probing V4 Under Physical Coupling (JJAS `n=18`):**
   - `wind_only_stall`: `prop = 11.1%`, `out_e0 = 1.63 -> late = 1.97`, Western Ghats rainfall delta `-0.574 mm/d`.
   - `wind + msl (+240 Pa)`: Western Ghats drying strengthens to `-0.995 mm/d`.
   - `wind + msl (+240 Pa) + dry (-2 kg/m²)`: Western Ghats drying **more than doubles (`-1.331 mm/d`)**, yet `prop` drops (`11.1% -> 5.6%`) solely because Day-1 `out_e0` also rises (`1.63 -> 2.39`), failing the relative `late > 1.5 * out_e0` growth gate!
   - `dry_only (-2 kg/m²)`: achieves **`83.3%` propagation** even with *smaller* late energy (`0.59`) because Day-1 `out_e0` is tiny (`0.23`).
3. **1-Frame vs 3-Frame Temporal Rebound:**
   On `13` windows, perturbing ONLY `init[-1]` yields `0.0%` stall propagation (`near_e` decays `76.5 -> 49.9 -> 29.9 -> 17.0` from D1–D4), whereas applying the same `-40%` slowdown across all 3 input frames `t-2..t` jumps **`0.0% -> 30.8%` (`4/13`)**. Input Jacobian saliency confirms `V4` assigns `45.3%` (`u10`) and `46.2%` (`v10`) gradient sensitivity to `(t-2, t-1)` (`TemporalGatedFusion` `|W_proj|` gives `0.1176` mean weight to `dx1 = x_t - x_{t-1}`), pulling isolated 1-day wind drops back toward `t-1`.
4. **`warm_ocean` `6/52` Failures Are Bounded to Winter Suppression (`4/6`) & High `out_e0` Spill (`2/6`):**
   Four `warm_ocean` misses occur in `DJF` (`idx=0, 26, 29, 50`) where dry/cool winter stratification limits moist deep convection; the other two (`2020-09-25`, `2021-07-30`) actually exhibit strong outward propagation (`late_out_e = 19.4, 37.8`, `5.9%–8.1%` of peak energy) yet fail `late > 1.5 * out_e0` due to large Day-1 coarse leakage (`out_e0 = 23.5, 33.6`, `near_frac_day1 ~ 0.91`).

### 2.3 Priority B Diagnostics: Bias vs La Nina Shift & Over-Dispersion at Days 8–14
- **Zero Spurious Rollout Drift in V4:** Comparing `model_bias = pred - true` vs `clim_bias = clim - true` across all `52` windows (`2020–2021`) shows `V4`'s apparent `-43.1 Pa` (`msl`) and `-1.42 kg/m²` (`tcwv`) Day-8 bias matches `clim_bias` (`-45.2 Pa`, `-1.37 kg/m²`), leaving **near-zero rollout drift (`+2.1 Pa`, `-0.05 kg/m²` at Day 8; `-6.4 Pa`, `+0.09 kg/m²` at Day 14)**.
- **Cause of Day-10/14 Skill Decay:** By Day 14, `V4` retains positive anomaly correlation (`t2m +0.108`, `tp +0.079`, `msl +0.071`), yet optimal linear shrinkage `alpha_opt = E[pred' * true'] / E[pred'^2]` falls below `0.50` (`t2m 0.294`, `tp 0.292`, `msl 0.285`), meaning unattenuated anomaly variance past Day 8 raises RMSE slightly above climatology (notably `JJAS D14 t2m = -0.114`). Conversely, on **Day 1**, V4's `48`-channel bottleneck (`62 -> 48`) and unweighted `H=8` training left `t2m` (`+0.155`) and `u10` (`+0.218`) below `64`-channel capacity.

---

## 3. Experiments, Hypotheses & Training Configurations

Git baseline before sprint: commit `edc6aa824e7a2c9b03ba39c92ec9898e47ffc688`. All training used train split `2005–2019` (`seed=42`, `batch_size=128`, `AdamW`), zero validation leakage:

1. **`exp1_v4_repro`** (`MonsoonVerse-PhysicsUNet-v4`, `351,414` params): Exact baseline reproduction (`hidden=48, mid_dilation=2, physics_version=1, S1 10ep H=1 + S2 6ep H=8 + S3 5ep H=8 hist_shift=0.25 drift=0.22`).
2. **`exp2_phys_mfc`** (`353,574` params, `2,102s`): Tests **Priority A (A)** by upgrading [`ml/model.py`](../../ml/model.py) with `compute_physics_features_v2` (`13` strictly local `3×3` features using training mean/std `phys_offsets` for true-sign wind advection, non-negative Moisture Flux Convergence `-∇·(qV)`, anomaly vorticity, anomaly MFC `-q·(∇·V')`, and momentum advection).
3. **`exp3_mid1_regimeshift`** (`351,414` params, `2,827s`): Tests **Priority A (C)** via 1-factor ablation `mid_dilation=1` (vs `2`) in the `16×18` UNet bottleneck without `anom_decay`, testing whether narrower Day-1 spatial reach boosts shock localization while preserving forecast skill.
4. **`exp4_horizon_consistency`** (`351,414` params, `1,789s`): Tests **Priority B** by warm-starting `6` epochs from `V4` with **`H=14` (`stride=4`)**, front-loaded step weights (`front_weight=2.2, tau=4.0`), explicit `H=1` anchor (`anchor_s1_weight=0.20`), `huber_beta=0.75`, `drift=0.28`, `csi=0.08`, `temp_diff=0.06`, `hist_shift=0.15`.
5. **`exp5_wider_front_s3`** (`610,638` params, `4,333s`): Combines widened UNet (`hidden_dim=64, mid_dilation=2, physics_version=1`), longer `S2` (`7` ep), front-weighted loss (`1.6`), `anchor_s1=0.15`, `channel_weights=[1.15,1.35,1.15,1.15,1.0,1.05]`, `hist_shift=0.25`, and Markov history-lag jitter (`hist_lag_jitter=0.12` on `t-2, t-1` only) to attack both Day-1 bottleneck and single-frame wind rebound.
6. **`exp6_v4_s3_balanced`** (`351,414` params, `832s`): Tests fast (`5`-epoch `H=8`) warm-started Stage-3 refinement on `V4` (`hidden=48, mid_dil=2`) removing `hist_lag_jitter` and `H=14` dilution, using gentler `front_weight=1.35`, `anchor_s1=0.08`, `s3_drift=0.25`, `csi=0.07`, `temp_diff=0.05`, `hist_shift=0.25`, and `channel_weights=[1.15,1.35,1.10,1.10,1.0,1.05]`.
7. **`exp7_swa_a50`** (`351,414` params; sweep `a35, a50, a65, a80`): Weight-space Stochastic Weight Averaging (`0.5 * V4 + 0.5 * exp6`) along the identical fine-tuning basin, testing whether parameter interpolation preserves `V4`'s Day 8–14 and `warm_ocean` stability alongside `exp6`'s Day 1–4 gain.

---

## 4. Complete Results & Component-Level Comparison

### 4.1 Overall Score, Day-Wise Skill (`D1–D14`), CSI & Hardware Footprint

| Experiment | `Sc 13w` | `Sc 52w` | `RMSE /30` | `CSI /15` | `Blur /10` | `Caus 13w` | `Caus 52w` | `D1 SS` | `D4 SS` | `D8 SS` | `D10 SS` | `D14 SS` | `D8 CSI` | `10d ms` | `RSS MB` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`exp1_v4_repro` (`V4`)** | `67.15` | `67.15` | `29.17` | `15.00` | `10.00` | **`12.98`** | **`12.98`** | `+0.2336` | `+0.0902` | **`+0.0263`** | **`+0.0131`** | `-0.0076` | **`0.2871`** | `43.29` | `226.0` |
| `exp2_phys_mfc` | `65.45` | `65.59` | `27.76` | `15.00` | `10.00` | `12.69` | `12.84` | `+0.2291` | `+0.0830` | `+0.0210` | `+0.0049` | `-0.0142` | `0.2868` | `43.46` | `225.4` |
| `exp3_mid1_regimeshift` | `64.47` | `64.58` | `26.78` | `15.00` | `10.00` | `12.69` | `12.80` | `+0.2190` | `+0.0792` | `+0.0232` | `+0.0093` | `-0.0175` | `0.2858` | **`39.29`** | `225.6` |
| `exp4_horizon_consistency` | `67.00` | `67.08` | `29.17` | `15.00` | `10.00` | `12.84` | `12.91` | `+0.2361` | `+0.0885` | `+0.0254` | `+0.0117` | `-0.0083` | `0.2828` | `41.92` | `225.1` |
| `exp5_wider_front_s3` | `66.63` | `66.78` | `29.23` | `15.00` | `10.00` | `12.40` | `12.55` | **`+0.2438`** | `+0.0891` | `+0.0179` | `+0.0073` | **`-0.0072`** | `0.2826` | `50.24` | `226.8` |
| `exp6_v4_s3_balanced` | **`67.45`** | **`67.56`** | **`29.62`** | `15.00` | `10.00` | `12.84` | `12.94` | `+0.2369` | **`+0.0943`** | `+0.0243` | `+0.0110` | `-0.0102` | `0.2866` | `43.45` | `225.5` |
| `exp7_swa_a50` | `67.33` | `67.44` | `29.50` | `15.00` | `10.00` | `12.84` | `12.94` | `+0.2355` | `+0.0926` | `+0.0258` | `+0.0127` | `-0.0082` | `0.2870` | `40.00` | `225.7` |

*(Additional SWA sweep points: `a35 = 67.26/67.36`, `a65 = 67.39/67.50`, `a80 = 67.43/67.54`; all shared `Caus13 = 12.84`, `Caus52 = 12.94`.)*

### 4.2 Shock Response & Temporal Subset Robustness (`2020 vs 2021`, `Even vs Odd`)

| Experiment | `warm 13w` | `warm 52w` | `stall 13w` | `stall 52w` | `null` | `2020 RMSE/30` | `2021 RMSE/30` | `Even 26w` | `Odd 26w` | `Valid` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`exp1_v4_repro` (`V4`)** | **`92.3%`** | **`88.5%`** | `0.0%` | `3.8%` | `100%` | `30.00` | `27.67` | `30.00` | `27.76` | `True` |
| `exp2_phys_mfc` | `69.2%` | `80.8%` | **`7.7%`** | `3.8%` | `100%` | `28.45` | `26.94` | `28.57` | `26.70` | `True` |
| `exp3_mid1_regimeshift` | `76.9%` | `80.8%` | `0.0%` | `1.9%` | `100%` | `27.87` | `25.50` | `27.31` | `25.98` | `True` |
| `exp4_horizon_consistency` | `84.6%` | `86.5%` | `0.0%` | `1.9%` | `100%` | `30.00` | `27.95` | `30.00` | `27.80` | `True` |
| `exp5_wider_front_s3` | `53.8%` | `63.5%` | **`7.7%`** | **`5.8%`** | `100%` | `29.69` | **`28.61`** | `30.00` | `27.16` | `True` |
| `exp6_v4_s3_balanced` | `84.6%` | `86.5%` | `0.0%` | `3.8%` | `100%` | `30.00` | `28.30` | `30.00` | **`28.15`** | `True` |
| `exp7_swa_a50` | `84.6%` | `86.5%` | `0.0%` | `3.8%` | `100%` | `30.00` | `28.08` | `30.00` | `28.08` | `True` |

---

## 5. Scientific Findings, Ablations & Limitations

1. **Ablation of Physics v2 (`exp2` vs `exp1`):** Adding mean-velocity/humidity offsets and moisture flux convergence (`compute_physics_features_v2`) specifically improved column moisture **`tcwv` skill at Days 4 (`+0.118 vs +0.107`), 8 (`+0.023 vs +0.018`), 10 (`+0.012 vs +0.006`), and 14 (`+0.009 vs +0.004`)**, plus lifted `stall13` (`0% -> 7.7%`). However, large background moisture-convergence magnitudes saturated inside `tanh` and compressing `67` channels into `hidden_dim=48` hurt `t2m`, `msl`, and `warm_ocean` (`92.3% -> 69.2%`).
2. **Ablation of Coarse Scale Dilation (`exp3` vs `exp1`):** Shrinking `mid_dilation=2 -> 1` in the `16×18` UNet degraded forecast RMSE across all horizons (`29.17 -> 26.78`) and lowered `warm_ocean` (`92.3% -> 76.9%`), confirming that `mid_dilation=2` on the `16×18` coarse grid is genuinely required to resolve synoptic/Rossby propagation across `32° × 36°`.
3. **Capacity vs Localization Trade-off (`exp5` vs `exp1`):** Widening to `hidden_dim=64` with front-weighted loss + `hist_lag_jitter` delivered the best **Day 1 (`+0.2438`)**, **Day 14 (`-0.0072`)**, `2021` RMSE (`28.61`), and `stall52` (`5.8%`), yet Day-1 coarse spillover (`near_frac_day1 = 0.965` vs `0.983`) and input jitter smoothing lowered `warm_ocean` `13w` to `53.8%`.
4. **Long-Horizon & Balanced Refinement (`exp4`, `exp6`, `exp7`):** Front-weighted loss cleanly boosted Day 1–4 RMSE (`exp6` reached `29.62/30` and improved `D8/D10/D14 t2m`), yet every tested variant flipped `1` additional `warm_ocean` window (`13w: 12/13 -> 11/13`) and gave slightly lower Day 8–14 mean skill than `V4`.
5. **Generalization Limitations:** Evaluation covers `2020–2021` (`2` La Nina years) without claiming unseen `2023–2024` performance (`2023–2024` data not present locally). Standalone `monsoon_stall` lacks coupled pressure/moisture perturbations required by ERA5 dynamics.

---

## 6. Post-Audit & Verification Status (Retained `V4`)

All verification checks ran against the retained `V4` checkpoint and updated backwards-compatible inference/model code (`physics_version=1` default for `V4`):
- **Checkpoints Preserved:** `artifacts/model.pt` SHA256 == `experiments/v4_baseline_backup/artifacts/model.pt` SHA256 == `335246960B2F87C496DF54AC1CD3B9D88AE3440CE84F1869E037F10602BF0281`.
- **Unit, Regression, Seasonal & API Tests:** `MONSOONVERSE_DATASET_PATH="C:\Hackathons\climate-data\india_climate_train.nc" pytest -v tests/ml/` -> **`28 passed, 0 skipped, 0 failed` (`6.24s`)**.
- **Official Static Repo Scan:** `monsoon_r1.repo_scan.scan(".")` -> **`14.0 / 15.0`** (`anti_cheat_points: 8.0`, `code_health_points: 6.0`, **`flags: []`**).
- **Official FastAPI Schema Validator (`serve.py --port 8000`):** `python -m monsoon_r1.schema_validator http://localhost:8000` -> **`health: OK`, `6/6` `/simulate` checks (`JSON lists` & `base64` x `no perturbation`, `warm_ocean`, `zeros`) `OK` (`2.07–2.11s`), `RESULT: all checks passed`**.
