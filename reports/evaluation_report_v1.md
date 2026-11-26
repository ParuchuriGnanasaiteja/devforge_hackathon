# MonsoonVerse Validation Report — `MonsoonVerse-LocalResNet-v1`

- **Train split:** 2005-01-01..2019-12-31 (5478 days)
- **Validation split:** 2020-01-01..2021-12-31 (731 days, 52 windows, stride 14d)
- **CPU 10-step inference latency:** mean `22.11 ms`, p95 `29.18 ms`, max `44.12 ms`
- **Validity gate:** `PASS`
- **Day-4 beats persistence (mean SS > 0):** `True`

## Estimated Score Breakdown (70 model-dependent pts; Repo 15 + Brief 15 separate)
- Forecast RMSE Skill: **24.56 / 30** (mean SS = `0.0982`)
- Heavy-Rain CSI Skill (>10 mm/day): **2.72 / 15** (mean CSI skill = `0.0181`)
- Anti-Blur (Day-8 spatial variance): **10.00 / 10**
- Perturbation Causality: **12.98 / 15**
- **Estimated Model Total:** **50.26 / 70**

## Lead-Day RMSE & Skill
### DAY_1 (Mean SS vs best ref = `0.2174`, vs persist = `0.2174`, CSI = `0.5104` vs persist `0.4577` / clim `0.2737`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 0.8816 | 1.0570 | 1.7968 | +0.1660 | +0.1660 |
| tp | 4.2354 | 5.6154 | 6.0450 | +0.2458 | +0.2458 |
| u10 | 0.8375 | 1.0361 | 1.5956 | +0.1916 | +0.1916 |
| v10 | 0.8211 | 1.0448 | 1.4220 | +0.2141 | +0.2141 |
| msl | 153.9705 | 208.2414 | 292.8232 | +0.2606 | +0.2606 |
| tcwv | 2.7666 | 3.5748 | 6.4324 | +0.2261 | +0.2261 |

### DAY_4 (Mean SS vs best ref = `0.0682`, vs persist = `0.2521`, CSI = `0.2978` vs persist `0.2349` / clim `0.2865`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.6547 | 1.9693 | 1.7206 | +0.0383 | +0.1597 |
| tp | 6.2696 | 8.7719 | 6.5726 | +0.0461 | +0.2853 |
| u10 | 1.5268 | 2.0365 | 1.6679 | +0.0846 | +0.2503 |
| v10 | 1.3781 | 2.0170 | 1.4300 | +0.0363 | +0.3168 |
| msl | 262.1890 | 359.8529 | 291.1274 | +0.0994 | +0.2714 |
| tcwv | 5.6205 | 7.2917 | 6.2777 | +0.1047 | +0.2292 |

### DAY_8 (Mean SS vs best ref = `0.0091`, vs persist = `0.2280`, CSI = `0.1896` vs persist `0.2044` / clim `0.2344`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.8596 | 2.2318 | 1.8186 | -0.0226 | +0.1668 |
| tp | 7.1190 | 9.2926 | 7.1071 | -0.0017 | +0.2339 |
| u10 | 1.7257 | 2.2496 | 1.7521 | +0.0151 | +0.2329 |
| v10 | 1.4721 | 1.9979 | 1.4808 | +0.0058 | +0.2632 |
| msl | 301.3044 | 402.5073 | 312.3649 | +0.0354 | +0.2514 |
| tcwv | 6.5378 | 8.3807 | 6.6895 | +0.0227 | +0.2199 |

## Day-8 Spatial Variance Ratio (Target: 0.40 .. 2.50)
| Channel | Model / True Var | Persist / True Var |
|---|---|---|
| t2m | 1.025 | 1.009 |
| tp | 0.404 | 4.064 |
| u10 | 0.759 | 1.134 |
| v10 | 0.737 | 1.141 |
| msl | 0.901 | 1.082 |
| tcwv | 0.888 | 1.066 |

## Perturbation Causality
- Null-shock consistency rate: `100.00%`
- **warm_ocean**: nonzero=100%, localized=100% (mean Day-1 near frac=0.993), propagates=92%, no_teleport=100% (max far frac=0.0000), stable=100%
- **monsoon_stall**: nonzero=100%, localized=100% (mean Day-1 near frac=0.998), propagates=0%, no_teleport=100% (max far frac=0.0000), stable=100%
