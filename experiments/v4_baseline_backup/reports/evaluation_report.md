# MonsoonVerse Validation Report — `MonsoonVerse-PhysicsUNet-v4`

- **Train split:** 2005-01-01..2019-12-31 (5478 days)
- **Validation split:** 2020-01-01..2021-12-31 (731 days, 52 windows, stride 14d)
- **CPU 10-step inference latency:** mean `36.87 ms`, p95 `44.03 ms`, max `45.85 ms`
- **Validity gate:** `PASS`
- **Day-4 beats persistence (mean SS > 0):** `True`

## Estimated Score Breakdown (70 model-dependent pts; Repo 15 + Brief 15 separate)
- Forecast RMSE Skill: **29.17 / 30** (mean SS = `0.1167`)
- Heavy-Rain CSI Skill (>10 mm/day): **15.00 / 15** (mean CSI skill = `0.1221`)
- Anti-Blur (Day-8 spatial variance): **10.00 / 10**
- Perturbation Causality: **12.98 / 15**
- **Estimated Model Total:** **67.15 / 70**

## Lead-Day RMSE & Skill
### DAY_1 (Mean SS vs best ref = `0.2336`, vs persist = `0.2336`, CSI = `0.5428` vs persist `0.4577` / clim `0.2737`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 0.8933 | 1.0570 | 1.7968 | +0.1548 | +0.1548 |
| tp | 4.1498 | 5.6154 | 6.0450 | +0.2610 | +0.2610 |
| u10 | 0.8097 | 1.0361 | 1.5956 | +0.2185 | +0.2185 |
| v10 | 0.8043 | 1.0448 | 1.4220 | +0.2302 | +0.2302 |
| msl | 148.2097 | 208.2414 | 292.8232 | +0.2883 | +0.2883 |
| tcwv | 2.6849 | 3.5748 | 6.4324 | +0.2489 | +0.2489 |

### DAY_4 (Mean SS vs best ref = `0.0902`, vs persist = `0.2699`, CSI = `0.3867` vs persist `0.2349` / clim `0.2865`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.5984 | 1.9693 | 1.7206 | +0.0710 | +0.1884 |
| tp | 6.1963 | 8.7719 | 6.5726 | +0.0573 | +0.2936 |
| u10 | 1.4490 | 2.0365 | 1.6679 | +0.1312 | +0.2885 |
| v10 | 1.3504 | 2.0170 | 1.4300 | +0.0556 | +0.3305 |
| msl | 256.5739 | 359.8529 | 291.1274 | +0.1187 | +0.2870 |
| tcwv | 5.6046 | 7.2917 | 6.2777 | +0.1072 | +0.2314 |

### DAY_8 (Mean SS vs best ref = `0.0263`, vs persist = `0.2415`, CSI = `0.2871` vs persist `0.2044` / clim `0.2344`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.7745 | 2.2318 | 1.8186 | +0.0243 | +0.2049 |
| tp | 7.0938 | 9.2926 | 7.1071 | +0.0019 | +0.2366 |
| u10 | 1.6843 | 2.2496 | 1.7521 | +0.0387 | +0.2513 |
| v10 | 1.4381 | 1.9979 | 1.4808 | +0.0288 | +0.2802 |
| msl | 297.9870 | 402.5073 | 312.3649 | +0.0460 | +0.2597 |
| tcwv | 6.5686 | 8.3807 | 6.6895 | +0.0181 | +0.2162 |

## Day-8 Spatial Variance Ratio (Target: 0.40 .. 2.50)
| Channel | Model / True Var | Persist / True Var |
|---|---|---|
| t2m | 1.015 | 1.009 |
| tp | 1.037 | 4.064 |
| u10 | 0.869 | 1.134 |
| v10 | 0.875 | 1.141 |
| msl | 0.975 | 1.082 |
| tcwv | 0.913 | 1.066 |

## Perturbation Causality
- Null-shock consistency rate: `100.00%`
- **warm_ocean**: nonzero=100%, localized=100% (mean Day-1 near frac=0.983), propagates=92%, no_teleport=100% (max far frac=0.0000), stable=100%
- **monsoon_stall**: nonzero=100%, localized=100% (mean Day-1 near frac=0.985), propagates=0%, no_teleport=100% (max far frac=0.0001), stable=100%
