# MonsoonVerse Validation Report — `MonsoonVerse-LocalResNet-v2`

- **Train split:** 2005-01-01..2019-12-31 (5478 days)
- **Validation split:** 2020-01-01..2021-12-31 (731 days, 52 windows, stride 14d)
- **CPU 10-step inference latency:** mean `30.15 ms`, p95 `40.65 ms`, max `61.34 ms`
- **Validity gate:** `PASS`
- **Day-4 beats persistence (mean SS > 0):** `True`

## Estimated Score Breakdown (70 model-dependent pts; Repo 15 + Brief 15 separate)
- Forecast RMSE Skill: **22.16 / 30** (mean SS = `0.0887`)
- Heavy-Rain CSI Skill (>10 mm/day): **14.99 / 15** (mean CSI skill = `0.0999`)
- Anti-Blur (Day-8 spatial variance): **10.00 / 10**
- Perturbation Causality: **12.98 / 15**
- **Estimated Model Total:** **60.14 / 70**

## Lead-Day RMSE & Skill
### DAY_1 (Mean SS vs best ref = `0.2115`, vs persist = `0.2115`, CSI = `0.5275` vs persist `0.4577` / clim `0.2737`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 0.8944 | 1.0570 | 1.7968 | +0.1539 | +0.1539 |
| tp | 4.2348 | 5.6154 | 6.0450 | +0.2459 | +0.2459 |
| u10 | 0.8419 | 1.0361 | 1.5956 | +0.1874 | +0.1874 |
| v10 | 0.8325 | 1.0448 | 1.4220 | +0.2032 | +0.2032 |
| msl | 153.3789 | 208.2414 | 292.8232 | +0.2635 | +0.2635 |
| tcwv | 2.8054 | 3.5748 | 6.4324 | +0.2152 | +0.2152 |

### DAY_4 (Mean SS vs best ref = `0.0592`, vs persist = `0.2447`, CSI = `0.3737` vs persist `0.2349` / clim `0.2865`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.6902 | 1.9693 | 1.7206 | +0.0177 | +0.1417 |
| tp | 6.1698 | 8.7719 | 6.5726 | +0.0613 | +0.2966 |
| u10 | 1.5398 | 2.0365 | 1.6679 | +0.0768 | +0.2439 |
| v10 | 1.4168 | 2.0170 | 1.4300 | +0.0092 | +0.2976 |
| msl | 262.0663 | 359.8529 | 291.1274 | +0.0998 | +0.2717 |
| tcwv | 5.7112 | 7.2917 | 6.2777 | +0.0902 | +0.2168 |

### DAY_8 (Mean SS vs best ref = `-0.0047`, vs persist = `0.2173`, CSI = `0.2718` vs persist `0.2044` / clim `0.2344`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.8828 | 2.2318 | 1.8186 | -0.0353 | +0.1564 |
| tp | 7.1986 | 9.2926 | 7.1071 | -0.0129 | +0.2253 |
| u10 | 1.7485 | 2.2496 | 1.7521 | +0.0021 | +0.2228 |
| v10 | 1.5130 | 1.9979 | 1.4808 | -0.0218 | +0.2427 |
| msl | 302.3047 | 402.5073 | 312.3649 | +0.0322 | +0.2489 |
| tcwv | 6.6386 | 8.3807 | 6.6895 | +0.0076 | +0.2079 |

## Day-8 Spatial Variance Ratio (Target: 0.40 .. 2.50)
| Channel | Model / True Var | Persist / True Var |
|---|---|---|
| t2m | 1.013 | 1.009 |
| tp | 1.229 | 4.064 |
| u10 | 0.940 | 1.134 |
| v10 | 0.914 | 1.141 |
| msl | 1.059 | 1.082 |
| tcwv | 0.948 | 1.066 |

## Perturbation Causality
- Null-shock consistency rate: `100.00%`
- **warm_ocean**: nonzero=100%, localized=100% (mean Day-1 near frac=0.987), propagates=92%, no_teleport=100% (max far frac=0.0000), stable=100%
- **monsoon_stall**: nonzero=100%, localized=100% (mean Day-1 near frac=0.997), propagates=0%, no_teleport=100% (max far frac=0.0000), stable=100%
