# MonsoonVerse Validation Report — `MonsoonVerse-LocalResNet-v3`

- **Train split:** 2005-01-01..2019-12-31 (5478 days)
- **Validation split:** 2020-01-01..2021-12-31 (731 days, 52 windows, stride 14d)
- **CPU 10-step inference latency:** mean `25.98 ms`, p95 `38.54 ms`, max `42.17 ms`
- **Validity gate:** `PASS`
- **Day-4 beats persistence (mean SS > 0):** `True`

## Estimated Score Breakdown (70 model-dependent pts; Repo 15 + Brief 15 separate)
- Forecast RMSE Skill: **27.25 / 30** (mean SS = `0.1090`)
- Heavy-Rain CSI Skill (>10 mm/day): **15.00 / 15** (mean CSI skill = `0.1032`)
- Anti-Blur (Day-8 spatial variance): **10.00 / 10**
- Perturbation Causality: **12.69 / 15**
- **Estimated Model Total:** **64.94 / 70**

## Lead-Day RMSE & Skill
### DAY_1 (Mean SS vs best ref = `0.2320`, vs persist = `0.2320`, CSI = `0.5339` vs persist `0.4577` / clim `0.2737`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 0.8643 | 1.0570 | 1.7968 | +0.1824 | +0.1824 |
| tp | 4.1740 | 5.6154 | 6.0450 | +0.2567 | +0.2567 |
| u10 | 0.7895 | 1.0361 | 1.5956 | +0.2380 | +0.2380 |
| v10 | 0.7846 | 1.0448 | 1.4220 | +0.2490 | +0.2490 |
| msl | 150.9538 | 208.2414 | 292.8232 | +0.2751 | +0.2751 |
| tcwv | 2.8933 | 3.5748 | 6.4324 | +0.1906 | +0.1906 |

### DAY_4 (Mean SS vs best ref = `0.0784`, vs persist = `0.2601`, CSI = `0.3753` vs persist `0.2349` / clim `0.2865`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.6307 | 1.9693 | 1.7206 | +0.0522 | +0.1719 |
| tp | 6.1630 | 8.7719 | 6.5726 | +0.0623 | +0.2974 |
| u10 | 1.5107 | 2.0365 | 1.6679 | +0.0942 | +0.2582 |
| v10 | 1.3658 | 2.0170 | 1.4300 | +0.0449 | +0.3229 |
| msl | 257.7940 | 359.8529 | 291.1274 | +0.1145 | +0.2836 |
| tcwv | 5.6376 | 7.2917 | 6.2777 | +0.1020 | +0.2268 |

### DAY_8 (Mean SS vs best ref = `0.0166`, vs persist = `0.2339`, CSI = `0.2685` vs persist `0.2044` / clim `0.2344`)
| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |
|---|---|---|---|---|---|
| t2m | 1.8392 | 2.2318 | 1.8186 | -0.0113 | +0.1759 |
| tp | 7.0414 | 9.2926 | 7.1071 | +0.0092 | +0.2422 |
| u10 | 1.7240 | 2.2496 | 1.7521 | +0.0160 | +0.2336 |
| v10 | 1.4726 | 1.9979 | 1.4808 | +0.0055 | +0.2629 |
| msl | 300.0570 | 402.5073 | 312.3649 | +0.0394 | +0.2545 |
| tcwv | 6.4159 | 8.3807 | 6.6895 | +0.0409 | +0.2344 |

## Day-8 Spatial Variance Ratio (Target: 0.40 .. 2.50)
| Channel | Model / True Var | Persist / True Var |
|---|---|---|
| t2m | 1.007 | 1.009 |
| tp | 0.829 | 4.064 |
| u10 | 0.835 | 1.134 |
| v10 | 0.833 | 1.141 |
| msl | 0.918 | 1.082 |
| tcwv | 0.894 | 1.066 |

## Perturbation Causality
- Null-shock consistency rate: `100.00%`
- **warm_ocean**: nonzero=100%, localized=100% (mean Day-1 near frac=0.987), propagates=77%, no_teleport=100% (max far frac=0.0000), stable=100%
- **monsoon_stall**: nonzero=100%, localized=100% (mean Day-1 near frac=0.994), propagates=0%, no_teleport=100% (max far frac=0.0000), stable=100%
