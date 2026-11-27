# MonsoonVerse — AI-Powered India Climate Digital Twin

MonsoonVerse is a scientific climate digital twin for the India region (`6.5°N–37.5°N`, `65.5°E–100.5°E`, `32 × 36` `1° × 1°` grid). It pairs an offline CPU PyTorch forecasting model (**`MonsoonVerse-PhysicsUNet-v4`**) served via FastAPI (`serve.py`) with an interactive **React + Vite + Tailwind CSS + React-Leaflet** geospatial climate command centre (`frontend/`).

> **Scientific Simulation Notice:** MonsoonVerse is a research and simulation tool trained on historical climate archive data (`2005–2019`). It is not a live operational weather service, and reported metrics below represent historical offline validation results on held-out `2020–2021` windows rather than official competition scores.

---

## Architecture & Active Model (`MonsoonVerse-PhysicsUNet-v4`)

- **Model:** `MonsoonVerse-PhysicsUNet-v4` (`physics_net` with 4-harmonic Fourier seasonal anomaly decomposition, `TemporalGatedFusion`, local `3×3` atmospheric advection/divergence/vorticity features, and a 2-level `32×36 <-> 16×18` local U-Net backbone; `351,414` parameters)
- **Bundled Artifacts (`artifacts/`):**
  - `artifacts/model.pt` (`1,666,009` bytes, SHA256 `335246960B2F87C496DF54AC1CD3B9D88AE3440CE84F1869E037F10602BF0281`)
  - `artifacts/norm_stats.json` (train-only `2005–2019` normalization statistics)
  - `artifacts/static_fields.npz` (`[2, 32, 36]` `land_sea_mask` and `orography_m`)
  - `artifacts/stats.json`, `artifacts/climatology.npy`, `artifacts/model_metadata.json`
- **API Contract:** See [`ML_INTERFACE.md`](ML_INTERFACE.md) for `POST /health`, `POST /simulate`, `(3, 6, 32, 36)` channel ordering (`t2m`, `tp`, `u10`, `v10`, `msl`, `tcwv`), physical units, and perturbation schemas.

### Reported Offline Validation Summary (`2020–2021`, 52 Windows)
- **Validation Score:** `67.15 / 70` (RMSE `29.17 / 30`, Heavy-Rain CSI `15 / 15`, Anti-Blur `10 / 10`, Causality `12.98 / 15`)
- **Lead-Day Mean Skill vs Best Reference (`SS_best`):** Day 1 `+0.2336`, Day 4 `+0.0902`, Day 8 `+0.0263`, Day 10 `+0.0131`, Day 14 `-0.0076`
- **CPU Benchmark (4 threads):** `43.29 ms` mean `10`-day rollout latency (`51.92 ms` p95), `226.0 MB` peak RSS
- Full sprint records: [`experiments/final_optimization/FINAL_OPTIMIZATION_REPORT.md`](experiments/final_optimization/FINAL_OPTIMIZATION_REPORT.md)

---

## Geospatial Frontend Features (`frontend/`)

- **Offline Interactive India Map (`React-Leaflet` + Custom Canvas Layer):** Displays locally bundled India & 36 state/UT boundaries (`vardhan-maps`, MIT / OSM ODbL 1.0) and surrounding Natural Earth regional landmasses (`world-atlas`, ISC) with zero external map tile or weather API calls.
- **Exact `32 × 36` Model Grid Overlay:** Renders every `1° × 1°` cell at its exact Mercator bounds (`6.5°N–37.5°N`, `65.5°E–100.5°E`), distinguishing India territory cells from ocean/surrounding basin cells without inventing city- or district-level values.
- **6 Climate Layers:**
  - **Temperature (`t2m`):** Displayed in Celsius (`K - 273.15`) with cool-to-warm thermal palette.
  - **Total Precipitation (`tp`):** Daily precipitation in `mm/day`.
  - **Zonal Wind (`u10`):** Eastward 10m wind component (`m/s`) with diverging scale and directional arrows.
  - **Meridional Wind (`v10`):** Northward 10m wind component (`m/s`) with diverging scale and directional arrows.
  - **Atmospheric Pressure (`msl`):** Mean sea-level pressure converted to `hPa` (`Pa / 100`, with raw `Pa` reference) and marching-squares isobar contours.
  - **Water Vapour (`tcwv`):** Total column precipitable water (`kg/m²`).
- **Observed vs Forecast Separation:** Inspect the latest observed input state (`init_states[-1]`, `Obs T-0`) separately from forecast steps (`Day 1 = rollout[0]` ... `Day 14 = rollout[13]`).
- **Synchronized 3-Map Scenario Lab:** Compares Prime (Baseline) vs Multiverse (`Warm Bay of Bengal`, `Arabian Sea Monsoon Stall`, `Zero Shock`) vs Spatial Difference (`Multiverse − Prime`) with synchronized zoom, pan, forecast day, and climate layer.

---

## Quick Start & Demonstration Workflow

### 1. Start the FastAPI Backend (`http://localhost:8000`)
Install Python dependencies (`requirements-ml.txt`) and launch `serve.py` (or `uvicorn serve:app`, with CORS enabled for local Vite/preview origins including `localhost:5173` and `localhost:5174`):
```bash
pip install -r requirements-ml.txt
python serve.py --port 8000
```
On Windows with the project virtualenv:
```powershell
C:\Hackathons\devforge-venv\Scripts\python.exe serve.py --port 8000
# or via uvicorn directly:
C:\Hackathons\devforge-venv\Scripts\python.exe -m uvicorn serve:app --host 127.0.0.1 --port 8000
```

### 2. Start the React Frontend (`http://127.0.0.1:5173`)
Configure the optional backend URL via `frontend/.env` (see `frontend/.env.example`, defaults to `http://localhost:8000`):
```bash
cd frontend
# Optional: set VITE_API_BASE_URL=http://localhost:8000
npm install
npm run dev
```
For production build/preview:
```bash
cd frontend
npm run build
npm run preview
```

### 3. Running ML, Server & Frontend Tests
```bash
pytest -v tests/ml/
cd frontend && npm test
```
*(Set `MONSOONVERSE_DATASET_PATH` to run optional dataset-dependent seasonal/extreme window validation checks.)*

### 4. Demo Walkthrough in the UI
1. **Overview:** View the interactive India map, verify `/health` connectivity, launch an authentic held-out ERA5 validation sample (or upload custom JSON in Forecast Studio), inspect `Obs (T-0)` separately from `Day 1–14` forecast days, and examine Rainfall Threshold Indicators and D1–D14 Temperature, Rainfall, and Wind trend charts.
2. **Forecast Explorer:** Inspect full-screen maps across all 6 climate layers (`t2m`, `tp`, `u10`, `v10`, `msl`, `tcwv`), scrub Forecast Days 1–14 (plus `Obs T-0`), hover cells for exact coordinates/values/wind direction, and click any cell to inspect all 6 backend channels and its multi-day rollout trajectory.
3. **Forecast Studio:** Upload and validate `(3, 6, 32, 36)` physical JSON inputs, select `1–14` steps, and execute `/simulate`.
4. **Scenario Lab & Comparison Maps:** Run **Warm Bay of Bengal**, **Arabian Sea Monsoon Stall**, or **No Shock**, then compare Prime vs Multiverse vs `Multiverse − Prime` difference maps with synchronized zoom and pan.
5. **Scientific Validation & About:** Review `PhysicsUNet-v4` architecture, offline validation benchmarks, and data/map attributions (`ERA5 / WeatherBench 2 CC BY 4.0`, `© OpenStreetMap contributors ODbL 1.0`, `Natural Earth`).
