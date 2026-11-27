"""Deep physical probe:
1. Where does V4's Day-8/14 t2m & tp error arise (bias vs excess anomaly var vs regions)?
2. Compare v4_baseline vs v4_unet_plus vs v4_multiscale_unet per-day shock energy & spatial map.
3. In real ERA5 (2005-2021), when we condition on msl, tcwv, t2m and u_{t-1}, what is the partial
   downstream Days 1..8 response to an isolated 1-day Arabian Sea (u10, v10) change vs full pressure-coupled change?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from ml.inference import MonsoonPredictor
from monsoon_r1 import contract as C, scoring as S
from monsoon_r1.stats import clim_for

NC_PATH = Path(r"C:\Hackathons\climate-data\india_climate_train.nc")


def main() -> None:
    arch = load_climate_archive(NC_PATH)
    tr_idx, va_idx = chronological_split_indices(arch.dates)
    clim = np.load(REPO_ROOT / "experiments/v4_baseline_backup/artifacts/climatology.npy")
    std = np.asarray(json.loads((REPO_ROOT / "experiments/v4_baseline_backup/artifacts/stats.json").read_text())["std"], dtype=np.float32)

    # Compute anomaly time series on train+val (using train-only clim)
    clim_all = np.stack([clim_for(clim, d) for d in arch.dates], axis=0)
    anom = arch.data - clim_all  # [T, 6, 32, 36]
    box_as = C.box_mask(C.BOX_ARABIAN_SEA)
    near_as = S.near_mask(C.BOX_ARABIAN_SEA)
    land = arch.static[0] >= 0.5
    wg_mask = ((C.LAT >= 8) & (C.LAT <= 20))[:, None] & ((C.LON >= 73) & (C.LON <= 78))[None, :] & land
    cmz_mask = ((C.LAT >= 18) & (C.LAT <= 26))[:, None] & ((C.LON >= 75) & (C.LON <= 86))[None, :] & land

    # 1. ERA5 partial impulse response of Arabian Sea u10, v10 in JJAS (train 2005-2019)
    tr_dates = arch.dates[tr_idx]
    tr_anom = anom[tr_idx]
    jjas_tr = np.array([i for i, d in enumerate(tr_dates[:-10]) if i >= 2 and d.month in (6, 7, 8, 9)])
    # Features at day t in BOX_ARABIAN_SEA: [1, u_t, v_t, u_{t-1}, v_{t-1}, msl_t, q_t, T_t]
    u_box = tr_anom[:, 2][:, box_as].mean(axis=1)
    v_box = tr_anom[:, 3][:, box_as].mean(axis=1)
    p_box = tr_anom[:, 4][:, box_as].mean(axis=1)
    q_box = tr_anom[:, 5][:, box_as].mean(axis=1)
    T_box = tr_anom[:, 0][:, box_as].mean(axis=1)

    X_full = np.stack([
        np.ones(len(jjas_tr)),
        u_box[jjas_tr], v_box[jjas_tr],
        u_box[jjas_tr - 1], v_box[jjas_tr - 1],
        p_box[jjas_tr], q_box[jjas_tr], T_box[jjas_tr],
    ], axis=1)
    # Typical -40% JJAS AS wind perturbation vector:
    mean_u_jjas = float(arch.data[tr_idx][jjas_tr, 2][:, box_as].mean())
    mean_v_jjas = float(arch.data[tr_idx][jjas_tr, 3][:, box_as].mean())
    du_shock = -0.4 * mean_u_jjas
    dv_shock = -0.4 * mean_v_jjas
    print(f"ERA5 JJAS mean AS wind: u={mean_u_jjas:.2f}, v={mean_v_jjas:.2f} -> -40% shock du={du_shock:.2f}, dv={dv_shock:.2f} m/s")

    # Also build X_1d_only = [1, u_t, v_t, msl_t, q_t, T_t] (not conditioning on u_{t-1}) vs X_full (conditioning on u_{t-1})
    print("\n=== ERA5 PARTIAL LINEAR RESPONSE TO -40% AS WIND (HOLDING msl_t, q_t, T_t FIXED) ===")
    for k in (1, 2, 4, 6, 8):
        # Average response in Western Ghats tp, CMZ tp, near_as u10, outside_near u10
        y_as_u = u_box[jjas_tr + k]
        y_wg_tp = tr_anom[jjas_tr + k, 1][:, wg_mask].mean(axis=1)
        y_wg_q = tr_anom[jjas_tr + k, 5][:, wg_mask].mean(axis=1)
        y_out_u = tr_anom[jjas_tr + k, 2][:, ~near_as].mean(axis=1)
        # Spatial energy of partial regression response field at day k for ALL [6, 32, 36]
        Y_map = tr_anom[jjas_tr + k].reshape(len(jjas_tr), -1)  # [N, 6*32*36]
        # Case A: isolate isolated 1-day jump (hold u_{t-1}, msl_t, q_t, T_t fixed)
        beta_full, *_ = np.linalg.lstsq(X_full, Y_map, rcond=None)
        delta_map_1d = (du_shock * beta_full[1] + dv_shock * beta_full[2]).reshape(6, 32, 36)
        e_1d = ((delta_map_1d / std[:, None, None]) ** 2).sum(axis=0)
        # Case B: persistent anomaly (perturb both u_t, v_t and u_{t-1}, v_{t-1}, still holding msl_t, q_t, T_t fixed)
        delta_map_pers = (du_shock * (beta_full[1] + beta_full[3]) + dv_shock * (beta_full[2] + beta_full[4])).reshape(6, 32, 36)
        e_pers = ((delta_map_pers / std[:, None, None]) ** 2).sum(axis=0)
        print(
            f"  Day +{k}: [1-day jump] near_e={e_1d[near_as].sum():6.2f}, out_e={e_1d[~near_as].sum():6.2f}, "
            f"WG_tp={delta_map_1d[1, wg_mask].mean():+.3f}mm, WG_q={delta_map_1d[5, wg_mask].mean():+.3f} | "
            f"[pers wind] near_e={e_pers[near_as].sum():6.2f}, out_e={e_pers[~near_as].sum():6.2f}, WG_tp={delta_map_pers[1, wg_mask].mean():+.3f}mm"
        )

    # 2. Check V4 spatial error in t2m and bias/variance decomposition on val split
    va_data, va_dates = arch.data[va_idx], arch.dates[va_idx]
    pred = MonsoonPredictor(REPO_ROOT / "experiments/v4_baseline_backup/artifacts")
    win_starts = list(range(0, len(va_dates) - C.T_IN - 14 + 1, 14))
    p14 = np.stack([
        pred.predict_rollout(va_data[s : s + 3], date_to_doy_sincos(va_dates[s + 2]).tolist(), 14, None)
        for s in win_starts
    ])
    t14 = np.stack([va_data[s + 3 : s + 3 + 14] for s in win_starts])
    cl14 = np.stack([[clim_for(clim, va_dates[s + 2] + np.timedelta64(k + 1, "D").astype("timedelta64[D]").item()) if False else clim_for(clim, va_dates[s + 2] + __import__("datetime").timedelta(days=k + 1)) for k in range(14)] for s in win_starts])

    print("\n=== V4 vs CLIM ERROR DECOMPOSITION FOR t2m & tp (52w) ===")
    him = (C.LAT >= 27.0)[:, None] & np.ones((32, 36), dtype=bool)
    ocean = arch.static[0] < 0.5
    india_land = land & (~him)
    for lead in (1, 4, 8, 10, 14):
        i = lead - 1
        pa = p14[:, i] - cl14[:, i]  # predicted anomaly
        ta = t14[:, i] - cl14[:, i]  # true anomaly
        for c, cname in [(0, "t2m"), (1, "tp"), (2, "u10"), (4, "msl"), (5, "tcwv")]:
            corr = np.corrcoef(pa[:, c].ravel(), ta[:, c].ravel())[0, 1]
            std_p = float(pa[:, c].std())
            std_t = float(ta[:, c].std())
            bias_err = float((pa[:, c] - ta[:, c]).mean())
            r_him = float(np.sqrt(((p14[:, i, c] - t14[:, i, c])[:, him] ** 2).mean()))
            r_land = float(np.sqrt(((p14[:, i, c] - t14[:, i, c])[:, india_land] ** 2).mean()))
            r_ocn = float(np.sqrt(((p14[:, i, c] - t14[:, i, c])[:, ocean] ** 2).mean()))
            # Optimal shrinkage alpha on anomaly to see if variance over-retention is hurting Days 8-14:
            denom = float((pa[:, c] ** 2).mean()) + 1e-12
            alpha_opt = float((pa[:, c] * ta[:, c]).mean()) / denom
            print(
                f"D{lead:2d} {cname:4s}: anom_corr={corr:+.3f}, alpha_opt={alpha_opt:.3f}, std_p/std_t={std_p:.2f}/{std_t:.2f} ({std_p/max(std_t,1e-6):.2f}), "
                f"bias={bias_err:+.3f} | RMSE land={r_land:.2f}, him={r_him:.2f}, ocn={r_ocn:.2f}"
            )


if __name__ == "__main__":
    main()
