"""Deep V4 baseline diagnostic script: drift/bias, ERA5 physical wind-stall analogues,
warm_ocean failures, monsoon_stall channel/spatial propagation, and input sensitivity.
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
from evaluation.baselines import build_train_climatology, climatology_rollout, persistence_rollout
from ml.inference import MonsoonPredictor
from monsoon_r1 import contract as C, scoring as S

NC_PATH = Path(r"C:\Hackathons\climate-data\india_climate_train.nc")
V4_DIR = REPO_ROOT / "experiments/v4_baseline_backup/artifacts"
OUT_PATH = REPO_ROOT / "experiments/final_optimization/exp1_v4_repro/v4_deep_diagnostics.json"


def run_diagnostics() -> dict:
    torch.set_num_threads(4)
    pred = MonsoonPredictor(V4_DIR)
    archive = load_climate_archive(NC_PATH)
    tr_idx, va_idx = chronological_split_indices(archive.dates)
    tr_data, tr_dates_int = archive.data[tr_idx], archive.dates_int[tr_idx]
    va_data, va_dates = archive.data[va_idx], archive.dates[va_idx]
    clim = np.load(V4_DIR / "climatology.npy")
    std = np.asarray(json.loads((V4_DIR / "stats.json").read_text())["std"], dtype=np.float32)

    stride = 14
    max_start_14 = len(va_dates) - C.T_IN - 14
    win_starts = list(range(0, max_start_14 + 1, stride))

    # 1. Per-day (1..14) skill, RMSE, bias of model vs clim_bias (to separate dataset shift vs rollout drift)
    p14, t14, pe14, cl14 = [], [], [], []
    w_meta = []
    for s in win_starts:
        init = va_data[s : s + C.T_IN]
        last_d = va_dates[s + C.T_IN - 1]
        doy = date_to_doy_sincos(last_d).tolist()
        p14.append(pred.predict_rollout(init, doy, 14, None))
        t14.append(va_data[s + C.T_IN : s + C.T_IN + 14])
        pe14.append(persistence_rollout(init, 14))
        cl14.append(climatology_rollout(clim, last_d, 14))
        w_meta.append({"s": s, "date": str(last_d), "month": int(last_d.month)})

    p14 = np.stack(p14)
    t14 = np.stack(t14)
    pe14 = np.stack(pe14)
    cl14 = np.stack(cl14)

    daily_trajectory = {}
    for d in range(1, 15):
        i = d - 1
        sk = S.skill_vs_best_ref(p14[:, i], t14[:, i], pe14[:, i], cl14[:, i])
        vr = np.nanmean([S.variance_ratio(p14[w, i], t14[w, i]) for w in range(len(win_starts))], axis=0)
        m_bias = (p14[:, i] - t14[:, i]).mean(axis=(0, 2, 3))
        c_bias = (cl14[:, i] - t14[:, i]).mean(axis=(0, 2, 3))
        csi_m = S.csi(p14[:, i, 1], t14[:, i, 1])
        csi_p = S.csi(pe14[:, i, 1], t14[:, i, 1])
        csi_c = S.csi(cl14[:, i, 1], t14[:, i, 1])
        daily_trajectory[f"day_{d}"] = {
            "mean_ss_best": float(np.mean(sk["ss"])),
            "mean_ss_persist": float(np.mean(sk["ss_persist"])),
            "mean_ss_clim": float(np.mean(sk["ss_clim"])),
            "ss_best_per_ch": [float(v) for v in sk["ss"]],
            "rmse_per_ch": [float(v) for v in sk["rmse"]],
            "model_bias": [float(v) for v in m_bias],
            "clim_bias": [float(v) for v in c_bias],
            "excess_model_drift": [float(v) for v in (m_bias - c_bias)],
            "var_ratio": [float(v) for v in vr],
            "csi": float(csi_m),
            "csi_skill": float(S.csi_skill(csi_m, csi_p, csi_c)),
        }

    # Seasonal breakdown of Day-8 & Day-14 skill and worst windows
    seasons = {
        "DJF": [12, 1, 2],
        "MAM": [3, 4, 5],
        "JJAS": [6, 7, 8, 9],
        "ON": [10, 11],
    }
    seasonal_perf = {}
    for sname, months in seasons.items():
        idx = [k for k, m in enumerate(w_meta) if m["month"] in months]
        d4 = S.skill_vs_best_ref(p14[idx, 3], t14[idx, 3], pe14[idx, 3], cl14[idx, 3])
        d8 = S.skill_vs_best_ref(p14[idx, 7], t14[idx, 7], pe14[idx, 7], cl14[idx, 7])
        d14 = S.skill_vs_best_ref(p14[idx, 13], t14[idx, 13], pe14[idx, 13], cl14[idx, 13])
        seasonal_perf[sname] = {
            "n": len(idx),
            "d4_ss_best": float(np.mean(d4["ss"])),
            "d8_ss_best": float(np.mean(d8["ss"])),
            "d14_ss_best": float(np.mean(d14["ss"])),
            "d8_ch_ss": [float(v) for v in d8["ss"]],
            "d14_ch_ss": [float(v) for v in d14["ss"]],
        }

    # 2. Detailed Shock Diagnostics across all 52 windows (Days 1..10)
    near_bob = S.near_mask(C.BOX_BAY_OF_BENGAL)
    near_as = S.near_mask(C.BOX_ARABIAN_SEA)
    box_bob = C.box_mask(C.BOX_BAY_OF_BENGAL)
    box_as = C.box_mask(C.BOX_ARABIAN_SEA)

    warm_diag = []
    stall_diag = []
    stall_day_profiles = []
    warm_day_profiles = []
    stall_tp_signed_change = []
    warm_tp_signed_change = []

    for wi, s in enumerate(win_starts):
        init = va_data[s : s + C.T_IN]
        last_d = va_dates[s + C.T_IN - 1]
        doy = date_to_doy_sincos(last_d).tolist()
        base = p14[wi, :10]

        pw = S.make_shock("warm_ocean", init[-1], std)
        ow = pred.predict_rollout(init, doy, 10, pw)
        cw = S.causality_checks(base, ow, C.BOX_BAY_OF_BENGAL, std)
        dw = ow - base
        ew = S._energy(dw, std)
        out_ew = np.array([ew[k][~near_bob].sum() for k in range(10)])
        near_ew = np.array([ew[k][near_bob].sum() for k in range(10)])
        late_w = float(out_ew[3:8].mean())
        peak_w = float(max(ew.sum(axis=(1, 2)).max(), 1e-12))
        warm_day_profiles.append({
            "near_e": near_ew.tolist(),
            "out_e": out_ew.tolist(),
            "ch_total_d1": [float(((dw[0, c] / std[c]) ** 2).sum()) for c in range(6)],
            "ch_total_d8": [float(((dw[7, c] / std[c]) ** 2).sum()) for c in range(6)],
            "ch_out_d8": [float(((dw[7, c][~near_bob] / std[c]) ** 2).sum()) for c in range(6)],
        })
        warm_tp_signed_change.append([
            float(dw[k, 1][near_bob].mean()) for k in range(10)
        ])
        warm_diag.append({
            "idx": wi,
            "is_13w": wi % 4 == 0,
            "date": str(last_d),
            "month": int(last_d.month),
            **cw,
            "out_e0": float(out_ew[0]),
            "late_out_e": late_w,
            "peak_e": peak_w,
            "ratio_late_e0": float(late_w / max(out_ew[0], 1e-12)),
            "ratio_late_peak": float(late_w / peak_w),
        })

        ps = S.make_shock("monsoon_stall", init[-1], std)
        os_ = pred.predict_rollout(init, doy, 10, ps)
        cs = S.causality_checks(base, os_, C.BOX_ARABIAN_SEA, std)
        ds_ = os_ - base
        es = S._energy(ds_, std)
        out_es = np.array([es[k][~near_as].sum() for k in range(10)])
        near_es = np.array([es[k][near_as].sum() for k in range(10)])
        late_s = float(out_es[3:8].mean())
        peak_s = float(max(es.sum(axis=(1, 2)).max(), 1e-12))
        in_es = float(((ps / std[:, None, None]) ** 2).sum())
        stall_day_profiles.append({
            "in_e": in_es,
            "near_e": near_es.tolist(),
            "out_e": out_es.tolist(),
            "ch_total_d1": [float(((ds_[0, c] / std[c]) ** 2).sum()) for c in range(6)],
            "ch_total_d4": [float(((ds_[3, c] / std[c]) ** 2).sum()) for c in range(6)],
            "ch_total_d8": [float(((ds_[7, c] / std[c]) ** 2).sum()) for c in range(6)],
            "ch_out_d8": [float(((ds_[7, c][~near_as] / std[c]) ** 2).sum()) for c in range(6)],
        })
        # Track downstream tp / tcwv change over Western Ghats / Core India & outside near_as
        land = pred.static_t[0, 0].numpy() >= 0.5
        stall_tp_signed_change.append([
            float(ds_[k, 1][land & (~near_as)].mean()) for k in range(10)
        ])
        stall_diag.append({
            "idx": wi,
            "is_13w": wi % 4 == 0,
            "date": str(last_d),
            "month": int(last_d.month),
            **cs,
            "in_e": in_es,
            "out_e0": float(out_es[0]),
            "late_out_e": late_s,
            "peak_e": peak_s,
            "ratio_late_e0": float(late_s / max(out_es[0], 1e-12)),
            "ratio_late_peak": float(late_s / peak_s),
        })

    # 3. Real ERA5 Data Physical Probe: what happens after natural wind anomalies in BOX_ARABIAN_SEA?
    # Compute daily anomaly vs Fourier/smoothed climatology on ALL 2005-2021 data
    clim_full = clim  # train-only climatology [366, 6, 32, 36]
    from monsoon_r1.stats import clim_for
    clim_series = np.stack([clim_for(clim_full, d) for d in archive.dates], axis=0)
    anom = archive.data - clim_series  # [T, 6, 32, 36]
    wind_spd = np.sqrt(archive.data[:, 2] ** 2 + archive.data[:, 3] ** 2)
    as_u_anom = anom[:, 2][:, box_as].mean(axis=-1)
    as_v_anom = anom[:, 3][:, box_as].mean(axis=-1)
    as_q_anom = anom[:, 5][:, box_as].mean(axis=-1)
    as_p_anom = anom[:, 4][:, box_as].mean(axis=-1)
    months_all = np.array([d.month for d in archive.dates])

    # JJAS weak wind days (lowest 15% of zonal wind anomaly u10 in JJAS) vs strong wind days (highest 15%)
    jjas_idx = np.where((months_all >= 6) & (months_all <= 9))[0]
    jjas_idx = jjas_idx[jjas_idx < len(archive.dates) - 10]
    u_jjas = as_u_anom[jjas_idx]
    weak_idx = jjas_idx[u_jjas <= np.percentile(u_jjas, 15)]
    strong_idx = jjas_idx[u_jjas >= np.percentile(u_jjas, 85)]

    land_mask = archive.static[0] >= 0.5
    era5_jjas_contrast = {}
    for k in (0, 1, 2, 4, 6, 8):
        dw_u = (anom[weak_idx + k, 2][:, box_as].mean(axis=-1).mean() - anom[strong_idx + k, 2][:, box_as].mean(axis=-1).mean())
        dw_q_in = (anom[weak_idx + k, 5][:, box_as].mean(axis=-1).mean() - anom[strong_idx + k, 5][:, box_as].mean(axis=-1).mean())
        dw_p_in = (anom[weak_idx + k, 4][:, box_as].mean(axis=-1).mean() - anom[strong_idx + k, 4][:, box_as].mean(axis=-1).mean())
        dw_tp_land = (anom[weak_idx + k, 1][:, land_mask].mean(axis=-1).mean() - anom[strong_idx + k, 1][:, land_mask].mean(axis=-1).mean())
        dw_u_out = (anom[weak_idx + k, 2][:, ~near_as].mean(axis=-1).mean() - anom[strong_idx + k, 2][:, ~near_as].mean(axis=-1).mean())
        era5_jjas_contrast[f"lag_{k}"] = {
            "box_u10_diff": float(dw_u),
            "box_tcwv_diff": float(dw_q_in),
            "box_msl_diff_Pa": float(dw_p_in),
            "outside_u10_diff": float(dw_u_out),
            "india_land_tp_diff_mm": float(dw_tp_land),
        }

    # 4. Probe 1-frame vs 3-frame stall shock & gradient Jacobian across init[-3:]
    sub_idx = list(range(0, len(win_starts), 4))  # 13w
    stall_1f_out, stall_3f_out = [], []
    stall_3f_props = []
    for wi in sub_idx:
        s = win_starts[wi]
        init = va_data[s : s + C.T_IN]
        last_d = va_dates[s + C.T_IN - 1]
        doy = date_to_doy_sincos(last_d).tolist()
        base = p14[wi, :10]
        ps = S.make_shock("monsoon_stall", init[-1], std)
        init3 = init.copy()
        for t in range(3):
            init3[t] = init3[t] + S.make_shock("monsoon_stall", init[t], std)
        o3 = pred.predict_rollout(init3, doy, 10, None)
        c3 = S.causality_checks(base, o3, C.BOX_ARABIAN_SEA, std)
        stall_3f_props.append(c3["propagates"])

    warm_fails = [w for w in warm_diag if not w["propagates"]]
    stall_passes = [w for w in stall_diag if w["propagates"]]

    summary = {
        "daily_trajectory_52w": daily_trajectory,
        "seasonal_perf_52w": seasonal_perf,
        "warm_ocean_summary": {
            "n": len(warm_diag),
            "fails": warm_fails,
            "mean_near_e_by_day": np.mean([x["near_e"] for x in warm_day_profiles], axis=0).tolist(),
            "mean_out_e_by_day": np.mean([x["out_e"] for x in warm_day_profiles], axis=0).tolist(),
            "mean_ch_total_d1": np.mean([x["ch_total_d1"] for x in warm_day_profiles], axis=0).tolist(),
            "mean_ch_total_d8": np.mean([x["ch_total_d8"] for x in warm_day_profiles], axis=0).tolist(),
            "mean_ch_out_d8": np.mean([x["ch_out_d8"] for x in warm_day_profiles], axis=0).tolist(),
        },
        "monsoon_stall_summary": {
            "n": len(stall_diag),
            "passes": stall_passes,
            "cond1_count": sum(w["late_out_e"] > 1.5 * w["out_e0"] + 1e-12 for w in stall_diag),
            "cond2_count": sum(w["late_out_e"] > 0.02 * w["peak_e"] for w in stall_diag),
            "median_ratio_late_peak": float(np.median([w["ratio_late_peak"] for w in stall_diag])),
            "mean_in_e": float(np.mean([x["in_e"] for x in stall_day_profiles])),
            "mean_near_e_by_day": np.mean([x["near_e"] for x in stall_day_profiles], axis=0).tolist(),
            "mean_out_e_by_day": np.mean([x["out_e"] for x in stall_day_profiles], axis=0).tolist(),
            "mean_ch_total_d1": np.mean([x["ch_total_d1"] for x in stall_day_profiles], axis=0).tolist(),
            "mean_ch_total_d4": np.mean([x["ch_total_d4"] for x in stall_day_profiles], axis=0).tolist(),
            "mean_ch_total_d8": np.mean([x["ch_total_d8"] for x in stall_day_profiles], axis=0).tolist(),
            "mean_ch_out_d8": np.mean([x["ch_out_d8"] for x in stall_day_profiles], axis=0).tolist(),
            "mean_land_out_tp_delta_mm": np.mean(stall_tp_signed_change, axis=0).tolist(),
            "stall_3frame_13w_prop_rate": float(np.mean(stall_3f_props)),
        },
        "era5_jjas_weak_vs_strong_wind": era5_jjas_contrast,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print("=== V4 DAILY TRAJECTORY (Days 1, 4, 8, 10, 14) ===")
    for d in (1, 4, 8, 10, 14):
        dt = daily_trajectory[f"day_{d}"]
        print(
            f"Day {d:2d}: SS_best={dt['mean_ss_best']:+.4f} | msl_bias={dt['model_bias'][4]:+.1f} (clim={dt['clim_bias'][4]:+.1f}, drift={dt['excess_model_drift'][4]:+.1f}) | "
            f"tcwv_bias={dt['model_bias'][5]:+.2f} (clim={dt['clim_bias'][5]:+.2f}, drift={dt['excess_model_drift'][5]:+.2f}) | "
            f"t2m_ss={dt['ss_best_per_ch'][0]:+.4f} tp_ss={dt['ss_best_per_ch'][1]:+.4f}"
        )
    print("\n=== WARM OCEAN FAILS (of 52) ===")
    for f in warm_fails:
        print(f)
    print("\n=== MONSOON STALL ENERGY TRAJECTORY (Days 1..10) ===")
    print("near_e:", [round(x, 2) for x in summary["monsoon_stall_summary"]["mean_near_e_by_day"]])
    print("out_e :", [round(x, 3) for x in summary["monsoon_stall_summary"]["mean_out_e_by_day"]])
    print("ch_total_d1:", [round(x, 2) for x in summary["monsoon_stall_summary"]["mean_ch_total_d1"]])
    print("ch_total_d8:", [round(x, 2) for x in summary["monsoon_stall_summary"]["mean_ch_total_d8"]])
    print("ch_out_d8  :", [round(x, 3) for x in summary["monsoon_stall_summary"]["mean_ch_out_d8"]])
    print("3-frame stall prop rate (13w):", summary["monsoon_stall_summary"]["stall_3frame_13w_prop_rate"])
    print("\n=== ERA5 JJAS WEAK - STRONG ARABIAN SEA WIND ===")
    for k, v in era5_jjas_contrast.items():
        print(k, v)
    return summary


if __name__ == "__main__":
    run_diagnostics()
