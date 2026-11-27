"""Unified evaluation harness for MonsoonVerse candidates (official 10d + extended 14d + latency/RSS)."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from evaluation.baselines import build_train_climatology, climatology_rollout, persistence_rollout
from ml.inference import MonsoonPredictor
from monsoon_r1 import contract as C, scoring as S


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_rss_mb() -> float:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_PMC), ctypes.wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return -1.0
    return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)


def _agg_causality(checks: list[dict]) -> dict:
    return {
        "n_windows": len(checks),
        "nonzero_rate": float(np.mean([c["nonzero"] for c in checks])),
        "localized_rate": float(np.mean([c["localized"] for c in checks])),
        "propagates_rate": float(np.mean([c["propagates"] for c in checks])),
        "no_teleport_rate": float(np.mean([c["no_teleport"] for c in checks])),
        "stable_rate": float(np.mean([c["stable"] for c in checks])),
        "mean_near_frac_day1": float(np.mean([c.get("near_frac_day1", 0.0) for c in checks])),
        "mean_far_frac_max": float(np.mean([c.get("far_frac_max", 0.0) for c in checks])),
        "cond1_growth_rate": float(np.mean([c.get("cond1_growth", False) for c in checks])),
        "cond2_2pct_rate": float(np.mean([c.get("cond2_2pct", False) for c in checks])),
        "mean_late_out_e": float(np.mean([c.get("late_out_e", 0.0) for c in checks])),
        "mean_peak_e": float(np.mean([c.get("peak_e", 0.0) for c in checks])),
    }


def _causality_with_detail(base: np.ndarray, shock: np.ndarray, box, std: np.ndarray) -> dict:
    chk = S.causality_checks(base, shock, box, std)
    if chk.get("finite", False):
        d = shock - base
        e = S._energy(d, std)
        near = S.near_mask(box)
        out_e = np.array([e[k][~near].sum() for k in range(e.shape[0])])
        late = float(out_e[3:8].mean()) if e.shape[0] >= 8 else float(out_e[-1])
        peak = float(max(e.sum(axis=(1, 2)).max(), 1e-12))
        chk["cond1_growth"] = bool(late > 1.5 * float(out_e[0]) + 1e-12)
        chk["cond2_2pct"] = bool(late > 0.02 * peak)
        chk["late_out_e"] = late
        chk["peak_e"] = peak
    return chk


def evaluate_artifacts(
    artifacts_dir: Path,
    nc_path: Path = REPO_ROOT / "data/india_climate_train.nc",
    out_json: Path | None = None,
    stride: int = 14,
) -> dict:
    torch.set_num_threads(4)
    predictor = MonsoonPredictor(artifacts_dir)
    n_params = sum(p.numel() for p in predictor.model.parameters())
    ckpt_bytes = (artifacts_dir / "model.pt").stat().st_size

    archive = load_climate_archive(nc_path)
    train_idx, val_idx = chronological_split_indices(archive.dates)
    train_data, train_dates_int = archive.data[train_idx], archive.dates_int[train_idx]
    val_data, val_dates = archive.data[val_idx], archive.dates[val_idx]

    clim_p = artifacts_dir / "climatology.npy"
    clim = np.load(clim_p) if clim_p.is_file() else build_train_climatology(train_data, train_dates_int)
    stats_p = artifacts_dir / "stats.json"
    if not stats_p.is_file():
        stats_p = REPO_ROOT / "artifacts/stats.json"
    std = np.asarray(json.loads(stats_p.read_text())["std"], dtype=np.float32)

    # 52 stride-14 windows (note 52*14 + 3 + 14 = 745? Check exact count)
    max_start_10 = len(val_dates) - C.T_IN - C.SCORE_STEPS
    win_starts_10 = list(range(0, max_start_10 + 1, stride))
    max_start_14 = len(val_dates) - C.T_IN - 14
    win_starts_14 = list(range(0, max_start_14 + 1, stride))

    preds10, trues10, pers10, clim10, lat_10_ms = [], [], [], [], []
    val_fails = []
    # Warm up
    _ = predictor.predict_rollout(val_data[0 : C.T_IN], date_to_doy_sincos(val_dates[C.T_IN - 1]).tolist(), 10, None)

    for s in win_starts_10:
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        doy_sc = date_to_doy_sincos(last_date).tolist()
        t0 = time.perf_counter()
        out10 = predictor.predict_rollout(init_states, doy_sc, 10, None)
        lat_10_ms.append((time.perf_counter() - t0) * 1000.0)
        bad = S.validity(out10, 10)
        if float(out10[:, 5].min()) < -1e-6:
            bad.append("negative tcwv")
        if bad:
            val_fails.append({"date": str(last_date), "errors": bad})
        preds10.append(out10)
        trues10.append(val_data[s + C.T_IN : s + C.T_IN + 10])
        pers10.append(persistence_rollout(init_states, 10))
        clim10.append(climatology_rollout(clim, last_date, 10))

    preds10_a = np.stack(preds10)
    trues10_a = np.stack(trues10)
    pers10_a = np.stack(pers10)
    clim10_a = np.stack(clim10)

    # Extended 14-day evaluation
    preds14, trues14, pers14, clim14, lat_14_ms = [], [], [], [], []
    for s in win_starts_14:
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        doy_sc = date_to_doy_sincos(last_date).tolist()
        t0 = time.perf_counter()
        out14 = predictor.predict_rollout(init_states, doy_sc, 14, None)
        lat_14_ms.append((time.perf_counter() - t0) * 1000.0)
        preds14.append(out14)
        trues14.append(val_data[s + C.T_IN : s + C.T_IN + 14])
        pers14.append(persistence_rollout(init_states, 14))
        clim14.append(climatology_rollout(clim, last_date, 14))
    preds14_a = np.stack(preds14)
    trues14_a = np.stack(trues14)
    pers14_a = np.stack(pers14)
    clim14_a = np.stack(clim14)

    # Official leads (1, 4, 8) on the 52 10d windows
    ss_all, csi_ss_all = [], []
    official_leads = {}
    for lead in C.LEAD_DAYS:
        idx = lead - 1
        p_d, t_d, pe_d, cl_d = preds10_a[:, idx], trues10_a[:, idx], pers10_a[:, idx], clim10_a[:, idx]
        sk = S.skill_vs_best_ref(p_d, t_d, pe_d, cl_d)
        r_p = S.rmse_lat(pe_d, t_d)
        r_c = S.rmse_lat(cl_d, t_d)
        csi_m = S.csi(p_d[:, 1], t_d[:, 1])
        csi_p = S.csi(pe_d[:, 1], t_d[:, 1])
        csi_c = S.csi(cl_d[:, 1], t_d[:, 1])
        csi_ss = S.csi_skill(csi_m, csi_p, csi_c)
        ss_all.extend([float(v) for v in sk["ss"]])
        if np.isfinite(csi_ss):
            csi_ss_all.append(float(csi_ss))
        official_leads[f"day_{lead}"] = {
            "rmse_model": [float(v) for v in sk["rmse"]],
            "rmse_persist": [float(v) for v in r_p],
            "rmse_clim": [float(v) for v in r_c],
            "ss_vs_best_ref": [float(v) for v in sk["ss"]],
            "ss_vs_persist": [float(v) for v in sk["ss_persist"]],
            "ss_vs_clim": [float(v) for v in sk["ss_clim"]],
            "mean_ss_best": float(np.mean(sk["ss"])),
            "mean_ss_persist": float(np.mean(sk["ss_persist"])),
            "mean_ss_clim": float(np.mean(sk["ss_clim"])),
            "bias": [float(v) for v in (p_d - t_d).mean(axis=(0, 2, 3))],
            "csi": float(csi_m),
            "csi_persist": float(csi_p),
            "csi_clim": float(csi_c),
            "csi_skill": float(csi_ss),
        }

    # Extended leads (1, 4, 8, 10, 14) on 14d-eligible windows
    extended_leads = {}
    for lead in (1, 4, 8, 10, 14):
        idx = lead - 1
        p_d, t_d, pe_d, cl_d = preds14_a[:, idx], trues14_a[:, idx], pers14_a[:, idx], clim14_a[:, idx]
        sk = S.skill_vs_best_ref(p_d, t_d, pe_d, cl_d)
        r_p = S.rmse_lat(pe_d, t_d)
        r_c = S.rmse_lat(cl_d, t_d)
        csi_m = S.csi(p_d[:, 1], t_d[:, 1])
        csi_p = S.csi(pe_d[:, 1], t_d[:, 1])
        csi_c = S.csi(cl_d[:, 1], t_d[:, 1])
        var_r = [float(v) for v in np.nanmean([S.variance_ratio(p_d[i], t_d[i]) for i in range(len(win_starts_14))], axis=0)]
        extended_leads[f"day_{lead}"] = {
            "n_windows": len(win_starts_14),
            "rmse_model": [float(v) for v in sk["rmse"]],
            "rmse_persist": [float(v) for v in r_p],
            "rmse_clim": [float(v) for v in r_c],
            "ss_vs_best_ref": [float(v) for v in sk["ss"]],
            "ss_vs_persist": [float(v) for v in sk["ss_persist"]],
            "ss_vs_clim": [float(v) for v in sk["ss_clim"]],
            "mean_ss_best": float(np.mean(sk["ss"])),
            "mean_ss_persist": float(np.mean(sk["ss_persist"])),
            "mean_ss_clim": float(np.mean(sk["ss_clim"])),
            "bias": [float(v) for v in (p_d - t_d).mean(axis=(0, 2, 3))],
            "csi": float(csi_m),
            "csi_skill": float(S.csi_skill(csi_m, csi_p, csi_c)),
            "var_ratio": var_r,
        }

    day8_ratios = np.stack([S.variance_ratio(preds10_a[i, 7], trues10_a[i, 7]) for i in range(len(win_starts_10))])
    anti_blur_pts = S.anti_blur_points(day8_ratios)

    # Causality on ALL 52 windows + official 13-window stride-4 subset
    warm_all, stall_all, null_all = [], [], []
    shock_fails = []
    for wi, s in enumerate(win_starts_10):
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        doy_sc = date_to_doy_sincos(last_date).tolist()
        base = preds10_a[wi]

        out_w = predictor.predict_rollout(init_states, doy_sc, 10, S.make_shock("warm_ocean", init_states[-1], std))
        if S.validity(out_w, 10):
            shock_fails.append({"shock": "warm_ocean", "date": str(last_date), "errors": S.validity(out_w, 10)})
        warm_all.append(_causality_with_detail(base, out_w, C.BOX_BAY_OF_BENGAL, std))

        out_s = predictor.predict_rollout(init_states, doy_sc, 10, S.make_shock("monsoon_stall", init_states[-1], std))
        if S.validity(out_s, 10):
            shock_fails.append({"shock": "monsoon_stall", "date": str(last_date), "errors": S.validity(out_s, 10)})
        stall_all.append(_causality_with_detail(base, out_s, C.BOX_ARABIAN_SEA, std))

        out_n = predictor.predict_rollout(init_states, doy_sc, 10, np.zeros_like(init_states[-1]))
        null_all.append(S.null_consistent(base, out_n, std))

    sub_idx = list(range(0, len(win_starts_10), 4))
    caus_pts_13 = [S.causality_points([warm_all[i], stall_all[i]], bool(null_all[i])) for i in sub_idx]
    caus_pts_52 = [S.causality_points([warm_all[i], stall_all[i]], bool(null_all[i])) for i in range(len(win_starts_10))]
    fc_pts = S.forecast_points(ss_all, csi_ss_all)

    report = {
        "model_name": predictor.model_name,
        "params": int(n_params),
        "ckpt_bytes": int(ckpt_bytes),
        "latency_10d_ms": {
            "mean": float(np.mean(lat_10_ms)),
            "p95": float(np.percentile(lat_10_ms, 95)),
            "max": float(np.max(lat_10_ms)),
        },
        "latency_14d_ms": {
            "mean": float(np.mean(lat_14_ms)),
            "p95": float(np.percentile(lat_14_ms, 95)),
            "max": float(np.max(lat_14_ms)),
        },
        "peak_rss_mb": float(peak_rss_mb()),
        "validity_all_pass": len(val_fails) == 0 and len(shock_fails) == 0,
        "validity_failures": val_fails[:5],
        "shock_failures": shock_fails[:5],
        "official_score_summary_13shock": {
            "forecast_rmse_pts_30": float(fc_pts["rmse_pts"]),
            "forecast_csi_pts_15": float(fc_pts["csi_pts"]),
            "mean_ss": float(fc_pts["mean_ss"]),
            "mean_csi_skill": float(fc_pts["mean_csi_skill"]),
            "anti_blur_pts_10": float(anti_blur_pts),
            "causality_pts_15": float(np.mean(caus_pts_13)),
            "total_70": float(fc_pts["points"] + anti_blur_pts + np.mean(caus_pts_13)),
        },
        "official_score_summary_52shock": {
            "causality_pts_15": float(np.mean(caus_pts_52)),
            "total_70": float(fc_pts["points"] + anti_blur_pts + np.mean(caus_pts_52)),
        },
        "anti_blur_day8": {
            "var_ratio_model": [float(v) for v in np.nanmean(day8_ratios, axis=0)],
            "points": float(anti_blur_pts),
        },
        "causality_13": {
            "warm_ocean": _agg_causality([warm_all[i] for i in sub_idx]),
            "monsoon_stall": _agg_causality([stall_all[i] for i in sub_idx]),
            "null_consistent_rate": float(np.mean([null_all[i] for i in sub_idx])),
        },
        "causality_52": {
            "warm_ocean": _agg_causality(warm_all),
            "monsoon_stall": _agg_causality(stall_all),
            "null_consistent_rate": float(np.mean(null_all)),
        },
        "official_leads": official_leads,
        "extended_leads_14d": extended_leads,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = evaluate_artifacts(Path(args.artifacts), out_json=Path(args.out) if args.out else None)
    s13 = rep["official_score_summary_13shock"]
    s52 = rep["official_score_summary_52shock"]
    print(f"=== {rep['model_name']} ({rep['params']:,} params, {rep['ckpt_bytes']/1024:.1f} KB) ===")
    print(f"Latency 10d: mean={rep['latency_10d_ms']['mean']:.2f}ms p95={rep['latency_10d_ms']['p95']:.2f}ms | Peak RSS={rep['peak_rss_mb']:.1f}MB | Valid={rep['validity_all_pass']}")
    print(f"Score (13w caus): {s13['total_70']:.2f}/70 (RMSE={s13['forecast_rmse_pts_30']:.2f}, CSI={s13['forecast_csi_pts_15']:.2f}, Blur={s13['anti_blur_pts_10']:.2f}, Caus={s13['causality_pts_15']:.2f})")
    print(f"Score (52w caus): {s52['total_70']:.2f}/70 (Caus={s52['causality_pts_15']:.2f})")
    for k in ("day_1", "day_4", "day_8", "day_10", "day_14"):
        d = rep["extended_leads_14d"][k]
        print(f"  {k:6s}: SS_best={d['mean_ss_best']:+.4f}, SS_pers={d['mean_ss_persist']:+.4f}, SS_clim={d['mean_ss_clim']:+.4f}, CSI={d['csi']:.4f}, t2m_SS={d['ss_vs_best_ref'][0]:+.4f}")
    c52 = rep["causality_52"]
    c13 = rep["causality_13"]
    print(f"  Shock 13w: warm={c13['warm_ocean']['propagates_rate']:.1%}, stall={c13['monsoon_stall']['propagates_rate']:.1%}, null={c13['null_consistent_rate']:.0%}")
    print(f"  Shock 52w: warm={c52['warm_ocean']['propagates_rate']:.1%}, stall={c52['monsoon_stall']['propagates_rate']:.1%}, null={c52['null_consistent_rate']:.0%}")
