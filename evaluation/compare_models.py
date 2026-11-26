"""Rigorous side-by-side comparison of v1, v2, and v3 checkpoints on identical validation windows."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from evaluation.baselines import build_train_climatology, climatology_rollout, persistence_rollout
from ml.inference import MonsoonPredictor
from monsoon_r1 import contract as C, scoring as S


def csi_counts(pred_tp: np.ndarray, true_tp: np.ndarray, thr: float) -> dict:
    p = pred_tp > thr
    t = true_tp > thr
    hits = int((p & t).sum())
    misses = int((~p & t).sum())
    false_alarms = int((p & ~t).sum())
    denom = hits + misses + false_alarms
    val = float(hits / denom) if denom > 0 else float("nan")
    return {"tp": hits, "fp": false_alarms, "fn": misses, "csi": val}


def evaluate_checkpoint(
    ckpt_path: Path,
    label: str,
    val_data: np.ndarray,
    val_dates: np.ndarray,
    clim: np.ndarray,
    std: np.ndarray,
    win_starts: list[int],
    shock_starts: list[int],
) -> dict:
    # Temporarily point MonsoonPredictor to a staging copy or swap path cleanly via predictor load
    import shutil
    tmp_dir = Path("artifacts/_cmp_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2("artifacts/norm_stats.json", tmp_dir / "norm_stats.json")
    shutil.copy2("artifacts/static_fields.npz", tmp_dir / "static_fields.npz")
    shutil.copy2(ckpt_path, tmp_dir / "model.pt")
    pred = MonsoonPredictor(tmp_dir)

    steps = C.SCORE_STEPS
    preds, trues, persists, clims, timings_ms, val_fails = [], [], [], [], [], []
    for s in win_starts:
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        doy_sc = date_to_doy_sincos(last_date).tolist()
        t0 = time.perf_counter()
        out = pred.predict_rollout(init_states, doy_sc, steps, perturbation=None)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        bad = S.validity(out, steps)
        if bad:
            val_fails.append({"date": str(last_date), "errors": bad})
        preds.append(out)
        trues.append(val_data[s + C.T_IN : s + C.T_IN + steps])
        persists.append(persistence_rollout(init_states, steps))
        clims.append(climatology_rollout(clim, last_date, steps))

    preds_arr = np.stack(preds)
    trues_arr = np.stack(trues)
    pers_arr = np.stack(persists)
    clim_arr = np.stack(clims)

    leads_out = {}
    ss_all, csi_ss_all = [], []
    for lead in C.LEAD_DAYS:
        idx = lead - 1
        p_d, t_d, pe_d, cl_d = preds_arr[:, idx], trues_arr[:, idx], pers_arr[:, idx], clim_arr[:, idx]
        sk = S.skill_vs_best_ref(p_d, t_d, pe_d, cl_d)
        r_pers = S.rmse_lat(pe_d, t_d)
        r_clim = S.rmse_lat(cl_d, t_d)

        # Official evaluator uses thr=10.0 across all pooled validation grids for that lead
        cnt_10 = csi_counts(p_d[:, 1], t_d[:, 1], 10.0)
        cnt_10_p = csi_counts(pe_d[:, 1], t_d[:, 1], 10.0)
        cnt_10_c = csi_counts(cl_d[:, 1], t_d[:, 1], 10.0)
        cnt_5 = csi_counts(p_d[:, 1], t_d[:, 1], 5.0)
        cnt_20 = csi_counts(p_d[:, 1], t_d[:, 1], 20.0)

        csi_ss = S.csi_skill(cnt_10["csi"], cnt_10_p["csi"], cnt_10_c["csi"])
        ss_all.extend([float(v) for v in sk["ss"]])
        if np.isfinite(csi_ss):
            csi_ss_all.append(float(csi_ss))

        leads_out[f"day_{lead}"] = {
            "rmse_model": {ch: float(sk["rmse"][i]) for i, ch in enumerate(C.CHANNELS)},
            "rmse_persist": {ch: float(r_pers[i]) for i, ch in enumerate(C.CHANNELS)},
            "rmse_clim": {ch: float(r_clim[i]) for i, ch in enumerate(C.CHANNELS)},
            "ss_vs_best_ref": {ch: float(sk["ss"][i]) for i, ch in enumerate(C.CHANNELS)},
            "ss_vs_persist": {ch: float(sk["ss_persist"][i]) for i, ch in enumerate(C.CHANNELS)},
            "csi_gt_10mm": cnt_10,
            "csi_gt_10mm_persist": cnt_10_p,
            "csi_gt_10mm_clim": cnt_10_c,
            "csi_gt_5mm": cnt_5,
            "csi_gt_20mm": cnt_20,
            "csi_skill": float(csi_ss),
        }

    day8_ratios = np.stack([S.variance_ratio(preds_arr[i, 7], trues_arr[i, 7]) for i in range(len(win_starts))])
    anti_blur_pts = S.anti_blur_points(day8_ratios)

    warm_list, stall_list, null_list, shock_fails = [], [], [], []
    for s in shock_starts:
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        doy_sc = date_to_doy_sincos(last_date).tolist()
        base = pred.predict_rollout(init_states, doy_sc, steps, None)

        out_w = pred.predict_rollout(init_states, doy_sc, steps, S.make_shock("warm_ocean", init_states[-1], std))
        if S.validity(out_w, steps):
            shock_fails.append({"shock": "warm_ocean", "date": str(last_date), "err": S.validity(out_w, steps)})
        warm_list.append(S.causality_checks(base, out_w, C.BOX_BAY_OF_BENGAL, std))

        out_s = pred.predict_rollout(init_states, doy_sc, steps, S.make_shock("monsoon_stall", init_states[-1], std))
        if S.validity(out_s, steps):
            shock_fails.append({"shock": "monsoon_stall", "date": str(last_date), "err": S.validity(out_s, steps)})
        stall_list.append(S.causality_checks(base, out_s, C.BOX_ARABIAN_SEA, std))

        out_n = pred.predict_rollout(init_states, doy_sc, steps, np.zeros_like(init_states[-1]))
        null_list.append(S.null_consistent(base, out_n, std))

    caus_pts = [S.causality_points([warm_list[i], stall_list[i]], bool(null_list[i])) for i in range(len(shock_starts))]
    fc_pts = S.forecast_points(ss_all, csi_ss_all)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    def _agg(lst):
        return {
            "n_windows": len(lst),
            "nonzero_rate": float(np.mean([c["nonzero"] for c in lst])),
            "localized_rate": float(np.mean([c["localized"] for c in lst])),
            "propagates_rate": float(np.mean([c["propagates"] for c in lst])),
            "no_teleport_rate": float(np.mean([c["no_teleport"] for c in lst])),
            "stable_rate": float(np.mean([c["stable"] for c in lst])),
            "mean_near_frac_day1": float(np.mean([c.get("near_frac_day1", 0.0) for c in lst])),
            "mean_far_frac_max": float(np.mean([c.get("far_frac_max", 0.0) for c in lst])),
        }

    total_70 = float(fc_pts["points"] + anti_blur_pts + np.mean(caus_pts))
    return {
        "label": label,
        "model_name": pred.model_name,
        "checkpoint": str(ckpt_path),
        "overall_score_70": total_70,
        "forecast_rmse_pts_30": fc_pts["rmse_pts"],
        "forecast_csi_pts_15": fc_pts["csi_pts"],
        "anti_blur_pts_10": float(anti_blur_pts),
        "causality_pts_15": float(np.mean(caus_pts)),
        "mean_ss": fc_pts["mean_ss"],
        "mean_csi_skill": fc_pts["mean_csi_skill"],
        "day8_var_ratio": {ch: float(np.nanmean(day8_ratios, axis=0)[i]) for i, ch in enumerate(C.CHANNELS)},
        "causality": {
            "warm_ocean": _agg(warm_list),
            "monsoon_stall": _agg(stall_list),
            "null_consistent_rate": float(np.mean(null_list)),
        },
        "latency_ms": {
            "mean": float(np.mean(timings_ms)),
            "p95": float(np.percentile(timings_ms, 95)),
            "max": float(np.max(timings_ms)),
        },
        "validity_all_pass": len(val_fails) == 0 and len(shock_fails) == 0,
        "leads": leads_out,
    }


def main() -> None:
    archive = load_climate_archive()
    train_idx, val_idx = chronological_split_indices(archive.dates)
    val_data, val_dates = archive.data[val_idx], archive.dates[val_idx]
    clim = build_train_climatology(archive.data[train_idx], archive.dates_int[train_idx], "artifacts/climatology.npy")
    std = np.asarray(json.loads(Path("artifacts/stats.json").read_text())["std"], dtype=np.float32)

    stride = 14
    max_start = len(val_dates) - C.T_IN - C.SCORE_STEPS
    win_starts = list(range(0, max_start + 1, stride))
    shock_starts = win_starts[::4]

    models = [
        ("v1", Path("artifacts/model_v1.pt.bak")),
        ("v2", Path("artifacts/model_v2.pt.bak")),
        ("v3", Path("artifacts/model_v3.pt.bak")),
    ]
    results = {}
    for lbl, ckpt in models:
        if ckpt.is_file():
            results[lbl] = evaluate_checkpoint(ckpt, lbl, val_data, val_dates, clim, std, win_starts, shock_starts)

    out_json = {
        "eval_window_count": len(win_starts),
        "shock_window_count": len(shock_starts),
        "val_date_range": f"{val_dates[0]}..{val_dates[-1]}",
        "stride_days": stride,
        "csi_aggregation_note": "Pooled contingency sums (TP, FP, FN) over all 52 windows x 32x36 grids per lead day, matching monsoon_r1.scoring.csi(pred_tp, true_tp, thr=10.0) across windows.",
        "models": results,
    }
    Path("reports/final_model_comparison.json").write_text(json.dumps(out_json, indent=2))

    # Build markdown report
    lines = [
        "# MonsoonVerse Final Model Comparison (v1 vs v2 vs v3)",
        "",
        f"- **Validation Split:** `{out_json['val_date_range']}` (`{len(win_starts)}` windows, stride `{stride}` days, `{len(shock_starts)}` shock windows)",
        f"- **CSI Aggregation:** {out_json['csi_aggregation_note']}",
        "",
        "## A. Overall Score & Runtime Summary",
        "| Metric | v1 | v2 | v3 |",
        "|---|---|---|---|",
    ]
    def g(m, *keys, fmt=".2f"):
        v = results.get(m, {})
        for k in keys:
            v = v.get(k, None) if isinstance(v, dict) else None
        return "N/A" if v is None else format(v, fmt)

    rows = [
        ("Overall Score (/70)", ("overall_score_70",), ".2f"),
        ("Forecast RMSE Skill (/30)", ("forecast_rmse_pts_30",), ".2f"),
        ("Rainfall CSI Score (/15)", ("forecast_csi_pts_15",), ".2f"),
        ("Day-8 Spatial Variance (/10)", ("anti_blur_pts_10",), ".2f"),
        ("Perturbation Causality (/15)", ("causality_pts_15",), ".2f"),
        ("Day-1 CSI (>10mm)", ("leads", "day_1", "csi_gt_10mm", "csi"), ".4f"),
        ("Day-4 CSI (>10mm)", ("leads", "day_4", "csi_gt_10mm", "csi"), ".4f"),
        ("Day-8 CSI (>10mm)", ("leads", "day_8", "csi_gt_10mm", "csi"), ".4f"),
        ("Warm BoB Propagates Rate", ("causality", "warm_ocean", "propagates_rate"), ".0%"),
        ("Arabian Sea Stall Propagates Rate", ("causality", "monsoon_stall", "propagates_rate"), ".0%"),
        ("CPU Mean Latency (ms)", ("latency_ms", "mean"), ".2f"),
        ("CPU Max Latency (ms)", ("latency_ms", "max"), ".2f"),
    ]
    for title, path, fmt in rows:
        lines.append(f"| {title} | {g('v1', *path, fmt=fmt)} | {g('v2', *path, fmt=fmt)} | {g('v3', *path, fmt=fmt)} |")

    lines.extend(["", "## B. Per-Channel RMSE (Day 1, Day 4, Day 8)"])
    for lead in ("day_1", "day_4", "day_8"):
        lines.append(f"### {lead.upper()}")
        lines.append("| Channel | Persist | Clim | v1 | v2 | v3 |")
        lines.append("|---|---|---|---|---|---|")
        for ch in C.CHANNELS:
            p_v = results["v1"]["leads"][lead]["rmse_persist"][ch]
            c_v = results["v1"]["leads"][lead]["rmse_clim"][ch]
            lines.append(
                f"| {ch} | {p_v:.4f} | {c_v:.4f} | {g('v1','leads',lead,'rmse_model',ch,fmt='.4f')} | {g('v2','leads',lead,'rmse_model',ch,fmt='.4f')} | {g('v3','leads',lead,'rmse_model',ch,fmt='.4f')} |"
            )
        lines.append("")

    lines.extend(["## C. Raw Contingency Counts & Threshold Sensitivity (tp > thr mm/day)"])
    for m in ("v1", "v2", "v3"):
        if m not in results:
            continue
        lines.append(f"### Model {m}")
        lines.append("| Lead | Thr (mm/day) | TP (Hits) | FP (False Alarms) | FN (Misses) | CSI |")
        lines.append("|---|---|---|---|---|---|")
        for lead in ("day_1", "day_4", "day_8"):
            for thr_key, thr_lbl in (("csi_gt_5mm", ">5"), ("csi_gt_10mm", ">10 (Official)"), ("csi_gt_20mm", ">20")):
                d = results[m]["leads"][lead][thr_key]
                lines.append(f"| {lead} | {thr_lbl} | {d['tp']} | {d['fp']} | {d['fn']} | {d['csi']:.4f} |")
        lines.append("")

    Path("reports/final_model_comparison.md").write_text("\n".join(lines) + "\n")
    print("Wrote reports/final_model_comparison.json and reports/final_model_comparison.md")


if __name__ == "__main__":
    main()
