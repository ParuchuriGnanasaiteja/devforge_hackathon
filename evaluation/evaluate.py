"""Reproducible evaluation against monsoon_r1.scoring on chronological validation windows."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from evaluation.baselines import build_train_climatology, climatology_rollout, persistence_rollout
from monsoon_r1 import contract as C, scoring as S


def evaluate_model(
    predictor,
    nc_path: str | Path,
    stats_json: str | Path,
    climatology_path: str | Path,
    reports_dir: str | Path,
    stride: int = 14,
    steps: int = C.SCORE_STEPS,
    shock_stride: int = 60,
) -> dict:
    """Evaluate predictor vs persistence and train-only climatology on 2020-2021 val split."""
    archive = load_climate_archive(nc_path)
    train_idx, val_idx = chronological_split_indices(archive.dates)
    train_data, train_dates_int = archive.data[train_idx], archive.dates_int[train_idx]
    val_data, val_dates = archive.data[val_idx], archive.dates[val_idx]

    clim_p = Path(climatology_path)
    if clim_p.is_file():
        clim = np.load(clim_p)
    else:
        clim = build_train_climatology(train_data, train_dates_int, out_path=clim_p)

    stats = json.loads(Path(stats_json).read_text())
    std = np.asarray(stats["std"], dtype=np.float32)

    max_start = len(val_dates) - C.T_IN - steps
    win_starts = list(range(0, max_start + 1, stride))

    preds, trues, persists, clims = [], [], [], []
    timings_ms = []
    validity_failures = []

    for s in win_starts:
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        true_rollout = val_data[s + C.T_IN : s + C.T_IN + steps]
        doy_sc = date_to_doy_sincos(last_date).tolist()

        t0 = time.perf_counter()
        pred_rollout = predictor.predict_rollout(init_states, doy_sc, steps, perturbation=None)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

        bad = S.validity(pred_rollout, steps)
        if bad:
            validity_failures.append({"window_start": str(val_dates[s]), "errors": bad})

        preds.append(pred_rollout)
        trues.append(true_rollout)
        persists.append(persistence_rollout(init_states, steps))
        clims.append(climatology_rollout(clim, last_date, steps))

    preds_arr = np.stack(preds, axis=0)      # [W, steps, 6, 32, 36]
    trues_arr = np.stack(trues, axis=0)
    pers_arr = np.stack(persists, axis=0)
    clim_arr = np.stack(clims, axis=0)

    lead_metrics = {}
    ss_all = []
    csi_ss_all = []
    day4_ss_persist = None

    for lead in C.LEAD_DAYS:
        idx = lead - 1
        p_d, t_d, pe_d, cl_d = preds_arr[:, idx], trues_arr[:, idx], pers_arr[:, idx], clim_arr[:, idx]
        sk = S.skill_vs_best_ref(p_d, t_d, pe_d, cl_d)
        r_pers = S.rmse_lat(pe_d, t_d)
        r_clim = S.rmse_lat(cl_d, t_d)

        csi_m = S.csi(p_d[:, 1], t_d[:, 1])
        csi_p = S.csi(pe_d[:, 1], t_d[:, 1])
        csi_c = S.csi(cl_d[:, 1], t_d[:, 1])
        csi_ss = S.csi_skill(csi_m, csi_p, csi_c)

        ss_all.extend([float(v) for v in sk["ss"]])
        if np.isfinite(csi_ss):
            csi_ss_all.append(float(csi_ss))
        if lead == 4:
            day4_ss_persist = [float(v) for v in sk["ss_persist"]]

        lead_metrics[f"day_{lead}"] = {
            "channels": list(C.CHANNELS),
            "rmse_model": [float(v) for v in sk["rmse"]],
            "rmse_persist": [float(v) for v in r_pers],
            "rmse_clim": [float(v) for v in r_clim],
            "ss_vs_best_ref": [float(v) for v in sk["ss"]],
            "ss_vs_persist": [float(v) for v in sk["ss_persist"]],
            "ss_vs_clim": [float(v) for v in sk["ss_clim"]],
            "mean_ss_vs_best_ref": float(np.nanmean(sk["ss"])),
            "mean_ss_vs_persist": float(np.nanmean(sk["ss_persist"])),
            "csi_model": float(csi_m),
            "csi_persist": float(csi_p),
            "csi_clim": float(csi_c),
            "csi_skill": float(csi_ss),
        }

    # Day-8 anti-blur spatial variance ratios
    day8_ratios = np.stack([S.variance_ratio(preds_arr[i, 7], trues_arr[i, 7]) for i in range(len(win_starts))])
    persist_day8_ratios = np.stack([S.variance_ratio(pers_arr[i, 7], trues_arr[i, 7]) for i in range(len(win_starts))])
    anti_blur_pts = S.anti_blur_points(day8_ratios)

    # Perturbation causality & null-shock checks across representative windows
    shock_starts = win_starts[::max(1, shock_stride // max(1, stride))]
    warm_checks, stall_checks, null_checks = [], [], []
    shock_validity_failures = []
    for wi in shock_starts:
        s = win_starts[win_starts.index(wi)]
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        doy_sc = date_to_doy_sincos(last_date).tolist()
        base = predictor.predict_rollout(init_states, doy_sc, steps, perturbation=None)

        p_warm = S.make_shock("warm_ocean", init_states[-1], std)
        out_warm = predictor.predict_rollout(init_states, doy_sc, steps, perturbation=p_warm)
        if S.validity(out_warm, steps):
            shock_validity_failures.append({"shock": "warm_ocean", "date": str(last_date), "errors": S.validity(out_warm, steps)})
        warm_checks.append(S.causality_checks(base, out_warm, C.BOX_BAY_OF_BENGAL, std))

        p_stall = S.make_shock("monsoon_stall", init_states[-1], std)
        out_stall = predictor.predict_rollout(init_states, doy_sc, steps, perturbation=p_stall)
        if S.validity(out_stall, steps):
            shock_validity_failures.append({"shock": "monsoon_stall", "date": str(last_date), "errors": S.validity(out_stall, steps)})
        stall_checks.append(S.causality_checks(base, out_stall, C.BOX_ARABIAN_SEA, std))

        out_null = predictor.predict_rollout(init_states, doy_sc, steps, perturbation=np.zeros_like(init_states[-1]))
        null_checks.append(S.null_consistent(base, out_null, std))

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
        }

    # Estimated judge causality points using per-window pass rate
    causality_pts_list = [
        S.causality_points([warm_checks[i], stall_checks[i]], bool(null_checks[i]))
        for i in range(len(shock_starts))
    ]
    fc_pts = S.forecast_points(ss_all, csi_ss_all)

    report = {
        "model_name": getattr(predictor, "model_name", "unknown"),
        "dataset": {
            "train_range": f"{archive.dates[train_idx[0]]}..{archive.dates[train_idx[-1]]}",
            "train_days": int(len(train_idx)),
            "val_range": f"{archive.dates[val_idx[0]]}..{archive.dates[val_idx[-1]]}",
            "val_days": int(len(val_idx)),
            "num_eval_windows": len(win_starts),
            "stride_days": stride,
            "steps": steps,
        },
        "latency_ms": {
            "mean": float(np.mean(timings_ms)),
            "p95": float(np.percentile(timings_ms, 95)),
            "max": float(np.max(timings_ms)),
        },
        "validity": {
            "forecast_failures": validity_failures,
            "shock_failures": shock_validity_failures,
            "all_valid": len(validity_failures) == 0 and len(shock_validity_failures) == 0,
        },
        "leads": lead_metrics,
        "anti_blur_day8": {
            "channels": list(C.CHANNELS),
            "mean_var_ratio_model": [float(v) for v in np.nanmean(day8_ratios, axis=0)],
            "mean_var_ratio_persist": [float(v) for v in np.nanmean(persist_day8_ratios, axis=0)],
            "anti_blur_points_out_of_10": float(anti_blur_pts),
        },
        "causality": {
            "warm_ocean": _agg_causality(warm_checks),
            "monsoon_stall": _agg_causality(stall_checks),
            "null_consistent_rate": float(np.mean(null_checks)),
            "mean_causality_points_out_of_15": float(np.mean(causality_pts_list)),
        },
        "estimated_score_summary": {
            "forecast_rmse_pts_30": fc_pts["rmse_pts"],
            "forecast_csi_pts_15": fc_pts["csi_pts"],
            "mean_ss": fc_pts["mean_ss"],
            "mean_csi_skill": fc_pts["mean_csi_skill"],
            "anti_blur_pts_10": float(anti_blur_pts),
            "causality_pts_15": float(np.mean(causality_pts_list)),
            "estimated_model_pts_out_of_70": float(fc_pts["points"] + anti_blur_pts + np.mean(causality_pts_list)),
            "day4_beats_persistence_mean": bool(np.nanmean(day4_ss_persist) > 0.0),
            "day4_ss_persist_per_channel": day4_ss_persist,
        },
    }

    rdir = Path(reports_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "validation_results.json").write_text(json.dumps(report, indent=2))
    _write_markdown_report(report, rdir / "evaluation_report.md")
    return report


def _write_markdown_report(r: dict, out_path: Path) -> None:
    est = r["estimated_score_summary"]
    lines = [
        f"# MonsoonVerse Validation Report — `{r['model_name']}`",
        "",
        f"- **Train split:** {r['dataset']['train_range']} ({r['dataset']['train_days']} days)",
        f"- **Validation split:** {r['dataset']['val_range']} ({r['dataset']['val_days']} days, {r['dataset']['num_eval_windows']} windows, stride {r['dataset']['stride_days']}d)",
        f"- **CPU 10-step inference latency:** mean `{r['latency_ms']['mean']:.2f} ms`, p95 `{r['latency_ms']['p95']:.2f} ms`, max `{r['latency_ms']['max']:.2f} ms`",
        f"- **Validity gate:** `{'PASS' if r['validity']['all_valid'] else 'FAIL'}`",
        f"- **Day-4 beats persistence (mean SS > 0):** `{est['day4_beats_persistence_mean']}`",
        "",
        "## Estimated Score Breakdown (70 model-dependent pts; Repo 15 + Brief 15 separate)",
        f"- Forecast RMSE Skill: **{est['forecast_rmse_pts_30']:.2f} / 30** (mean SS = `{est['mean_ss']:.4f}`)",
        f"- Heavy-Rain CSI Skill (>10 mm/day): **{est['forecast_csi_pts_15']:.2f} / 15** (mean CSI skill = `{est['mean_csi_skill']:.4f}`)",
        f"- Anti-Blur (Day-8 spatial variance): **{est['anti_blur_pts_10']:.2f} / 10**",
        f"- Perturbation Causality: **{est['causality_pts_15']:.2f} / 15**",
        f"- **Estimated Model Total:** **{est['estimated_model_pts_out_of_70']:.2f} / 70**",
        "",
        "## Lead-Day RMSE & Skill",
    ]
    for lead_key, lm in r["leads"].items():
        lines.append(f"### {lead_key.upper()} (Mean SS vs best ref = `{lm['mean_ss_vs_best_ref']:.4f}`, vs persist = `{lm['mean_ss_vs_persist']:.4f}`, CSI = `{lm['csi_model']:.4f}` vs persist `{lm['csi_persist']:.4f}` / clim `{lm['csi_clim']:.4f}`)")
        lines.append("| Channel | Model RMSE | Persist RMSE | Clim RMSE | SS vs Best Ref | SS vs Persist |")
        lines.append("|---|---|---|---|---|---|")
        for i, ch in enumerate(lm["channels"]):
            lines.append(
                f"| {ch} | {lm['rmse_model'][i]:.4f} | {lm['rmse_persist'][i]:.4f} | {lm['rmse_clim'][i]:.4f} | {lm['ss_vs_best_ref'][i]:+.4f} | {lm['ss_vs_persist'][i]:+.4f} |"
            )
        lines.append("")

    ab = r["anti_blur_day8"]
    lines.append("## Day-8 Spatial Variance Ratio (Target: 0.40 .. 2.50)")
    lines.append("| Channel | Model / True Var | Persist / True Var |")
    lines.append("|---|---|---|")
    for i, ch in enumerate(ab["channels"]):
        lines.append(f"| {ch} | {ab['mean_var_ratio_model'][i]:.3f} | {ab['mean_var_ratio_persist'][i]:.3f} |")
    lines.append("")

    ca = r["causality"]
    lines.append("## Perturbation Causality")
    lines.append(f"- Null-shock consistency rate: `{ca['null_consistent_rate']:.2%}`")
    for sname in ("warm_ocean", "monsoon_stall"):
        s = ca[sname]
        lines.append(
            f"- **{sname}**: nonzero={s['nonzero_rate']:.0%}, localized={s['localized_rate']:.0%} (mean Day-1 near frac={s['mean_near_frac_day1']:.3f}), "
            f"propagates={s['propagates_rate']:.0%}, no_teleport={s['no_teleport_rate']:.0%} (max far frac={s['mean_far_frac_max']:.4f}), stable={s['stable_rate']:.0%}"
        )
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    from ml.inference import MonsoonPredictor

    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default="/home/gnanasaiteja/monsoon_data/india_climate_train.nc")
    ap.add_argument("--stats", default="artifacts/stats.json")
    ap.add_argument("--clim", default="artifacts/climatology.npy")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--stride", type=int, default=14)
    args = ap.parse_args()
    pred = MonsoonPredictor(args.artifacts)
    rep = evaluate_model(pred, args.nc, args.stats, args.clim, args.reports, stride=args.stride)
    print(json.dumps(rep["estimated_score_summary"], indent=2))
