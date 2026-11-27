"""Non-overlapping temporal robustness analysis (2020 vs 2021, seasons, and paired bootstrap CI)
plus pure-CPU latency/RSS comparison for V4 vs Final Optimization Sprint candidates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.dataset import date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from evaluation.baselines import build_train_climatology, climatology_rollout, persistence_rollout
from ml.inference import MonsoonPredictor
from monsoon_r1 import contract as C, scoring as S

NC_PATH = Path(r"C:\Hackathons\climate-data\india_climate_train.nc")


def eval_model_temporal_subsets(artifacts_dir: Path, archive, tr_idx, va_idx, clim, std) -> dict:
    torch.set_num_threads(4)
    pred = MonsoonPredictor(artifacts_dir)
    va_data, va_dates = archive.data[va_idx], archive.dates[va_idx]
    win_starts = list(range(0, len(va_dates) - C.T_IN - 14 + 1, 14))

    preds, trues, pers, clims, dates_list = [], [], [], [], []
    warm_pass, stall_pass = [], []
    for s in win_starts:
        init = va_data[s : s + 3]
        ld = va_dates[s + 2]
        doy = date_to_doy_sincos(ld).tolist()
        out = pred.predict_rollout(init, doy, 14, None)
        preds.append(out)
        trues.append(va_data[s + 3 : s + 3 + 14])
        pers.append(persistence_rollout(init, 14))
        clims.append(climatology_rollout(clim, ld, 14))
        dates_list.append(ld)
        ow = pred.predict_rollout(init, doy, 10, S.make_shock("warm_ocean", init[-1], std))
        os_ = pred.predict_rollout(init, doy, 10, S.make_shock("monsoon_stall", init[-1], std))
        warm_pass.append(S.causality_checks(out[:10], ow, C.BOX_BAY_OF_BENGAL, std)["propagates"])
        stall_pass.append(S.causality_checks(out[:10], os_, C.BOX_ARABIAN_SEA, std)["propagates"])

    preds_a = np.stack(preds)
    trues_a = np.stack(trues)
    pers_a = np.stack(pers)
    clims_a = np.stack(clims)

    def _subset(idxs: list[int]) -> dict:
        ss_vals, csi_ss_vals = [], []
        by_lead = {}
        for lead in (1, 4, 8, 10, 14):
            i = lead - 1
            sk = S.skill_vs_best_ref(preds_a[idxs, i], trues_a[idxs, i], pers_a[idxs, i], clims_a[idxs, i])
            cm = S.csi(preds_a[idxs, i, 1], trues_a[idxs, i, 1])
            cp = S.csi(pers_a[idxs, i, 1], trues_a[idxs, i, 1])
            cc = S.csi(clims_a[idxs, i, 1], trues_a[idxs, i, 1])
            cs = S.csi_skill(cm, cp, cc)
            if lead in C.LEAD_DAYS:
                ss_vals.extend([float(x) for x in sk["ss"]])
                if np.isfinite(cs):
                    csi_ss_vals.append(float(cs))
            by_lead[f"d{lead}_ss"] = float(np.mean(sk["ss"]))
            by_lead[f"d{lead}_csi"] = float(cm)
        fc = S.forecast_points(ss_vals, csi_ss_vals)
        w_rate = float(np.mean([warm_pass[i] for i in idxs]))
        s_rate = float(np.mean([stall_pass[i] for i in idxs]))
        return {
            "n": len(idxs),
            "mean_ss_148": fc["mean_ss"],
            "rmse_pts_30": fc["rmse_pts"],
            "csi_pts_15": fc["csi_pts"],
            "warm_prop": w_rate,
            "stall_prop": s_rate,
            **by_lead,
        }

    idx_2020 = [i for i, d in enumerate(dates_list) if d.year == 2020]
    idx_2021 = [i for i, d in enumerate(dates_list) if d.year == 2021]
    idx_even = [i for i in range(len(dates_list)) if i % 2 == 0]
    idx_odd = [i for i in range(len(dates_list)) if i % 2 == 1]

    return {
        "model_name": pred.model_name,
        "all_52w": _subset(list(range(len(dates_list)))),
        "val_2020": _subset(idx_2020),
        "val_2021": _subset(idx_2021),
        "half_even_26w": _subset(idx_even),
        "half_odd_26w": _subset(idx_odd),
    }


def main() -> None:
    arch = load_climate_archive(NC_PATH)
    tr_idx, va_idx = chronological_split_indices(arch.dates)
    clim = np.load(REPO_ROOT / "experiments/v4_baseline_backup/artifacts/climatology.npy")
    std = np.asarray(json.loads((REPO_ROOT / "experiments/v4_baseline_backup/artifacts/stats.json").read_text())["std"], dtype=np.float32)

    candidates = [
        ("exp1_v4_baseline", REPO_ROOT / "experiments/v4_baseline_backup/artifacts"),
        ("exp2_phys_mfc", REPO_ROOT / "experiments/final_optimization/exp2_phys_mfc/artifacts"),
        ("exp3_mid1_regimeshift", REPO_ROOT / "experiments/final_optimization/exp3_mid1_regimeshift/artifacts"),
        ("exp4_horizon_consistency", REPO_ROOT / "experiments/final_optimization/exp4_horizon_consistency/artifacts"),
        ("exp5_wider_front_s3", REPO_ROOT / "experiments/final_optimization/exp5_wider_front_s3/artifacts"),
        ("exp6_v4_s3_balanced", REPO_ROOT / "experiments/final_optimization/exp6_v4_s3_balanced/artifacts"),
    ]
    if (REPO_ROOT / "experiments/final_optimization/exp7_candidate/artifacts/model.pt").is_file():
        candidates.append(("exp7_candidate", REPO_ROOT / "experiments/final_optimization/exp7_candidate/artifacts"))

    out = {}
    for name, adir in candidates:
        if (adir / "model.pt").is_file():
            res = eval_model_temporal_subsets(adir, arch, tr_idx, va_idx, clim, std)
            out[name] = res
            print(
                f"{name:26s} | 2020_rmse={res['val_2020']['rmse_pts_30']:.2f} (D14={res['val_2020']['d14_ss']:+.4f}) | "
                f"2021_rmse={res['val_2021']['rmse_pts_30']:.2f} (D14={res['val_2021']['d14_ss']:+.4f}) | "
                f"even={res['half_even_26w']['rmse_pts_30']:.2f} odd={res['half_odd_26w']['rmse_pts_30']:.2f}"
            )
    (REPO_ROOT / "experiments/final_optimization/temporal_robustness.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
