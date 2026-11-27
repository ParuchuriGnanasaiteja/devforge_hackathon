"""Evaluate Weight-Space Averaging (SWA / Model Soup) along the V4 -> exp6 optimization path
plus clean verification across all 52 windows, causality, and 2020/2021 splits.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from experiments.eval_suite import evaluate_artifacts
from experiments.final_optimization.temporal_robustness import eval_model_temporal_subsets

NC_PATH = Path(r"C:\Hackathons\climate-data\india_climate_train.nc")
V4_DIR = REPO_ROOT / "experiments/v4_baseline_backup/artifacts"
EXP6_DIR = REPO_ROOT / "experiments/final_optimization/exp6_v4_s3_balanced/artifacts"


def main() -> None:
    ck_v4 = torch.load(V4_DIR / "model.pt", map_location="cpu", weights_only=True)
    ck_6 = torch.load(EXP6_DIR / "model.pt", map_location="cpu", weights_only=True)
    sd_v4, sd_6 = ck_v4["state_dict"], ck_6["state_dict"]

    arch = load_climate_archive(NC_PATH)
    tr_idx, va_idx = chronological_split_indices(arch.dates)
    import numpy as np
    clim = np.load(V4_DIR / "climatology.npy")
    std = np.asarray(json.loads((V4_DIR / "stats.json").read_text())["std"], dtype=np.float32)

    results = {}
    for alpha in (0.35, 0.50, 0.65, 0.80):
        name = f"exp7_swa_a{int(round(alpha*100))}"
        exp_dir = REPO_ROOT / "experiments/final_optimization" / name
        adir = exp_dir / "artifacts"
        adir.mkdir(parents=True, exist_ok=True)
        for fn in ("norm_stats.json", "static_fields.npz", "stats.json", "climatology.npy"):
            shutil.copy2(V4_DIR / fn, adir / fn)
        merged = {}
        for k in sd_v4:
            if k == "clim_fourier" or not torch.is_floating_point(sd_v4[k]):
                merged[k] = sd_v4[k].clone()
            else:
                merged[k] = (1.0 - alpha) * sd_v4[k] + alpha * sd_6[k]
        ckpt_path = adir / "model.pt"
        torch.save(
            {
                "model_name": f"MonsoonVerse-{name}",
                "model_config": ck_v4["model_config"],
                "state_dict": merged,
            },
            ckpt_path,
        )
        rep = evaluate_artifacts(adir, nc_path=NC_PATH, out_json=exp_dir / "eval_metrics.json")
        tr = eval_model_temporal_subsets(adir, arch, tr_idx, va_idx, clim, std)
        s13, s52 = rep["official_score_summary_13shock"], rep["official_score_summary_52shock"]
        e14 = rep["extended_leads_14d"]
        c13, c52 = rep["causality_13"], rep["causality_52"]
        results[name] = {"eval": s13, "score52": s52, "temporal": tr, "sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest()}
        print(
            f"{name:14s}: Score13={s13['total_70']:.2f}/70 Score52={s52['total_70']:.2f}/70 | "
            f"RMSE={s13['forecast_rmse_pts_30']:.2f} CSI={s13['forecast_csi_pts_15']:.2f} Caus13={s13['causality_pts_15']:.2f} Caus52={s52['causality_pts_15']:.2f} | "
            f"D1={e14['day_1']['mean_ss_best']:+.4f} D4={e14['day_4']['mean_ss_best']:+.4f} D8={e14['day_8']['mean_ss_best']:+.4f} D10={e14['day_10']['mean_ss_best']:+.4f} D14={e14['day_14']['mean_ss_best']:+.4f} | "
            f"warm13={c13['warm_ocean']['propagates_rate']:.1%} warm52={c52['warm_ocean']['propagates_rate']:.1%} stall52={c52['monsoon_stall']['propagates_rate']:.1%} | "
            f"2020={tr['val_2020']['rmse_pts_30']:.2f} 2021={tr['val_2021']['rmse_pts_30']:.2f} lat={rep['latency_10d_ms']['mean']:.1f}ms"
        )
    (REPO_ROOT / "experiments/final_optimization/exp7_swa_sweep.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
