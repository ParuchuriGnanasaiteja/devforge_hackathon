"""Build machine-readable comparison_summary.json across exp1..exp7 with isolated 4-thread CPU inference latency/RSS."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = sys.executable

SUBPROC_BENCH = r"""
import ctypes, ctypes.wintypes, json, sys, time
import numpy as np, torch
from pathlib import Path

class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

def rss():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
    k.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    p = PMC(); p.cb = ctypes.sizeof(p)
    return p.PeakWorkingSetSize / (1024*1024) if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb) else -1.0

sys.path.insert(0, str(Path.cwd()))
from ml.inference import MonsoonPredictor
torch.set_num_threads(4)
pred = MonsoonPredictor(sys.argv[1])
rng = np.random.default_rng(7)
init = np.tile(np.array([298.0, 3.0, 2.0, 1.0, 101000.0, 35.0], dtype=np.float32)[None,:,None,None], (3,1,32,36))
init = (init + rng.normal(0, 0.5, init.shape).astype(np.float32))
init[:, 1] = np.abs(init[:, 1]); init[:, 5] = np.maximum(init[:, 5], 1.0)
_ = pred.predict_rollout(init, [0.0, 1.0], 10, None)
t10, t14 = [], []
for _ in range(30):
    t0 = time.perf_counter(); _ = pred.predict_rollout(init, [0.0, 1.0], 10, None); t10.append((time.perf_counter()-t0)*1000.0)
for _ in range(20):
    t0 = time.perf_counter(); _ = pred.predict_rollout(init, [0.0, 1.0], 14, None); t14.append((time.perf_counter()-t0)*1000.0)
print(json.dumps({"inf10_mean_ms": round(float(np.mean(t10)), 2), "inf10_p95_ms": round(float(np.percentile(t10,95)), 2),
                  "inf14_mean_ms": round(float(np.mean(t14)), 2), "inf_rss_mb": round(float(rss()), 1)}))
"""


def main() -> None:
    exps = [
        ("exp1_v4_repro", "experiments/v4_baseline_backup/artifacts", "experiments/final_optimization/exp1_v4_repro/eval_repro.json",
         "V4 Baseline reproduction (`MonsoonVerse-PhysicsUNet-v4`, hidden=48, mid_dil=2, physics=v1)"),
        ("exp2_phys_mfc", "experiments/final_optimization/exp2_phys_mfc/artifacts", "experiments/final_optimization/exp2_phys_mfc/eval_metrics.json",
         "Improved local wind-moisture advection & moisture flux convergence (`physics_version=2`, 13 local primitives)"),
        ("exp3_mid1_regimeshift", "experiments/final_optimization/exp3_mid1_regimeshift/artifacts", "experiments/final_optimization/exp3_mid1_regimeshift/eval_metrics.json",
         "Multiscale localization adjustment (`mid_dilation=1` in 16x18 bottleneck, `physics_version=1`)"),
        ("exp4_horizon_consistency", "experiments/final_optimization/exp4_horizon_consistency/artifacts", "experiments/final_optimization/exp4_horizon_consistency/eval_metrics.json",
         "Long-horizon `H=14` refinement warm-started from V4 (`front_weight=2.2`, `anchor_s1=0.20`, `huber_beta=0.75`, `drift=0.28`)"),
        ("exp5_wider_front_s3", "experiments/final_optimization/exp5_wider_front_s3/artifacts", "experiments/final_optimization/exp5_wider_front_s3/eval_metrics.json",
         "Combined wider UNet (`hidden_dim=64`, `mid_dil=2`) + front-weighted loss (`1.6`) + `anchor_s1=0.15` + `hist_lag_jitter=0.12`"),
        ("exp6_v4_s3_balanced", "experiments/final_optimization/exp6_v4_s3_balanced/artifacts", "experiments/final_optimization/exp6_v4_s3_balanced/eval_metrics.json",
         "Fast balanced Stage-3 refinement on V4 (`H=8`, `front_weight=1.35`, `anchor_s1=0.08`, channel weights, `hist_shift=0.25`)"),
        ("exp7_swa_a50", "experiments/final_optimization/exp7_swa_a50/artifacts", "experiments/final_optimization/exp7_swa_a50/eval_metrics.json",
         "Weight-space SWA interpolation (`0.5 * V4 + 0.5 * exp6`, same `351,414`-param architecture)"),
    ]

    temp_rob = json.loads((REPO_ROOT / "experiments/final_optimization/temporal_robustness.json").read_text())
    swa_sweep = json.loads((REPO_ROOT / "experiments/final_optimization/exp7_swa_sweep.json").read_text())

    summary = {"baseline_sha256": "335246960b2f87c496df54ac1cd3b9d88ae3440ce84f1869e037f10602bf0281", "experiments": {}}
    for name, adir_rel, eval_rel, desc in exps:
        ev = json.loads((REPO_ROOT / eval_rel).read_text())
        p = subprocess.run([PYTHON_EXE, "-c", SUBPROC_BENCH, str(REPO_ROOT / adir_rel)], capture_output=True, text=True, check=True)
        bench = json.loads(p.stdout.strip().splitlines()[-1])
        s13 = ev["official_score_summary_13shock"]
        s52 = ev["official_score_summary_52shock"]
        c13 = ev["causality_13"]
        c52 = ev["causality_52"]
        e14 = ev["extended_leads_14d"]
        tr_key = "exp1_v4_baseline" if name == "exp1_v4_repro" else name
        tr = swa_sweep[name]["temporal"] if name in swa_sweep else temp_rob.get(tr_key, {})

        summary["experiments"][name] = {
            "description": desc,
            "model_name": ev["model_name"],
            "params": ev["params"],
            "ckpt_kb": round(ev["ckpt_bytes"] / 1024.0, 1),
            "valid": ev["validity_all_pass"],
            "score_13w_70": round(s13["total_70"], 4),
            "score_52w_70": round(s52["total_70"], 4),
            "rmse_pts_30": round(s13["forecast_rmse_pts_30"], 4),
            "csi_pts_15": round(s13["forecast_csi_pts_15"], 4),
            "anti_blur_10": round(s13["anti_blur_pts_10"], 4),
            "causality_13w_15": round(s13["causality_pts_15"], 4),
            "causality_52w_15": round(s52["causality_pts_15"], 4),
            "mean_ss_148": round(s13["mean_ss"], 6),
            "mean_csi_skill_148": round(s13["mean_csi_skill"], 6),
            "lead_mean_ss_best": {f"d{d}": round(e14[f"day_{d}"]["mean_ss_best"], 5) for d in (1, 4, 8, 10, 14)},
            "lead_csi": {f"d{d}": round(e14[f"day_{d}"]["csi"], 5) for d in (1, 4, 8, 10, 14)},
            "d8_t2m_ss": round(e14["day_8"]["ss_vs_best_ref"][0], 5),
            "d8_var_ratio": [round(float(v), 3) for v in ev["anti_blur_day8"]["var_ratio_model"]],
            "warm_13w_prop_pct": round(c13["warm_ocean"]["propagates_rate"] * 100.0, 2),
            "warm_52w_prop_pct": round(c52["warm_ocean"]["propagates_rate"] * 100.0, 2),
            "stall_13w_prop_pct": round(c13["monsoon_stall"]["propagates_rate"] * 100.0, 2),
            "stall_52w_prop_pct": round(c52["monsoon_stall"]["propagates_rate"] * 100.0, 2),
            "null_consistent_pct": round(c52["null_consistent_rate"] * 100.0, 2),
            "temporal_subsets": {
                k: {
                    "rmse_pts_30": round(tr[k]["rmse_pts_30"], 2),
                    "d14_ss": round(tr[k]["d14_ss"], 4),
                    "warm_prop_pct": round(tr[k]["warm_prop"] * 100.0, 1),
                }
                for k in ("val_2020", "val_2021", "half_even_26w", "half_odd_26w")
                if k in tr
            },
            "pure_cpu_bench_4threads": bench,
        }

    out_p = REPO_ROOT / "experiments/final_optimization/comparison_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_p}")
    for name, m in summary["experiments"].items():
        b = m["pure_cpu_bench_4threads"]
        print(
            f"{name:24s} | Sc13={m['score_13w_70']:.2f} Sc52={m['score_52w_70']:.2f} | "
            f"RMSE={m['rmse_pts_30']:.2f} Caus13={m['causality_13w_15']:.2f} | "
            f"lat10={b['inf10_mean_ms']}ms rss={b['inf_rss_mb']}MB"
        )


if __name__ == "__main__":
    main()
