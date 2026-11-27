"""Inspect V4 seasonal errors, 14-day per-channel trajectory, input saliency, and v4_unet_plus stall comparison."""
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

NC_PATH = Path(r"C:\Hackathons\climate-data\india_climate_train.nc")


def main() -> None:
    d = json.loads((REPO_ROOT / "experiments/final_optimization/exp1_v4_repro/v4_deep_diagnostics.json").read_text())
    print("=== SEASONAL PERF (V4) ===")
    for s, v in d["seasonal_perf_52w"].items():
        ch8 = [round(x, 3) for x in v["d8_ch_ss"]]
        ch14 = [round(x, 3) for x in v["d14_ch_ss"]]
        print(f"{s:4s} (n={v['n']:2d}): D4={v['d4_ss_best']:+.4f} D8={v['d8_ss_best']:+.4f} D14={v['d14_ss_best']:+.4f} | D8_ch={ch8} | D14_ch={ch14}")

    print("\n=== ALL 14 DAYS TRAJECTORY (V4) ===")
    for day in range(1, 15):
        v = d["daily_trajectory_52w"][f"day_{day}"]
        ch_ss = [round(x, 3) for x in v["ss_best_per_ch"]]
        dr = [round(x, 2) for x in v["excess_model_drift"]]
        vr = [round(x, 2) for x in v["var_ratio"]]
        print(f"D{day:2d}: SS_best={v['mean_ss_best']:+.4f} SS_pe={v['mean_ss_persist']:+.4f} CSI={v['csi']:.4f} | ch_ss={ch_ss} | drift={dr} | var={vr}")

    print("\n=== WARM_OCEAN VS MONSOON_STALL (V4) ===")
    print("warm near_e d1..10 :", [round(x, 2) for x in d["warm_ocean_summary"]["mean_near_e_by_day"]])
    print("warm out_e  d1..10 :", [round(x, 2) for x in d["warm_ocean_summary"]["mean_out_e_by_day"]])
    print("warm out_ch d8     :", [round(x, 2) for x in d["warm_ocean_summary"]["mean_ch_out_d8"]])
    ms = d["monsoon_stall_summary"]
    print(f"stall cond1={ms['cond1_count']}/52 cond2={ms['cond2_count']}/52 median_late/peak={ms['median_ratio_late_peak']:.5f}")
    print("stall near_e d1..10:", [round(x, 2) for x in ms["mean_near_e_by_day"]])
    print("stall out_e  d1..10:", [round(x, 3) for x in ms["mean_out_e_by_day"]])
    print("stall ch_d1:", [round(x, 2) for x in ms["mean_ch_total_d1"]])
    print("stall ch_d4:", [round(x, 2) for x in ms["mean_ch_total_d4"]])
    print("stall ch_d8:", [round(x, 2) for x in ms["mean_ch_total_d8"]])
    print("stall out_ch_d8:", [round(x, 3) for x in ms["mean_ch_out_d8"]])
    print("stall land out tp delta (mm):", [round(x, 4) for x in ms["mean_land_out_tp_delta_mm"]])
    print("3-frame stall prop rate (13w):", ms["stall_3frame_13w_prop_rate"])

    torch.set_num_threads(4)
    arch = load_climate_archive(NC_PATH)
    _, va_idx = chronological_split_indices(arch.dates)
    va_data, va_dates = arch.data[va_idx], arch.dates[va_idx]
    std = np.asarray(json.loads((REPO_ROOT / "experiments/v4_baseline_backup/artifacts/stats.json").read_text())["std"], dtype=np.float32)

    for label, adir in [
        ("V4_baseline", REPO_ROOT / "experiments/v4_baseline_backup/artifacts"),
        ("v4_unet_plus", REPO_ROOT / "experiments/v4_unet_plus/artifacts"),
    ]:
        if not (adir / "model.pt").is_file():
            continue
        pred = MonsoonPredictor(adir)
        norm_init = torch.from_numpy(np.stack([pred._normalize_phys(va_data[i : i + 3]) for i in range(150, 270, 10)]))
        doy_t = torch.tensor([date_to_doy_sincos(va_dates[i + 2]).tolist() for i in range(150, 270, 10)], dtype=torch.float32)
        norm_init.requires_grad_(True)
        out = pred.model(norm_init, pred.static_t.expand(len(norm_init), -1, -1, -1), doy_t, pred.coord_t.expand(len(norm_init), -1, -1, -1))
        sal_all = np.zeros((6, 3))
        sal_self = np.zeros((6, 3))
        for c in range(6):
            pred.model.zero_grad()
            if norm_init.grad is not None:
                norm_init.grad.zero_()
            out[:, c].sum().backward(retain_graph=(c < 5))
            g = norm_init.grad.abs().mean(dim=(0, 3, 4))  # [3, 6]
            s_tot = g.sum(dim=1)
            sal_all[c] = (s_tot / s_tot.sum()).detach().numpy()
            s_self = g[:, c]
            sal_self[c] = (s_self / max(float(s_self.sum()), 1e-12)).detach().numpy()
        print(f"\n=== {label} INPUT TIME-LAG SALIENCY (JJAS) [t-2, t-1, t] ===")
        for ic, ch in enumerate(C.CHANNELS):
            print(f"  {ch:4s}: total=[{sal_all[ic,0]:.3f}, {sal_all[ic,1]:.3f}, {sal_all[ic,2]:.3f}] | self=[{sal_self[ic,0]:.3f}, {sal_self[ic,1]:.3f}, {sal_self[ic,2]:.3f}]")

        # Compare stall day-by-day on JJAS vs all 13 windows
        near_as = S.near_mask(C.BOX_ARABIAN_SEA)
        out_profs = []
        near_profs = []
        for wi in range(0, 52, 4):
            s = wi * 14
            init = va_data[s : s + C.T_IN]
            ld = va_dates[s + C.T_IN - 1]
            doy = date_to_doy_sincos(ld).tolist()
            base = pred.predict_rollout(init, doy, 10, None)
            os_ = pred.predict_rollout(init, doy, 10, S.make_shock("monsoon_stall", init[-1], std))
            es = S._energy(os_ - base, std)
            out_profs.append([float(es[k][~near_as].sum()) for k in range(10)])
            near_profs.append([float(es[k][near_as].sum()) for k in range(10)])
        print(f"  {label} 13w stall near_e:", [round(x, 2) for x in np.mean(near_profs, axis=0)])
        print(f"  {label} 13w stall out_e :", [round(x, 3) for x in np.mean(out_profs, axis=0)])


if __name__ == "__main__":
    main()
