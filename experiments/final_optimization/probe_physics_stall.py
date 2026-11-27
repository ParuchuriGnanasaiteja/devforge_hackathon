"""Diagnose Item D & E: test V4 response to monsoon_stall with/without pressure & moisture coupling
plus sensitivity of V4 to u10/v10 vs tcwv/t2m perturbations across JJAS windows.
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

NC_PATH = Path(r"C:\Hackathons\climate-data\india_climate_train.nc")
V4_DIR = REPO_ROOT / "experiments/v4_baseline_backup/artifacts"


def main() -> None:
    torch.set_num_threads(4)
    pred = MonsoonPredictor(V4_DIR)
    arch = load_climate_archive(NC_PATH)
    _, va_idx = chronological_split_indices(arch.dates)
    va_data, va_dates = arch.data[va_idx], arch.dates[va_idx]
    std = np.asarray(json.loads((V4_DIR / "stats.json").read_text())["std"], dtype=np.float32)

    box_as = C.box_mask(C.BOX_ARABIAN_SEA)
    near_as = S.near_mask(C.BOX_ARABIAN_SEA)
    wg = ((C.LAT >= 8) & (C.LAT <= 20))[:, None] & ((C.LON >= 73) & (C.LON <= 78))[None, :] & (arch.static[0] >= 0.5)

    # JJAS stride-14 windows
    win_starts = list(range(0, len(va_dates) - C.T_IN - 10 + 1, 14))
    jjas_wi = [wi for wi, s in enumerate(win_starts) if va_dates[s + 2].month in (6, 7, 8, 9)]

    scenarios = ["wind_only_stall", "wind_plus_msl(+240Pa)", "wind_plus_dry(-2kg)", "wind_plus_msl_dry", "dry_only(-2kg)"]
    res = {k: {"props": [], "out_e0": [], "late_out_e": [], "wg_tp_d1_4": [], "d1_ch": [], "d8_ch": []} for k in scenarios}

    for wi in jjas_wi:
        s = win_starts[wi]
        init = va_data[s : s + 3]
        ld = va_dates[s + 2]
        doy = date_to_doy_sincos(ld).tolist()
        base = pred.predict_rollout(init, doy, 10, None)
        p_wind = S.make_shock("monsoon_stall", init[-1], std)

        p_msl = p_wind.copy()
        p_msl[4][box_as] += 240.0

        p_dry = p_wind.copy()
        p_dry[5][box_as] -= 2.0

        p_both = p_wind.copy()
        p_both[4][box_as] += 240.0
        p_both[5][box_as] -= 2.0

        p_dry_only = np.zeros_like(p_wind)
        p_dry_only[5][box_as] = -2.0

        for name, pert in zip(scenarios, [p_wind, p_msl, p_dry, p_both, p_dry_only]):
            out = pred.predict_rollout(init, doy, 10, pert)
            chk = S.causality_checks(base, out, C.BOX_ARABIAN_SEA, std)
            d = out - base
            e = S._energy(d, std)
            out_e = np.array([e[k][~near_as].sum() for k in range(10)])
            res[name]["props"].append(chk["propagates"])
            res[name]["out_e0"].append(float(out_e[0]))
            res[name]["late_out_e"].append(float(out_e[3:8].mean()))
            res[name]["wg_tp_d1_4"].append(float(d[:4, 1][:, wg].mean()))
            res[name]["d1_ch"].append([float(((d[0, c] / std[c]) ** 2).sum()) for c in range(6)])
            res[name]["d8_ch"].append([float(((d[7, c] / std[c]) ** 2).sum()) for c in range(6)])

    print(f"=== V4 JJAS (n={len(jjas_wi)}) MONSOON STALL PRESSURE & MOISTURE CONDITIONING PROBE ===")
    out_summary = {}
    for name in scenarios:
        r = res[name]
        s_dict = {
            "propagates_rate": float(np.mean(r["props"])),
            "mean_out_e0": float(np.mean(r["out_e0"])),
            "mean_late_out_e": float(np.mean(r["late_out_e"])),
            "mean_wg_tp_d1_4_mm": float(np.mean(r["wg_tp_d1_4"])),
            "mean_d1_ch_energy": [round(float(x), 2) for x in np.mean(r["d1_ch"], axis=0)],
            "mean_d8_ch_energy": [round(float(x), 2) for x in np.mean(r["d8_ch"], axis=0)],
        }
        out_summary[name] = s_dict
        print(
            f"{name:22s}: prop={s_dict['propagates_rate']:5.1%} | out_e0={s_dict['mean_out_e0']:5.2f} -> late={s_dict['mean_late_out_e']:5.2f} "
            f"| WG_tp={s_dict['mean_wg_tp_d1_4_mm']:+.3f}mm | d1_ch={s_dict['mean_d1_ch_energy']}"
        )
    Path(REPO_ROOT / "experiments/final_optimization/exp1_v4_repro/stall_coupling_probe.json").write_text(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
