"""Compute and export Persistence & Train-only Climatology baseline results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from data_pipeline.normalization import Normalizer
from evaluation.baselines import build_train_climatology, climatology_rollout, persistence_rollout
from monsoon_r1 import contract as C, scoring as S


def main() -> None:
    archive = load_climate_archive()
    train_idx, val_idx = chronological_split_indices(archive.dates)
    train_data, train_dates_int = archive.data[train_idx], archive.dates_int[train_idx]
    val_data, val_dates = archive.data[val_idx], archive.dates[val_idx]

    clim = build_train_climatology(train_data, train_dates_int, out_path="artifacts/climatology.npy")

    # Save train-only normalizers (both standard and log1p_tp for controlled comparison)
    norm_std = Normalizer.fit(train_data, archive.static, log1p_tp=False)
    norm_log = Normalizer.fit(train_data, archive.static, log1p_tp=True)
    norm_std.save("artifacts/norm_stats_standard.json")
    norm_log.save("artifacts/norm_stats_log1p.json")

    stride = 14
    steps = C.SCORE_STEPS
    max_start = len(val_dates) - C.T_IN - steps
    win_starts = list(range(0, max_start + 1, stride))

    trues, persists, clims = [], [], []
    for s in win_starts:
        init_states = val_data[s : s + C.T_IN]
        last_date = val_dates[s + C.T_IN - 1]
        trues.append(val_data[s + C.T_IN : s + C.T_IN + steps])
        persists.append(persistence_rollout(init_states, steps))
        clims.append(climatology_rollout(clim, last_date, steps))

    trues_arr = np.stack(trues, axis=0)
    pers_arr = np.stack(persists, axis=0)
    clim_arr = np.stack(clims, axis=0)

    out = {
        "train_range": f"{archive.dates[train_idx[0]]}..{archive.dates[train_idx[-1]]}",
        "train_days": int(len(train_idx)),
        "val_range": f"{archive.dates[val_idx[0]]}..{archive.dates[val_idx[-1]]}",
        "val_days": int(len(val_idx)),
        "num_windows": len(win_starts),
        "stride_days": stride,
        "channels": list(C.CHANNELS),
        "leads": {},
    }
    for lead in C.LEAD_DAYS:
        idx = lead - 1
        t_d, p_d, c_d = trues_arr[:, idx], pers_arr[:, idx], clim_arr[:, idx]
        out["leads"][f"day_{lead}"] = {
            "rmse_persistence": [float(v) for v in S.rmse_lat(p_d, t_d)],
            "rmse_climatology": [float(v) for v in S.rmse_lat(c_d, t_d)],
            "csi_persistence": float(S.csi(p_d[:, 1], t_d[:, 1])),
            "csi_climatology": float(S.csi(c_d[:, 1], t_d[:, 1])),
            "var_ratio_persistence": [
                float(v) for v in np.nanmean([S.variance_ratio(p_d[i], t_d[i]) for i in range(len(win_starts))], axis=0)
            ],
            "var_ratio_climatology": [
                float(v) for v in np.nanmean([S.variance_ratio(c_d[i], t_d[i]) for i in range(len(win_starts))], axis=0)
            ],
        }

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/baseline_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
