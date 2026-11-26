"""Chronological sliding-window PyTorch datasets with zero train/val leakage."""
from __future__ import annotations

import datetime as dt

import numpy as np
import torch
from torch.utils.data import Dataset

from monsoon_r1.contract import T_IN, doy_sincos as contract_doy_sincos


def date_to_doy_sincos(d: dt.date) -> np.ndarray:
    """Match monsoon_r1.contract.doy_sincos(doy) where doy = tm_yday (1..366)."""
    doy = d.timetuple().tm_yday
    return np.asarray(contract_doy_sincos(doy), dtype=np.float32)


class MonsoonWindowDataset(Dataset):
    """Returns (init_norm [3,6,32,36], doy_sincos [2], target_norm [H,6,32,36], target_phys [H,6,32,36]).

    All indices are strictly confined within a single contiguous split (`data_split`),
    preventing any cross-boundary window leakage between train and validation.
    """

    def __init__(
        self,
        data_phys: np.ndarray,
        data_norm: np.ndarray,
        dates: np.ndarray,
        t_in: int = T_IN,
        horizon: int = 1,
        stride: int = 1,
    ):
        assert len(data_phys) == len(data_norm) == len(dates)
        self.data_phys = torch.from_numpy(np.ascontiguousarray(data_phys, dtype=np.float32))
        self.data_norm = torch.from_numpy(np.ascontiguousarray(data_norm, dtype=np.float32))
        self.doy_sc = torch.from_numpy(
            np.stack([date_to_doy_sincos(d) for d in dates]).astype(np.float32)
        )
        self.t_in = t_in
        self.horizon = horizon

        max_start = len(dates) - t_in - horizon
        if max_start < 0:
            raise ValueError(f"Split too short ({len(dates)} days) for t_in={t_in}, horizon={horizon}")
        self.starts = np.arange(0, max_start + 1, stride, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = int(self.starts[idx])
        last_in = s + self.t_in - 1
        init_norm = self.data_norm[s : s + self.t_in]                       # [3, 6, 32, 36]
        doy_sc = self.doy_sc[last_in]                                       # [2] for LAST input day
        target_norm = self.data_norm[last_in + 1 : last_in + 1 + self.horizon]  # [H, 6, 32, 36]
        target_phys = self.data_phys[last_in + 1 : last_in + 1 + self.horizon]  # [H, 6, 32, 36]
        return init_norm, doy_sc, target_norm, target_phys
