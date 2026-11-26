"""Unit checks for data_pipeline, normalization, and doy_sincos progression."""
from __future__ import annotations

import datetime as dt

import numpy as np

from data_pipeline.dataset import MonsoonWindowDataset, date_to_doy_sincos
from data_pipeline.load_data import chronological_split_indices, load_climate_archive
from data_pipeline.normalization import Normalizer
from ml.inference import advance_doy_sincos


def test_data_pipeline_and_doy_rotation() -> None:
    archive = load_climate_archive()
    train_idx, val_idx = chronological_split_indices(archive.dates)
    assert archive.dates[train_idx[-1]] < archive.dates[val_idx[0]]
    assert len(train_idx) == 5478
    assert len(val_idx) == 731

    for log1p_tp in (False, True):
        norm = Normalizer.fit(archive.data[train_idx[:100]], archive.static, log1p_tp=log1p_tp)
        sample = archive.data[val_idx[:5]].copy()
        rec = norm.denormalize(norm.normalize(sample))
        assert np.allclose(rec, sample, atol=1e-3, rtol=1e-4)

    ds = MonsoonWindowDataset(
        archive.data[val_idx[:30]],
        archive.data[val_idx[:30]],
        archive.dates[val_idx[:30]],
        horizon=6,
    )
    init_n, doy_sc, tgt_n, _ = ds[0]
    assert init_n.shape == (3, 6, 32, 36)
    assert doy_sc.shape == (2,)
    assert tgt_n.shape == (6, 6, 32, 36)

    # Verify 2D rotation matches contract doy_sincos over 10 consecutive non-leap-year days
    d0 = dt.date(2021, 6, 15)
    s_cur, c_cur = date_to_doy_sincos(d0).tolist()
    for step in range(1, 11):
        s_cur, c_cur = advance_doy_sincos(s_cur, c_cur)
        exp = date_to_doy_sincos(d0 + dt.timedelta(days=step))
        assert np.allclose([s_cur, c_cur], exp, atol=1e-5)
    print("data_pipeline + doy_rotation checks: PASS")


if __name__ == "__main__":
    test_data_pipeline_and_doy_rotation()
