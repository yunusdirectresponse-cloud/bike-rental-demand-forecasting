from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bikecast import extratrees
from bikecast.config import Config
from conftest import DATA_ROOT, make_synthetic_feature_table


def _cfg(tmp_path):
    return replace(
        Config(project_root=tmp_path, data_root=DATA_ROOT),
        replay_start="2011-02-01 00:00",
        validation_weeks=1,
    )


def test_extratrees_trains_and_predicts(tmp_path):
    cfg = _cfg(tmp_path)
    table = make_synthetic_feature_table(n=1500, start="2011-01-01 00:00", cfg=cfg)
    # some missing values, as the real feature table has at the start and after gaps
    table.loc[table.index[:5], "lag_1"] = np.nan
    table.loc[table.index[40:45], "roll_24_mean"] = np.nan

    et = extratrees.train_extratrees(table, cfg, n_estimators=12)

    assert et.n_train > 0
    assert np.isfinite(et.mae_ref)
    preds = et.predict(table.iloc[100:110])
    assert len(preds) == 10
    assert np.isfinite(preds).all()
    assert float(np.std(preds)) > 0


def test_predict_2012_covers_replay_rows_only(tmp_path):
    cfg = _cfg(tmp_path)
    table = make_synthetic_feature_table(n=1500, start="2011-01-01 00:00", cfg=cfg)
    et = extratrees.train_extratrees(table, cfg, n_estimators=10)

    preds = extratrees.predict_2012(et, table, cfg)

    assert len(preds) == int((table["ts"] >= pd.Timestamp(cfg.replay_start)).sum())
    assert list(preds.columns) == ["ts", "actual", "y_hat_et"]
    assert np.isfinite(preds["y_hat_et"]).all()
    assert preds["ts"].min() >= pd.Timestamp(cfg.replay_start)


def test_benchmark_rows_restricts_to_common_hours(tmp_path):
    cfg = _cfg(tmp_path)
    table = make_synthetic_feature_table(n=1500, start="2011-01-01 00:00", cfg=cfg)
    et = extratrees.train_extratrees(table, cfg, n_estimators=10)
    preds = extratrees.predict_2012(et, table, cfg)

    replay = pd.DataFrame(
        {
            "ts": [preds["ts"].iloc[0], preds["ts"].iloc[1], preds["ts"].iloc[2]],
            "observed": [True, True, False],
            "actual": [1.0, 2.0, np.nan],
            "y_hat": [1.0, 2.0, np.nan],
            "baseline_last_week": [1.0, np.nan, np.nan],
            "baseline_frozen": [1.0, 2.0, np.nan],
        }
    )
    rows = extratrees.benchmark_rows(preds, replay)

    assert len(rows) == 1
    assert rows["ts"].iloc[0] == preds["ts"].iloc[0]


def test_benchmark_without_replay_uses_all_rows(tmp_path):
    cfg = _cfg(tmp_path)
    table = make_synthetic_feature_table(n=1500, start="2011-01-01 00:00", cfg=cfg)
    et = extratrees.train_extratrees(table, cfg, n_estimators=10)
    preds = extratrees.predict_2012(et, table, cfg)

    rows = extratrees.benchmark_rows(preds, None)
    assert len(rows) == len(preds)


def test_too_little_data_raises(tmp_path):
    cfg = _cfg(tmp_path)
    tiny = make_synthetic_feature_table(n=40, start="2011-01-01 00:00", cfg=cfg)
    with pytest.raises(extratrees.ExtraTreesError):
        extratrees.train_extratrees(tiny, cfg, n_estimators=5)
