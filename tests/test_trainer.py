from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bikecast import features, metrics, trainer
from bikecast.config import Config
from bikecast.registry import Registry
from conftest import make_synthetic_feature_table


@pytest.fixture()
def fast_cfg(tmp_path):
    return replace(Config(project_root=tmp_path), n_estimators=25, num_leaves=8)


def test_candidate_cuts_at_backoff_and_holds_out_validation(feature_table, fast_cfg):
    now = pd.Timestamp("2012-06-01 12:00")
    cand = trainer.train_candidate(feature_table, fast_cfg, now_ts=now)

    cutoff = now - pd.Timedelta(hours=fast_cfg.gate_window_hours)
    rows = feature_table[feature_table["ts"] <= cutoff]
    assert cand.trained_until == rows["ts"].max()
    assert cand.trained_until <= cutoff

    val = rows[rows["ts"] >= cand.val_start]
    train = rows[rows["ts"] < cand.val_start]
    assert cand.n_val == len(val) and cand.n_train == len(train)
    assert cand.n_train + cand.n_val == len(rows)
    assert (val["ts"].max() - val["ts"].min()) <= pd.Timedelta(weeks=fast_cfg.validation_weeks)
    assert val["ts"].min() > train["ts"].max()

    cols = features.feature_columns(fast_cfg)
    pred = cand.booster.predict(val[cols])
    assert cand.mae_ref == pytest.approx(metrics.mae(val["cnt"], pred))
    assert cand.mae_ref > 0


def test_candidate_ignores_rows_after_cutoff(fast_cfg):
    table = make_synthetic_feature_table()
    now = table["ts"].iloc[2500]
    cutoff = now - pd.Timedelta(hours=168)

    cand1 = trainer.train_candidate(table, fast_cfg, now_ts=now)

    mutated = table.copy()
    later = mutated["ts"] > cutoff
    mutated.loc[later, "cnt"] = 99999.0
    cols = features.feature_columns(fast_cfg)
    mutated.loc[later, cols] = -777.0

    cand2 = trainer.train_candidate(mutated, fast_cfg, now_ts=now)
    window = table[(table["ts"] > cutoff) & (table["ts"] <= now)]
    assert np.allclose(cand1.predict_rows(window, fast_cfg), cand2.predict_rows(window, fast_cfg))
    assert cand1.trained_until == cand2.trained_until


def test_too_little_history_raises(feature_table, fast_cfg):
    with pytest.raises(trainer.TrainError):
        trainer.train_candidate(feature_table, fast_cfg, now_ts=pd.Timestamp("2011-01-05 00:00"))


def test_missing_columns_raise(feature_table, fast_cfg):
    with pytest.raises(trainer.TrainError, match="missing"):
        trainer.train_candidate(
            feature_table.drop(columns=["lag_168"]), fast_cfg, now_ts=pd.Timestamp("2012-06-01")
        )


def test_promote_initial_model(feature_table, fast_cfg):
    registry = Registry(fast_cfg)
    version, cand = trainer.promote_initial_model(fast_cfg, registry, feature_table)

    assert version == "v1"
    assert cand.trained_until == pd.Timestamp("2011-12-31 23:00")
    assert registry.active_version == "v1"
    entry = registry.entry("v1")
    assert entry["trained_until"] == "2011-12-31T23:00:00"
    assert entry["gate"]["promoted_on"] == "initial"
    assert entry["mae_ref"] == pytest.approx(cand.mae_ref)
    assert entry["mae_ref"] > 0
    assert registry.load_booster() is not None


def test_initial_model_never_trains_on_the_replay_year(feature_table, fast_cfg):
    first = pd.Timestamp("2012-01-01 00:00")
    assert (feature_table["ts"] == first).any()

    cand = trainer.train_candidate(
        feature_table, fast_cfg, now_ts=first - pd.Timedelta(hours=1), back_off_hours=0
    )
    assert cand.trained_until == pd.Timestamp("2011-12-31 23:00")

    mutated = feature_table.copy()
    mutated.loc[mutated["ts"] >= first, "cnt"] = -1234.0
    cand2 = trainer.train_candidate(
        mutated, fast_cfg, now_ts=first - pd.Timedelta(hours=1), back_off_hours=0
    )
    assert cand2.trained_until == cand.trained_until

    row = feature_table[feature_table["ts"] == first]
    cols = features.feature_columns(fast_cfg)
    assert np.allclose(cand.booster.predict(row[cols]), cand2.booster.predict(row[cols]))


def test_promote_initial_model_two_registries_are_independent(feature_table, fast_cfg, tmp_path):
    registry = Registry(fast_cfg)
    trainer.promote_initial_model(fast_cfg, registry, feature_table)
    other = replace(fast_cfg, project_root=tmp_path / "other")
    assert Registry(other).active_version is None
