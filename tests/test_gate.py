from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bikecast import features, gate, logging_setup, trainer
from bikecast.config import Config
from bikecast.registry import Registry
from conftest import make_synthetic_feature_table


@pytest.fixture()
def fast_cfg(tmp_path):
    return replace(Config(project_root=tmp_path), n_estimators=25, num_leaves=8)


def _active_v1(cfg, table):
    registry = Registry(cfg)
    version, cand = trainer.promote_initial_model(cfg, registry, table)
    assert version == "v1"
    return registry


# -- the pure rule ----------------------------------------------------------------------

def test_gate_decision_margin_boundary(fast_cfg):
    d = gate.gate_decision(candidate_mae=95.0, active_mae=100.0, candidate_std=1.0, window_observed=168, cfg=fast_cfg)
    assert d.promoted
    assert d.gain == pytest.approx(0.05)

    d = gate.gate_decision(candidate_mae=95.01, active_mae=100.0, candidate_std=1.0, window_observed=168, cfg=fast_cfg)
    assert not d.promoted
    assert "did not beat" in d.reason


def test_gate_decision_rejects_constant_and_short_windows(fast_cfg):
    d = gate.gate_decision(candidate_mae=1.0, active_mae=100.0, candidate_std=0.0, window_observed=168, cfg=fast_cfg)
    assert not d.promoted and "constant" in d.reason

    d = gate.gate_decision(candidate_mae=1.0, active_mae=100.0, candidate_std=1.0, window_observed=23, cfg=fast_cfg)
    assert not d.promoted and "only 23" in d.reason

    d = gate.gate_decision(candidate_mae=float("nan"), active_mae=100.0, candidate_std=1.0, window_observed=168, cfg=fast_cfg)
    assert not d.promoted

    d = gate.gate_decision(candidate_mae=1.0, active_mae=0.0, candidate_std=1.0, window_observed=168, cfg=fast_cfg)
    assert not d.promoted


# -- on the real data -------------------------------------------------------------------

def test_constant_bad_candidate_is_rejected(feature_table, fast_cfg):
    registry = _active_v1(fast_cfg, feature_table)
    now = pd.Timestamp("2012-06-01 12:00")
    cols = features.feature_columns(fast_cfg)

    import lightgbm as lgb

    X = feature_table[feature_table["ts"] <= now - pd.Timedelta(hours=168)][cols].iloc[:600]
    const_booster = lgb.train(
        trainer.lgb_params(fast_cfg),
        lgb.Dataset(X, label=np.zeros(len(X))),
        num_boost_round=5,
    )
    bad = trainer.Candidate(
        booster=const_booster,
        trained_until=now - pd.Timedelta(hours=168),
        mae_ref=0.0,
        params=trainer.lgb_params(fast_cfg),
        n_train=len(X),
        n_val=0,
    )

    decision = gate.apply_gate(fast_cfg, registry, bad, feature_table, now_ts=now)

    assert not decision.promoted
    assert "constant" in decision.reason
    assert registry.active_version == "v1"
    assert registry.versions() == ["v1"]

    events = logging_setup.events_log(fast_cfg).read_all()
    assert events[-1]["event"] == "rejection"
    assert events[-1]["active"] == "v1"
    assert events[-1]["window_hours"] == decision.window_observed


def test_window_only_counts_observed_rows(feature_table, fast_cfg):
    registry = _active_v1(fast_cfg, feature_table)
    # choose "now" shortly after a real gap so the window contains missing hours
    stamps = feature_table["ts"]
    jumps = stamps.diff()
    in_2012 = (jumps > pd.Timedelta(hours=1)) & (stamps >= pd.Timestamp("2012-03-01"))
    first_gap_row = int(jumps[in_2012].index[0])
    now = stamps.iloc[first_gap_row + 10]
    cols = features.feature_columns(fast_cfg)

    import lightgbm as lgb

    X = feature_table[feature_table["ts"] <= now - pd.Timedelta(hours=168)][cols].iloc[:400]
    const_booster = lgb.train(
        trainer.lgb_params(fast_cfg), lgb.Dataset(X, label=np.zeros(len(X))), num_boost_round=3
    )
    bad = trainer.Candidate(
        booster=const_booster,
        trained_until=now - pd.Timedelta(hours=168),
        mae_ref=0.0,
        params=trainer.lgb_params(fast_cfg),
        n_train=len(X),
        n_val=0,
    )
    decision = gate.apply_gate(fast_cfg, registry, bad, feature_table, now_ts=now)

    start = now - pd.Timedelta(hours=fast_cfg.gate_window_hours - 1)
    expected = len(feature_table[(feature_table["ts"] >= start) & (feature_table["ts"] <= now)])
    assert decision.window_observed == expected
    assert expected < fast_cfg.gate_window_hours  # real missing hours are inside that window
    assert registry.active_version == "v1"


def test_worse_candidate_is_rejected(feature_table, fast_cfg):
    registry = _active_v1(fast_cfg, feature_table)
    now = pd.Timestamp("2012-06-01 12:00")

    rng = np.random.default_rng(11)
    shuffled = feature_table.copy()
    shuffled["cnt"] = rng.permutation(shuffled["cnt"].to_numpy())
    bad = trainer.train_candidate(shuffled, fast_cfg, now_ts=now)

    decision = gate.apply_gate(fast_cfg, registry, bad, feature_table, now_ts=now)

    assert not decision.promoted
    assert decision.candidate_mae > decision.active_mae
    assert registry.active_version == "v1"
    assert registry.versions() == ["v1"]
    events = logging_setup.events_log(fast_cfg).read_all()
    assert events[-1]["event"] == "rejection"
    assert events[-1]["candidate_mae"] == pytest.approx(decision.candidate_mae)


def test_gate_refuses_candidate_trained_inside_the_window(feature_table, fast_cfg):
    registry = _active_v1(fast_cfg, feature_table)
    now = pd.Timestamp("2012-06-01 12:00")
    cand = trainer.train_candidate(feature_table, fast_cfg, now_ts=now)
    leaky = replace(cand, trained_until=now - pd.Timedelta(hours=10))

    with pytest.raises(gate.GateError, match="overlapping"):
        gate.apply_gate(fast_cfg, registry, leaky, feature_table, now_ts=now)


def test_gate_refuses_without_an_active_model(feature_table, fast_cfg):
    registry = Registry(fast_cfg)
    now = pd.Timestamp("2012-06-01 12:00")
    cand = trainer.train_candidate(feature_table, fast_cfg, now_ts=now)
    with pytest.raises(gate.GateError, match="no active model"):
        gate.apply_gate(fast_cfg, registry, cand, feature_table, now_ts=now)


# -- synthetic regime shift: a good candidate wins, then rollback restores v1 -------------

def test_good_candidate_promoted_then_rolled_back(tmp_path):
    cfg = replace(
        Config(project_root=tmp_path),
        n_estimators=60,
        num_leaves=8,
        validation_weeks=1,
    )
    table = make_synthetic_feature_table(cfg=cfg)
    cols = features.feature_columns(cfg)

    # v1: trained on the old regime only (up to the switch)
    active = trainer.train_candidate(table, cfg, now_ts=table["ts"].iloc[1200], back_off_hours=0)
    registry = Registry(cfg)
    registry.promote(
        active.booster,
        trained_until=active.trained_until,
        mae_ref=active.mae_ref,
        params=active.params,
        gate={"promoted_on": "test"},
        reason="old-regime model",
    )
    assert registry.active_version == "v1"

    now = table["ts"].iloc[2000]
    cand = trainer.train_candidate(table, cfg, now_ts=now)
    assert cand.trained_until <= now - pd.Timedelta(hours=cfg.gate_window_hours)

    decision = gate.apply_gate(cfg, registry, cand, table, now_ts=now)

    assert decision.promoted
    assert decision.version == "v2"
    assert decision.candidate_mae < decision.active_mae
    assert decision.gain > 0.05
    assert registry.active_version == "v2"
    assert registry.state["rollback_stack"] == ["v1"]

    events = logging_setup.events_log(cfg).read_all()
    assert events[-1]["event"] == "promotion"
    assert events[-1]["version"] == "v2"
    assert events[-1]["gate"]["candidate_mae"] == pytest.approx(decision.candidate_mae)

    # the active predictions really changed
    window = gate.gate_window(table, cfg, now)
    new_pred = registry.load_booster().predict(window[cols])
    old_pred = registry.load_booster("v1").predict(window[cols])
    assert abs(float(np.mean(new_pred)) - float(np.mean(old_pred))) > 50
    assert np.allclose(new_pred, cand.booster.predict(window[cols]))

    # rollback brings the old model back
    assert registry.rollback() == "v1"
    assert registry.active_version == "v1"
    reloaded = Registry(cfg).load_booster()
    assert np.allclose(reloaded.predict(window[cols]), old_pred)
    events = logging_setup.events_log(cfg).read_all()
    assert events[-1]["event"] == "rollback"
    assert events[-1]["from"] == "v2" and events[-1]["to"] == "v1"
