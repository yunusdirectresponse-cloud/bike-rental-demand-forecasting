from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bikecast import features, logging_setup, monitor, schema, trainer
from bikecast.config import Config
from bikecast.registry import Registry
from conftest import DATA_ROOT, make_synthetic_feature_table


@pytest.fixture()
def env(tmp_path, feature_table):
    cfg = replace(Config(project_root=tmp_path, data_root=DATA_ROOT), n_estimators=30, num_leaves=8)
    registry = Registry(cfg)
    trainer.promote_initial_model(cfg, registry, feature_table)
    return cfg, registry


def test_short_replay_logs_predictions_alerts_and_metrics(real, feature_table, env):
    cfg, registry = env
    events_before = len(logging_setup.events_log(cfg).read_all())

    summary = monitor.run_replay(
        cfg, registry, real, feature_table,
        start="2012-05-10 00:00", end="2012-05-16 23:00",
    )

    assert summary.ticks == 7 * 24
    expected_observed = len(
        feature_table[(feature_table["ts"] >= pd.Timestamp("2012-05-10 00:00"))
                      & (feature_table["ts"] <= pd.Timestamp("2012-05-16 23:00"))]
    )
    assert summary.observed == expected_observed
    assert summary.missing == summary.ticks - summary.observed

    preds = logging_setup.predictions_log(cfg).read_all()
    assert len(preds) == summary.observed
    for key in ("ts", "model_version", "y_hat", "actual", "abs_error", "baseline_last_week", "baseline_frozen"):
        assert key in preds[0]

    alerts = logging_setup.alerts_log(cfg).read_all()
    drift_events = [a for a in alerts if a["event"] == "drift_alert"]
    trigger_events = [a for a in alerts if a["event"] == "retrain_trigger"]
    assert len(drift_events) == summary.drift_alerts
    assert len(trigger_events) == summary.retrain_triggers
    assert summary.retrain_triggers >= 0

    events = logging_setup.events_log(cfg).read_all()[events_before:]
    decisions = [e for e in events if e["event"] in ("promotion", "rejection")]
    assert len(decisions) == summary.promotions + summary.rejections

    cm = summary.common_metrics
    assert cm["common_hours"] > 0
    for name in ("system", "last_week", "frozen_v1"):
        assert cm[name]["mae"] is not None and cm[name]["mae"] >= 0


def test_missing_ticks_have_no_prediction(real, feature_table, env):
    cfg, registry = env
    stamps = feature_table["ts"]
    jumps = stamps.diff()
    in_2012 = (jumps > pd.Timedelta(hours=1)) & (stamps >= pd.Timestamp("2012-03-01"))
    gap_row = int(jumps[in_2012].index[0])
    start = stamps.iloc[gap_row - 12]
    end = stamps.iloc[gap_row + 12]

    summary = monitor.run_replay(cfg, registry, real, feature_table, start=start, end=end)
    assert summary.missing >= 1

    missing_rows = summary.frame[~summary.frame["observed"]]
    assert len(missing_rows) == summary.missing
    assert missing_rows["y_hat"].isna().all()
    assert missing_rows["actual"].isna().all()
    assert missing_rows["model_version"].isna().all()

    preds = logging_setup.predictions_log(cfg).read_all()
    assert len(preds) == summary.observed


def test_injected_drift_alone_never_trains_or_promotes(real, feature_table, tmp_path):
    # error factor so high that the error monitor can never trigger: whatever happens
    # after the drift alert would have to come from drift alone
    cfg = replace(
        Config(project_root=tmp_path, data_root=DATA_ROOT),
        n_estimators=30, num_leaves=8, error_factor=999.0,
    )
    registry = Registry(cfg)
    trainer.promote_initial_model(cfg, registry, feature_table)
    events_before = len(logging_setup.events_log(cfg).read_all())

    mutated = real.copy()
    mask = (mutated["ts"] >= pd.Timestamp("2012-04-05 00:00")) & (
        mutated["ts"] <= pd.Timestamp("2012-04-15 23:00")
    )
    mutated.loc[mask, "temp"] = np.minimum(mutated.loc[mask, "temp"] + 0.5, 1.0)
    mutated.loc[mask, "hum"] = np.minimum(mutated.loc[mask, "hum"] + 0.4, 1.0)
    mutated_table = features.build_feature_table(mutated, cfg)

    summary = monitor.run_replay(
        cfg, registry, mutated, mutated_table,
        start="2012-04-01 00:00", end="2012-04-18 23:00",
    )

    assert summary.drift_alerts >= 1
    alerts = logging_setup.alerts_log(cfg).read_all()
    drift_alerts = [a for a in alerts if a["event"] == "drift_alert"]
    assert any(
        "temp" in a["features"] or "hum" in a["features"] for a in drift_alerts
    )

    assert summary.retrain_triggers == 0
    assert summary.promotions == 0 and summary.rejections == 0
    assert [a for a in alerts if a["event"] == "retrain_trigger"] == []
    assert registry.active_version == "v1"
    assert registry.versions() == ["v1"]
    new_events = logging_setup.events_log(cfg).read_all()[events_before:]
    assert new_events == []


def test_error_trigger_retrains_with_cooldown(real, feature_table, tmp_path):
    cfg = replace(
        Config(project_root=tmp_path, data_root=DATA_ROOT),
        n_estimators=30, num_leaves=8, error_factor=0.1,  # easily crossed on purpose
    )
    registry = Registry(cfg)
    trainer.promote_initial_model(cfg, registry, feature_table)
    events_before = len(logging_setup.events_log(cfg).read_all())

    summary = monitor.run_replay(
        cfg, registry, real, feature_table,
        start="2012-05-10 00:00", end="2012-05-17 23:00",
    )

    assert summary.retrain_triggers >= 1
    alerts = logging_setup.alerts_log(cfg).read_all()
    triggers = [pd.Timestamp(a["ts"]) for a in alerts if a["event"] == "retrain_trigger"]
    for earlier, later in zip(triggers, triggers[1:]):
        assert later - earlier >= pd.Timedelta(hours=cfg.retrain_cooldown_hours)

    events = logging_setup.events_log(cfg).read_all()[events_before:]
    decisions = [e for e in events if e["event"] in ("promotion", "rejection")]
    assert len(decisions) == summary.promotions + summary.rejections
    assert summary.promotions + summary.rejections >= 1
    for d in decisions:
        if d["event"] == "rejection":
            assert "candidate_mae" in d and "active_mae" in d


def test_replay_refuses_without_active_model(real, feature_table, tmp_path):
    cfg = replace(Config(project_root=tmp_path, data_root=DATA_ROOT), n_estimators=30)
    registry = Registry(cfg)
    with pytest.raises(monitor.MonitorError, match="no active model"):
        monitor.run_replay(cfg, registry, real, feature_table, start="2012-05-01 00:00", end="2012-05-02 00:00")


def test_live_promotion_switches_model_version_mid_replay(tmp_path):
    cfg = replace(
        Config(project_root=tmp_path, data_root=DATA_ROOT),
        n_estimators=60, num_leaves=8, validation_weeks=1,
    )
    table = make_synthetic_feature_table(cfg=cfg)
    frame = table[["ts", *schema.INPUT_COLUMNS, "cnt"]].copy()

    active = trainer.train_candidate(table, cfg, now_ts=table["ts"].iloc[1200], back_off_hours=0)
    registry = Registry(cfg)
    registry.promote(
        active.booster,
        trained_until=active.trained_until,
        mae_ref=active.mae_ref,
        params=active.params,
        gate={"promoted_on": "test"},
        reason="old regime",
    )
    events_before = len(logging_setup.events_log(cfg).read_all())

    summary = monitor.run_replay(
        cfg, registry, frame, table,
        start=table["ts"].iloc[1300], end=table["ts"].iloc[2200],
    )

    assert summary.ticks == 901
    assert summary.retrain_triggers >= 1
    assert summary.promotions == 1
    assert summary.versions_used == ["v1", "v2"]
    assert registry.active_version == "v2"
    assert registry.state["rollback_stack"] == ["v1"]

    versions = summary.frame["model_version"]
    assert set(versions.dropna()) == {"v1", "v2"}
    last_v1 = versions[versions == "v1"].index.max()
    first_v2 = versions[versions == "v2"].index.min()
    assert first_v2 == last_v1 + 1  # the switch is at the trigger hour, not before

    alerts = logging_setup.alerts_log(cfg).read_all()
    triggers = [pd.Timestamp(a["ts"]) for a in alerts if a["event"] == "retrain_trigger"]
    for earlier, later in zip(triggers, triggers[1:]):
        assert later - earlier >= pd.Timedelta(hours=cfg.retrain_cooldown_hours)

    events = logging_setup.events_log(cfg).read_all()[events_before:]
    assert [e["event"] for e in events].count("promotion") == 1
    assert [e["event"] for e in events].count("rejection") == summary.rejections

    cm = summary.common_metrics
    assert cm["system"]["mae"] < cm["frozen_v1"]["mae"]  # the promoted model helped
