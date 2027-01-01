from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from bikecast import drift, schema
from bikecast.config import Config
from conftest import make_observed_frame


def test_psi_is_zero_for_identical_samples():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    assert drift.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_is_large_for_a_clear_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=2000)
    cur = rng.normal(loc=2.0, size=2000)
    assert drift.psi(ref, cur) > 0.2
    near = rng.normal(loc=0.01, size=2000)
    assert drift.psi(ref, near) < 0.2


def test_psi_handles_constant_reference():
    ref = np.full(200, 0.4)
    assert drift.psi(ref, np.full(50, 0.4)) == pytest.approx(0.0)
    assert drift.psi(ref, np.full(50, 0.9)) > 0.2


def test_psi_empty_or_nan_is_nan():
    assert math.isnan(drift.psi([], [1.0, 2.0]))
    assert math.isnan(drift.psi([1.0, 2.0], [float("nan")]))


def _inputs_from(frame, idx, **override):
    row = frame.iloc[idx][list(schema.INPUT_COLUMNS)].to_dict()
    row.update(override)
    return row


def test_drift_monitor_quiet_when_inputs_match_reference():
    cfg = Config()
    ref = make_observed_frame(hours=400, start="2011-12-01 00:00")
    mon = drift.DriftMonitor(cfg, ref)
    ts = pd.Timestamp("2012-01-01 00:00")
    for i in range(30):
        rec = mon.observe(ts + pd.Timedelta(hours=i), _inputs_from(ref, 300 + i))
        assert rec is None


def test_drift_monitor_alerts_on_shift_and_respects_cooldown():
    cfg = Config()
    ref = make_observed_frame(hours=400, start="2011-12-01 00:00")
    mon = drift.DriftMonitor(cfg, ref)
    ts = pd.Timestamp("2012-01-01 00:00")

    for i in range(20):
        assert mon.observe(ts + pd.Timedelta(hours=i), _inputs_from(ref, 300 + i)) is None

    # shift temperature and humidity for the next hours
    alerts = []
    for i in range(20, 43):  # 23 hours of shifted inputs: one alert, not 23
        rec = mon.observe(ts + pd.Timedelta(hours=i), _inputs_from(ref, 300 + i, temp=0.9, hum=1.0))
        if rec is not None:
            alerts.append(rec)

    assert len(alerts) == 1  # cooldown blocks repeats for the same features
    alert = alerts[0]
    assert alert["event"] == "drift_alert"
    assert "temp" in alert["features"] and "hum" in alert["features"]
    assert alert["window_observed"] == 21  # hours 0..20 observed so far

    # after the cooldown a continuing shift alerts again
    later = []
    for i in range(43, 43 + cfg.drift_alert_cooldown_hours):
        rec = mon.observe(ts + pd.Timedelta(hours=i), _inputs_from(ref, 300 + i, temp=0.9, hum=1.0))
        if rec is not None:
            later.append(rec)
    assert len(later) == 1
    assert pd.Timestamp(later[0]["ts"]) - pd.Timestamp(alerts[0]["ts"]) == pd.Timedelta(
        hours=cfg.drift_alert_cooldown_hours
    )


def test_drift_monitor_needs_enough_hours_before_alerting():
    cfg = Config()
    ref = make_observed_frame(hours=400, start="2011-12-01 00:00")
    mon = drift.DriftMonitor(cfg, ref)
    ts = pd.Timestamp("2012-01-01 00:00")
    for i in range(cfg.drift_min_observed - 1):
        assert mon.observe(ts + pd.Timedelta(hours=i), _inputs_from(ref, 0, temp=1.0)) is None
    rec = mon.observe(ts + pd.Timedelta(hours=cfg.drift_min_observed - 1), _inputs_from(ref, 0, temp=1.0))
    assert rec is not None
