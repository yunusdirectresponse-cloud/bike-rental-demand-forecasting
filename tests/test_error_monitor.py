from __future__ import annotations

import pandas as pd
import pytest

from bikecast import error_monitor
from bikecast.config import Config


def test_no_trigger_below_min_observed():
    cfg = Config()
    mon = error_monitor.ErrorMonitor(cfg)
    ts = pd.Timestamp("2012-01-01 00:00")
    for i in range(cfg.error_min_observed - 1):
        mon.observe(ts + pd.Timedelta(hours=i), 100.0)
    assert mon.count == cfg.error_min_observed - 1
    assert not mon.trigger(mae_ref=10.0)


def test_trigger_when_window_mae_crosses_factor():
    cfg = Config()
    mon = error_monitor.ErrorMonitor(cfg)
    ts = pd.Timestamp("2012-01-01 00:00")
    for i in range(cfg.error_min_observed):
        mon.observe(ts + pd.Timedelta(hours=i), 20.0)
    assert mon.window_mae == pytest.approx(20.0)
    assert mon.trigger(mae_ref=10.0)  # 20 > 1.5 * 10
    assert not mon.trigger(mae_ref=14.0)  # 20 < 1.5 * 14


def test_window_is_trailing_24_hours():
    cfg = Config()
    mon = error_monitor.ErrorMonitor(cfg)
    ts = pd.Timestamp("2012-01-01 00:00")
    for i in range(24):
        mon.observe(ts + pd.Timedelta(hours=i), 5.0)
    assert mon.count == 24
    mon.observe(ts + pd.Timedelta(hours=24), 5.0)
    assert mon.count == cfg.error_window_hours  # oldest dropped
    mon.observe(ts + pd.Timedelta(hours=40), 5.0)
    assert mon.count == 9  # hours 17..24 are still inside the last 24 h, plus hour 40
    mon.observe(ts + pd.Timedelta(hours=64), 5.0)
    assert mon.count == 1  # everything older than 24 h is gone


def test_clear_and_nan_errors():
    cfg = Config()
    mon = error_monitor.ErrorMonitor(cfg)
    mon.observe(pd.Timestamp("2012-01-01 00:00"), float("nan"))
    assert mon.count == 0
    for i in range(14):
        mon.observe(pd.Timestamp("2012-01-01 00:00") + pd.Timedelta(hours=i), 1.0)
    assert mon.count == 14
    mon.clear()
    assert mon.count == 0 and mon.window_mae is None


def test_cooldown_passed():
    cfg = Config()
    t0 = pd.Timestamp("2012-03-01 00:00")
    assert error_monitor.cooldown_passed(cfg, t0, None)
    assert not error_monitor.cooldown_passed(cfg, t0 + pd.Timedelta(hours=47), t0)
    assert error_monitor.cooldown_passed(cfg, t0 + pd.Timedelta(hours=48), t0)
