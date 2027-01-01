from __future__ import annotations

import math

import pandas as pd
import pytest

from bikecast import baselines, replay
from conftest import make_observed_frame


def _tick(frame, cfg, ts):
    stream = replay.ReplayStream(frame, cfg, start=ts, end=ts)
    return next(iter(stream))


def test_same_hour_last_week_uses_exact_timestamp(cfg):
    frame = make_observed_frame(hours=200)
    b = baselines.SameHourLastWeek(frame)

    tick = _tick(frame, cfg, "2012-01-08 12:00")  # hour 180
    # 168 hours earlier = hour 12 -> cnt = 112
    assert b.predict(tick) == pytest.approx(112.0)


def test_same_hour_last_week_is_nan_before_a_full_week(cfg):
    frame = make_observed_frame(hours=48)
    b = baselines.SameHourLastWeek(frame)
    tick = _tick(frame, cfg, "2012-01-01 20:00")  # hour 20, t-168h does not exist
    assert math.isnan(b.predict(tick))


def test_same_hour_last_week_is_nan_when_that_hour_is_missing(cfg):
    frame = make_observed_frame(hours=200, drop=(12,))
    b = baselines.SameHourLastWeek(frame)
    tick = _tick(frame, cfg, "2012-01-08 12:00")  # hour 180; hour 12 is missing
    assert math.isnan(b.predict(tick))


def test_same_hour_last_week_ignores_the_future(cfg):
    frame = make_observed_frame(hours=200)
    b = baselines.SameHourLastWeek(frame)
    tick = _tick(frame, cfg, "2012-01-08 12:00")

    mutated = frame.copy()
    mutated.loc[mutated["ts"] >= pd.Timestamp("2012-01-08 12:00"), "cnt"] = -999.0
    b2 = baselines.SameHourLastWeek(mutated)
    assert b2.predict(tick) == b.predict(tick)


def test_frozen_model_wraps_a_predict_function(cfg):
    frame = make_observed_frame(hours=48)
    # stub: persistence — the value one hour earlier
    frozen = baselines.FrozenModel(frame, cfg, predict_fn=lambda row: row["lag_1"])

    tick = _tick(frame, cfg, "2012-01-01 20:00")
    assert frozen.predict(tick) == pytest.approx(119.0)  # cnt at hour 19


def test_frozen_model_returns_nan_when_lag_missing(cfg):
    frame = make_observed_frame(hours=10)
    frozen = baselines.FrozenModel(frame, cfg, predict_fn=lambda row: row["lag_24"])
    tick = _tick(frame, cfg, "2012-01-01 05:00")
    assert math.isnan(frozen.predict(tick))


def test_predictors_on_a_missing_tick(cfg):
    frame = make_observed_frame(hours=200, drop=(180,))
    stream = replay.ReplayStream(frame, cfg, start="2012-01-08 12:00", end="2012-01-08 12:00")
    tick = next(iter(stream))
    assert not tick.observed
    assert math.isnan(baselines.SameHourLastWeek(frame).predict(tick))
    frozen = baselines.FrozenModel(frame, cfg, predict_fn=lambda row: 0.0)
    assert math.isnan(frozen.predict(tick))
