from __future__ import annotations

import math

import pandas as pd
import pytest

from bikecast import backtest, baselines
from conftest import make_observed_frame


def _last_week_only(frame, cfg, start, end):
    return backtest.run_backtest(frame, cfg, [baselines.SameHourLastWeek(frame)], start=start, end=end)


def test_backtest_scores_known_series(cfg):
    frame = make_observed_frame(hours=240)
    start, end = frame["ts"].iloc[170], frame["ts"].iloc[239]
    result = _last_week_only(frame, cfg, start, end)

    assert len(result.frame) == 70
    assert result.frame["observed"].all()
    assert result.coverage() == {"last_week": 70}
    m = result.metrics()
    assert m["last_week"]["n"] == 70
    # actual = 100 + i, prediction = 100 + (i - 168), so the error is exactly 168
    assert m["last_week"]["mae"] == pytest.approx(168.0)
    assert m["last_week"]["rmse"] == pytest.approx(168.0)
    assert m["last_week"]["bias"] == pytest.approx(-168.0)  # under-predicts by 168


def test_backtest_missing_ticks_are_not_scored(cfg):
    frame = make_observed_frame(hours=240, drop=(180, 181, 182))
    t0 = pd.Timestamp("2012-01-01 00:00")
    start, end = t0 + pd.Timedelta(hours=170), t0 + pd.Timedelta(hours=239)
    result = _last_week_only(frame, cfg, start, end)

    assert len(result.frame) == 70  # the clock still has 70 ticks
    missing = result.frame[~result.frame["observed"]]
    assert len(missing) == 3
    assert missing["actual"].isna().all()
    assert missing["pred_last_week"].isna().all()

    common = result.common()
    assert len(common) == 67
    m = result.metrics()
    assert m["last_week"]["n"] == 67
    assert m["last_week"]["mae"] == pytest.approx(168.0)


def test_hour_whose_baseline_source_is_missing_drops_from_common_only(cfg):
    frame = make_observed_frame(hours=240, drop=(12, 200))
    t0 = pd.Timestamp("2012-01-01 00:00")
    start, end = t0 + pd.Timedelta(hours=170), t0 + pd.Timedelta(hours=239)
    result = _last_week_only(frame, cfg, start, end)

    obs = result.observed()
    assert len(obs) == 69  # hour 200 is missing
    # hour 180's "same hour last week" is hour 12, which is missing
    at180 = result.frame.loc[result.frame["ts"] == t0 + pd.Timedelta(hours=180)].iloc[0]
    assert math.isnan(at180["pred_last_week"])
    assert len(result.common()) == 68
    assert result.metrics()["last_week"]["n"] == 68
    assert result.metrics(on="observed")["last_week"]["n"] == 68  # NaN pairs ignored


def test_common_set_is_fair_when_predictors_cover_differently(cfg):
    frame = make_observed_frame(hours=240)
    start, end = frame["ts"].iloc[170], frame["ts"].iloc[239]

    def picky(row):
        return float("nan") if int(row["hr"]) == 3 else 0.0

    predictors = [baselines.SameHourLastWeek(frame), baselines.FrozenModel(frame, cfg, picky, name="picky")]
    result = backtest.run_backtest(frame, cfg, predictors, start=start, end=end)

    assert len(result.observed()) == 70
    assert result.coverage() == {"last_week": 70, "picky": 67}
    assert len(result.common()) == 67

    common_m = result.metrics(on="common")
    assert common_m["last_week"]["n"] == 67
    assert common_m["picky"]["n"] == 67

    observed_m = result.metrics(on="observed")
    assert observed_m["last_week"]["n"] == 70
    assert observed_m["picky"]["n"] == 67


def test_gaps_across_a_year_boundary_do_not_break_the_replay(cfg):
    # 2011-12-20 00:00 + 45 days: one 1-hour gap, one 36-hour gap,
    # the hour before new year, and one missing hour inside the replay window
    drop = (100, *range(200, 236), 287, 300)
    frame = make_observed_frame(hours=1080, start="2011-12-20 00:00", drop=drop)

    result = _last_week_only(frame, cfg, "2012-01-01 00:00", "2012-01-10 23:00")

    assert len(result.frame) == 240
    assert result.frame["ts"].is_monotonic_increasing
    assert (~result.frame["observed"]).sum() == 1
    assert (~result.frame["observed"]).idxmax() == 12  # hour 300 = 2012-01-01 12:00
    assert result.frame.loc[12, "ts"] == pd.Timestamp("2012-01-01 12:00")
    assert result.frame["actual"].isna().sum() == 1

    obs = result.observed()
    assert len(obs) == 239
    # 36 hours whose "last week" hour falls in the 36-hour gap (200..235),
    # plus hour 455 whose source is 287, plus hour 468 whose source is the
    # missing hour 300 inside the window
    assert result.coverage()["last_week"] == 201
    assert len(result.common()) == 201
    m = result.metrics()
    assert m["last_week"]["n"] == 201
    assert m["last_week"]["mae"] > 0


def test_backtest_on_real_window(real, cfg):
    frozen = baselines.FrozenModel(real, cfg, predict_fn=lambda row: row["lag_1"], name="persistence")
    result = backtest.run_backtest(
        real,
        cfg,
        [baselines.SameHourLastWeek(real), frozen],
        start="2012-01-15 00:00",
        end="2012-01-21 23:00",
    )
    assert len(result.frame) == 7 * 24
    assert result.metrics()["last_week"]["n"] > 100
    assert result.metrics()["persistence"]["n"] > 100
    m = result.metrics(on="observed")
    assert m["last_week"]["mae"] > 0
    assert m["persistence"]["mae"] > 0


def test_duplicate_predictor_names_refused(cfg):
    frame = make_observed_frame(hours=200)
    p = baselines.SameHourLastWeek(frame)
    with pytest.raises(ValueError, match="unique"):
        backtest.run_backtest(frame, cfg, [p, p])


def test_unknown_metric_set_refused(cfg):
    frame = make_observed_frame(hours=240)
    result = _last_week_only(frame, cfg, frame["ts"].iloc[170], frame["ts"].iloc[239])
    with pytest.raises(ValueError, match="unknown set"):
        result.metrics(on="everything")
