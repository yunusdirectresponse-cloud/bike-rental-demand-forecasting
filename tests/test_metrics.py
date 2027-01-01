from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from bikecast import metrics


def test_mae_rmse_bias_hand_computed():
    y = [1.0, 2.0, 3.0, 4.0]
    p = [2.0, 2.0, 4.0, 4.0]
    assert metrics.mae(y, p) == pytest.approx(0.5)
    assert metrics.rmse(y, p) == pytest.approx(math.sqrt(0.5))
    assert metrics.bias(y, p) == pytest.approx(0.5)  # over-predicts on average


def test_nan_pairs_are_ignored():
    y = [1.0, 2.0, float("nan"), 4.0]
    p = [2.0, float("nan"), 3.0, 4.0]
    assert metrics.mae(y, p) == pytest.approx(0.5)
    assert metrics.summarize(y, p)["n"] == 2


def test_shape_mismatch_raises():
    with pytest.raises(metrics.MetricError, match="shape"):
        metrics.mae([1.0, 2.0], [1.0])


def test_no_valid_pairs_raises():
    with pytest.raises(metrics.MetricError, match="no valid"):
        metrics.mae([float("nan")], [1.0])


def test_summarize_fields():
    out = metrics.summarize([10.0, 20.0, 30.0], [12.0, 18.0, 30.0])
    assert out["n"] == 3
    assert out["mae"] == pytest.approx((2 + 2 + 0) / 3)
    assert out["rmse"] == pytest.approx(math.sqrt((4 + 4 + 0) / 3))
    assert out["bias"] == pytest.approx(0.0)


def test_rolling_mae_hand_computed():
    ts = pd.date_range("2012-01-01 00:00", periods=30, freq="h")
    errors = np.arange(1.0, 31.0)  # errors[i] = i + 1

    out = metrics.rolling_mae(ts, errors, window_hours=24, min_observed=12)

    assert math.isnan(out.iloc[10])  # only 11 observations in the window
    assert out.iloc[11] == pytest.approx((1 + 12) / 2)  # mean of errors 1..12
    assert out.iloc[29] == pytest.approx((7 + 30) / 2)  # hours 6..29 -> errors 7..30
    assert len(out) == 30


def test_rolling_mae_counts_gaps_as_time_not_values():
    ts = pd.date_range("2012-01-01 00:00", periods=30, freq="h")
    keep = [i for i in range(30) if i not in (6, 7, 8, 9)]
    ts_obs = ts[keep]
    errors = np.array([i + 1.0 for i in keep])

    out = metrics.rolling_mae(ts_obs, errors, window_hours=24, min_observed=12)

    at12 = out.loc[pd.Timestamp("2012-01-01 12:00")]
    assert math.isnan(at12)  # 9 observed in the window, below the minimum

    at15 = out.loc[pd.Timestamp("2012-01-01 15:00")]
    expected = (sum(range(1, 7)) + sum(range(11, 17))) / 12  # errors for hours 0..5 and 10..15
    assert at15 == pytest.approx(expected)
    assert len(out) == len(ts_obs)


def test_rolling_mae_all_missing_gives_nan():
    ts = pd.date_range("2012-01-01 00:00", periods=5, freq="h")
    out = metrics.rolling_mae(ts, [float("nan")] * 5, window_hours=24, min_observed=1)
    assert out.isna().all()


def test_rolling_mae_rejects_bad_order_and_duplicates():
    ts = pd.date_range("2012-01-01 00:00", periods=3, freq="h")
    with pytest.raises(metrics.MetricError, match="sorted"):
        metrics.rolling_mae(ts[::-1], [1.0, 2.0, 3.0])
    dup = pd.DatetimeIndex([ts[0], ts[0], ts[1]])
    with pytest.raises(metrics.MetricError, match="duplicates"):
        metrics.rolling_mae(dup, [1.0, 2.0, 3.0])
