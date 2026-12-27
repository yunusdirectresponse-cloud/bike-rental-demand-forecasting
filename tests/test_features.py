import pandas as pd
from src.features import FEATURE_COLUMNS, make_features


def test_lags_and_rolling_windows_use_only_previous_values():
    index = pd.date_range("2020-01-01", periods=200, freq="h")
    frame = pd.DataFrame({"cnt": range(200), "season": 1}, index=index)
    row = make_features(frame).iloc[0]
    assert row["lag_1"] == 167
    assert row["lag_24"] == 144
    assert row["lag_168"] == 0
    assert row["rolling_mean_24"] == sum(range(144, 168)) / 24
    assert row["rolling_mean_168"] == sum(range(168)) / 168


def test_target_and_leakage_columns_are_not_predictors():
    assert "cnt" not in FEATURE_COLUMNS
    assert "casual" not in FEATURE_COLUMNS
    assert "registered" not in FEATURE_COLUMNS
