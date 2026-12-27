"""Leakage-aware feature engineering for one-hour-ahead demand."""
from pathlib import Path

import pandas as pd

TARGET = "cnt"
FEATURE_COLUMNS = [
    "hour", "dayofweek", "month", "season", "holiday", "workingday",
    "is_weekend", "yr", "lag_1", "lag_24", "lag_168",
    "rolling_mean_24", "rolling_mean_168",
]


def load_hourly_data(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"dteday", "hr", TARGET}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    date = pd.to_datetime(frame["dteday"], dayfirst=True, errors="raise")
    frame["timestamp"] = date + pd.to_timedelta(frame["hr"], unit="h")
    frame = frame.sort_values("timestamp")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Duplicate hourly timestamps found; inspect before modelling")
    frame = frame.set_index("timestamp")
    if frame[TARGET].isna().any() or (frame[TARGET] < 0).any():
        raise ValueError("Target contains missing or negative rental counts")
    return frame


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build features from information preceding each target hour.

    Calendar fields are known in advance. Demand lags and rolling means end
    at t-1, so the target count at t cannot enter its own feature vector.
    """
    data = frame.copy()
    idx = data.index
    data["hour"] = idx.hour
    data["dayofweek"] = idx.dayofweek
    data["month"] = idx.month
    data["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    for column in ["season", "holiday", "workingday", "yr"]:
        if column not in data.columns:
            data[column] = 0

    previous = data[TARGET].shift(1)
    data["lag_1"] = previous
    data["lag_24"] = data[TARGET].shift(24)
    data["lag_168"] = data[TARGET].shift(168)
    data["rolling_mean_24"] = previous.rolling(24, min_periods=24).mean()
    data["rolling_mean_168"] = previous.rolling(168, min_periods=168).mean()
    return data[FEATURE_COLUMNS + [TARGET]].dropna().copy()
