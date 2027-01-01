"""Column contract for the raw file and for feature frames.

`casual` and `registered` sum to `cnt` in every row, so they are forbidden downstream:
ingest drops them and assert_feature_frame refuses them by name. Unknown columns are
refused too.
"""

from __future__ import annotations

import re

import pandas as pd

RAW_COLUMNS = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)

# Known at prediction time (before the hour starts).
INPUT_COLUMNS = (
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

TARGET_COLUMN = "cnt"

# Add up to the target: never a feature, never a training column.
FORBIDDEN_COLUMNS = ("casual", "registered")

# Used to build the timestamp and to order rows, never features.
INDEX_ONLY_COLUMNS = ("instant", "dteday")

INTEGER_COLUMNS = (
    "instant",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "casual",
    "registered",
    "cnt",
)

FLOAT_COLUMNS = ("temp", "atemp", "hum", "windspeed")


class SchemaError(ValueError):
    """The data does not match the contract."""


def validate_raw(df: pd.DataFrame) -> None:
    """Raise SchemaError if the raw hour.csv frame breaks the contract."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"raw data is missing columns: {missing}")
    unexpected = [c for c in df.columns if c not in RAW_COLUMNS]
    if unexpected:
        raise SchemaError(f"raw data has unexpected columns: {unexpected}")

    for col in INTEGER_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[col]):
            raise SchemaError(f"column {col!r} must be integer, got {df[col].dtype}")
    for col in FLOAT_COLUMNS:
        if not pd.api.types.is_float_dtype(df[col]):
            raise SchemaError(f"column {col!r} must be float, got {df[col].dtype}")

    if df["dteday"].isna().any():
        raise SchemaError("column 'dteday' has missing values")
    if not df["hr"].between(0, 23).all():
        raise SchemaError("column 'hr' has values outside 0..23")
    if (df["cnt"] < 0).any():
        raise SchemaError("column 'cnt' has negative values")
    if (df["casual"] < 0).any() or (df["registered"] < 0).any():
        raise SchemaError("'casual'/'registered' have negative values")
    if df["instant"].duplicated().any():
        raise SchemaError("column 'instant' has duplicates")


# Engineered features built from history strictly before the predicted hour.
# lag_<k>: target value k hours earlier.  roll_<w>_<stat>: stat over the observed
# values in the w hours before the hour (t-w ... t-1).  Missing observations -> NaN.
ENGINEERED_PATTERN = re.compile(r"^(lag_\d+|roll_\d+_(?:mean|max|min))$")


def is_engineered_column(name: str) -> bool:
    return bool(ENGINEERED_PATTERN.match(name))


def assert_feature_frame(columns) -> None:
    """Raise SchemaError unless `columns` are allowed model inputs (raw or engineered)."""
    cols = list(columns)
    forbidden = [c for c in cols if c in FORBIDDEN_COLUMNS or c == TARGET_COLUMN]
    if forbidden:
        raise SchemaError(f"feature frame contains forbidden columns: {forbidden}")
    index_only = [c for c in cols if c in INDEX_ONLY_COLUMNS]
    if index_only:
        raise SchemaError(f"feature frame contains index-only columns: {index_only}")
    unknown = [c for c in cols if c not in INPUT_COLUMNS and not is_engineered_column(c)]
    if unknown:
        raise SchemaError(f"feature frame contains unknown columns: {unknown}")
    missing = [c for c in INPUT_COLUMNS if c not in cols]
    if missing:
        raise SchemaError(f"feature frame is missing columns: {missing}")
