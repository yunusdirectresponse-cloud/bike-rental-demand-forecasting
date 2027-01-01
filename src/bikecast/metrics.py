"""MAE, RMSE, bias and a trailing-window MAE over observed hours. Missing targets are skipped."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MetricError(ValueError):
    """The inputs cannot produce a metric."""


def _paired(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true, dtype="float64")
    b = np.asarray(y_pred, dtype="float64")
    if a.shape != b.shape:
        raise MetricError(f"shape mismatch: {a.shape} vs {b.shape}")
    mask = ~(np.isnan(a) | np.isnan(b))
    return a[mask], b[mask]


def mae(y_true, y_pred) -> float:
    a, b = _paired(y_true, y_pred)
    if len(a) == 0:
        raise MetricError("no valid (actual, prediction) pairs")
    return float(np.mean(np.abs(a - b)))


def rmse(y_true, y_pred) -> float:
    a, b = _paired(y_true, y_pred)
    if len(a) == 0:
        raise MetricError("no valid (actual, prediction) pairs")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def bias(y_true, y_pred) -> float:
    """Mean prediction error: positive means the model over-predicts."""
    a, b = _paired(y_true, y_pred)
    if len(a) == 0:
        raise MetricError("no valid (actual, prediction) pairs")
    return float(np.mean(b - a))


def summarize(y_true, y_pred) -> dict[str, float]:
    a, _ = _paired(y_true, y_pred)
    return {
        "n": int(len(a)),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "bias": bias(y_true, y_pred),
    }


def rolling_mae(
    ts,
    abs_error,
    window_hours: int = 24,
    min_observed: int = 12,
) -> pd.Series:
    """Trailing window_hours MAE at each timestamp, over observed errors only.

    Rows without an error are simply absent from the input; the window is measured on
    the clock, so gaps count as elapsed time but never enter the average. Result is NaN
    where fewer than min_observed errors fall in the window.
    """
    index = pd.DatetimeIndex(ts)
    if index.has_duplicates:
        raise MetricError("timestamps have duplicates")
    if not index.is_monotonic_increasing:
        raise MetricError("timestamps must be sorted")
    s = pd.Series(np.asarray(abs_error, dtype="float64"), index=index)
    s = s.dropna()
    if s.empty:
        return pd.Series(np.nan, index=index, dtype="float64")
    rolled = s.rolling(f"{int(window_hours)}h", min_periods=int(min_observed)).mean()
    return rolled.reindex(index)
