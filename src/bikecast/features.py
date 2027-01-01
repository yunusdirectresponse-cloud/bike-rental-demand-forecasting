"""Feature building from history strictly before the target hour.

Given the observed frame and an hour t, it looks only at rows with ts < t. All lags and
rolling windows are read off that prefix, which is what the leakage tests check.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import schema
from .config import Config


class FeatureError(RuntimeError):
    """The feature row could not be built from what was given."""


def feature_columns(cfg: Config) -> list[str]:
    cols = list(schema.INPUT_COLUMNS)
    cols += [f"lag_{k}" for k in cfg.lags]
    for w in cfg.rolling_windows:
        cols += [f"roll_{w}_mean", f"roll_{w}_max", f"roll_{w}_min"]
    return cols


class FeatureBuilder:
    """Reads the observed frame; every lookup for hour t is restricted to rows < t."""

    def __init__(self, frame: pd.DataFrame, cfg: Config):
        missing = [c for c in ("ts", "cnt") if c not in frame.columns]
        if missing:
            raise FeatureError(f"observed frame is missing columns: {missing}")
        if "observed" in frame.columns and not bool(frame["observed"].all()):
            raise FeatureError("observed frame must not contain missing rows")
        if frame["ts"].duplicated().any():
            raise FeatureError("observed frame has duplicate timestamps")
        if not frame["ts"].is_monotonic_increasing:
            raise FeatureError("observed frame must be sorted by ts")
        self._ts = frame["ts"].to_numpy(dtype="datetime64[ns]")
        self._cnt = frame["cnt"].to_numpy(dtype="float64")
        self._cfg = cfg

    # -- prefix: number of history rows strictly before t -----------------------------
    def _prefix(self, tns: np.datetime64) -> int:
        return int(np.searchsorted(self._ts, tns, side="left"))

    def _lag(self, prefix: int, tns: np.datetime64, hours: int) -> float:
        target = tns - np.timedelta64(int(hours), "h")
        if prefix == 0:
            return float("nan")
        window_ts = self._ts[:prefix]
        pos = int(np.searchsorted(window_ts, target))
        if pos < prefix and window_ts[pos] == target:
            return float(self._cnt[pos])
        return float("nan")

    def _window(self, prefix: int, tns: np.datetime64, hours: int) -> tuple[float, float, float]:
        if prefix == 0:
            return (float("nan"),) * 3
        lo = tns - np.timedelta64(int(hours), "h")
        window_ts = self._ts[:prefix]
        left = int(np.searchsorted(window_ts, lo, side="left"))
        right = prefix  # prefix excludes every row at or after t
        if right <= left:
            return (float("nan"),) * 3
        vals = self._cnt[left:right]
        return (float(vals.mean()), float(vals.max()), float(vals.min()))

    def at(self, inputs: Mapping[str, Any], ts) -> dict[str, float]:
        """Feature row for hour `ts` from the inputs at `ts` and history strictly before it."""
        tns = np.datetime64(pd.Timestamp(ts).to_datetime64(), "ns")
        prefix = self._prefix(tns)

        row: dict[str, float] = {}
        for col in schema.INPUT_COLUMNS:
            if col not in inputs:
                raise FeatureError(f"input {col!r} missing for {ts}")
            value = inputs[col]
            row[col] = float(value) if value is not None else float("nan")

        for k in self._cfg.lags:
            row[f"lag_{k}"] = self._lag(prefix, tns, k)
        for w in self._cfg.rolling_windows:
            mean, mx, mn = self._window(prefix, tns, w)
            row[f"roll_{w}_mean"] = mean
            row[f"roll_{w}_max"] = mx
            row[f"roll_{w}_min"] = mn
        return row


def build_feature_table(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Features for every observed row, each from the rows strictly before it.

    Returns ts, the feature columns, then cnt as the target (for training only).
    """
    if "ts" not in frame.columns:
        raise FeatureError("frame has no 'ts' column")
    builder = FeatureBuilder(frame, cfg)
    records: list[dict[str, Any]] = []
    cols = feature_columns(cfg)
    inputs_iter = frame[list(schema.INPUT_COLUMNS)].to_dict("records")
    for i in range(len(frame)):
        ts = frame["ts"].iloc[i]
        row = builder.at(inputs_iter[i], ts)
        records.append(row)
    out = pd.DataFrame(records, columns=cols)
    out.insert(0, "ts", frame["ts"].to_numpy())
    out[schema.TARGET_COLUMN] = frame["cnt"].to_numpy(dtype="float64")
    schema.assert_feature_frame([c for c in out.columns if c not in ("ts", schema.TARGET_COLUMN)])
    return out
