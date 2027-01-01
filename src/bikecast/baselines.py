"""The two comparison baselines: the target 168 h earlier, and a never-retrained model."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import features
from .config import Config

WEEK_HOURS = 168


class SameHourLastWeek:
    name = "last_week"

    def __init__(self, frame: pd.DataFrame, lag_hours: int = WEEK_HOURS):
        if "ts" not in frame.columns or "cnt" not in frame.columns:
            raise ValueError("SameHourLastWeek needs the observed frame with ts and cnt")
        self._ts = frame["ts"].to_numpy(dtype="datetime64[ns]")
        self._cnt = frame["cnt"].to_numpy(dtype="float64")
        self._lag = int(lag_hours)

    def predict(self, tick) -> float:
        if not tick.observed:
            return float("nan")
        tns = np.datetime64(pd.Timestamp(tick.ts).to_datetime64(), "ns")
        target = tns - np.timedelta64(self._lag, "h")
        prefix = int(np.searchsorted(self._ts, tns, side="left"))
        if prefix == 0:
            return float("nan")
        window = self._ts[:prefix]
        pos = int(np.searchsorted(window, target))
        if pos < prefix and window[pos] == target:
            return float(self._cnt[pos])
        return float("nan")


class FrozenModel:
    """A model that is never retrained, as a predict callable over the feature row."""

    name = "frozen"

    def __init__(
        self,
        frame: pd.DataFrame,
        cfg: Config,
        predict_fn: Callable[[dict], float],
        name: str = "frozen",
    ):
        self._builder = features.FeatureBuilder(frame, cfg)
        self._predict_fn = predict_fn
        self.name = name

    def predict(self, tick) -> float:
        if not tick.observed:
            return float("nan")
        row = self._builder.at(tick.inputs, tick.ts)
        value = float(self._predict_fn(row))
        return value
