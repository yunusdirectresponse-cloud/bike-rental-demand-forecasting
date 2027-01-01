"""Backtest helpers: replay a window and score predictors on the hours they share.

A predictor is anything with a `name` and a `predict(tick)` method. The result frame has
one row per clock tick; `common()` keeps the observed hours where the actual and every
predictor are present, and that is the comparison set used everywhere else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from . import metrics, replay
from .config import Config


@dataclass
class BacktestResult:
    frame: pd.DataFrame  # ts, observed, actual, pred_<name> ...
    predictors: tuple[str, ...]

    @property
    def pred_columns(self) -> list[str]:
        return [f"pred_{n}" for n in self.predictors]

    def observed(self) -> pd.DataFrame:
        """Observed ticks only (actual present, predictors may be NaN)."""
        return self.frame[self.frame["observed"]].reset_index(drop=True)

    def common(self) -> pd.DataFrame:
        """Observed hours where actual and every predictor are present."""
        mask = self.frame["observed"] & self.frame["actual"].notna()
        for col in self.pred_columns:
            mask &= self.frame[col].notna()
        return self.frame[mask].reset_index(drop=True)

    def metrics(self, on: str = "common") -> dict[str, dict]:
        if on == "common":
            frame = self.common()
        elif on == "observed":
            frame = self.observed()
        else:
            raise ValueError(f"unknown set {on!r}")
        out: dict[str, dict] = {}
        for name in self.predictors:
            col = f"pred_{name}"
            sub = frame[["actual", col]].dropna()
            if sub.empty:
                out[name] = {"n": 0, "mae": None, "rmse": None, "bias": None}
            else:
                out[name] = metrics.summarize(sub["actual"], sub[col])
        return out

    def coverage(self) -> dict[str, int]:
        """Observed hours each predictor produced a value for."""
        obs = self.observed()
        return {n: int(obs[f"pred_{n}"].notna().sum()) for n in self.predictors}


def run_backtest(
    frame: pd.DataFrame,
    cfg: Config,
    predictors: Sequence,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> BacktestResult:
    names = [p.name for p in predictors]
    if len(set(names)) != len(names):
        raise ValueError(f"predictor names must be unique: {names}")
    if not names:
        raise ValueError("at least one predictor is required")

    stream = replay.ReplayStream(frame, cfg, start=start, end=end)
    rows = []
    for tick in stream:
        rec: dict = {"ts": tick.ts, "observed": tick.observed}
        rec["actual"] = tick.actual if tick.observed else np.nan
        for p, name in zip(predictors, names):
            try:
                value = float(p.predict(tick))
            except Exception:
                raise
            rec[f"pred_{name}"] = value if tick.observed else np.nan
        rows.append(rec)

    columns = ["ts", "observed", "actual", *[f"pred_{n}" for n in names]]
    out = pd.DataFrame(rows, columns=columns)
    return BacktestResult(out, tuple(names))
