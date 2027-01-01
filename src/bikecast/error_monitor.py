"""Rolling error of the active model. The only thing that can trigger a retrain."""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .config import Config


class ErrorMonitor:
    """Trailing MAE of the active model over observed hours of a clock window."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._buffer: deque[tuple[pd.Timestamp, float]] = deque()

    def clear(self) -> None:
        """Drop the buffer (called when a new model becomes active)."""
        self._buffer.clear()

    def observe(self, ts, abs_error: float) -> None:
        stamp = pd.Timestamp(ts)
        if abs_error is not None and np.isfinite(abs_error):
            self._buffer.append((stamp, float(abs_error)))
        horizon = stamp - pd.Timedelta(hours=self.cfg.error_window_hours - 1)
        while self._buffer and self._buffer[0][0] < horizon:
            self._buffer.popleft()

    @property
    def count(self) -> int:
        return len(self._buffer)

    @property
    def window_mae(self) -> float | None:
        if not self._buffer:
            return None
        return float(np.mean([e for _, e in self._buffer]))

    def trigger(self, mae_ref: float) -> bool:
        """True when the window has enough observed hours and MAE is over the factor."""
        if len(self._buffer) < self.cfg.error_min_observed or self.window_mae is None:
            return False
        return self.window_mae > self.cfg.error_factor * float(mae_ref)


def cooldown_passed(cfg: Config, ts, last_attempt_ts) -> bool:
    if last_attempt_ts is None:
        return True
    return pd.Timestamp(ts) - pd.Timestamp(last_attempt_ts) >= pd.Timedelta(
        hours=cfg.retrain_cooldown_hours
    )
