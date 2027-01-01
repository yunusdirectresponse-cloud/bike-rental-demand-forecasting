"""Input drift monitor for the weather columns. Writes alerts, nothing else.

For each column it compares the mean of the last 24 h with the daily means of the previous
28 days and alerts at |z| >= 3. Raw PSI on a 24 h window against a longer reference was
tried first and fires almost every day for temperature, because one day of a seasonal
series is always a narrow slice of a wider distribution. psi() is kept below for callers
that want to compare two whole distributions.

Nothing here imports the trainer, the gate or the registry.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from .config import Config

EPS = 1e-6

# Weather inputs are the ones that can genuinely drift hour to hour. Calendar
# inputs (hr, weekday, mnth, yr) are deterministic clock fields: a partial window
# makes them look shifted, which is noise, not drift.
DRIFT_COLUMNS = ("weathersit", "temp", "atemp", "hum", "windspeed")


def psi(reference, current, bins: int = 10, eps: float = EPS) -> float:
    """Population stability index between two samples of the same distribution.

    Bins are reference quantiles; values outside the reference range fall in the
    outer bins. Returns 0 for identical samples, NaN for an empty sample.
    """
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")

    lo, hi = float(ref.min()), float(ref.max())
    if lo == hi:
        inside = float(np.mean(cur == lo))
        p = np.array([1.0, 0.0])
        q = np.array([inside, 1.0 - inside])
    else:
        levels = np.linspace(0.0, 1.0, int(bins) + 1)[1:-1]
        cuts = np.unique(np.quantile(ref, levels))
        n_bins = len(cuts) + 1
        p = np.bincount(np.searchsorted(cuts, ref, side="left"), minlength=n_bins) / len(ref)
        q = np.bincount(np.searchsorted(cuts, cur, side="left"), minlength=n_bins) / len(cur)
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


class DriftMonitor:
    """Level-shift drift monitor per weather input; emits alert records, nothing else.

    Baseline: the daily means of the last drift_reference_days days, seeded from the
    tail of the training window and rolled forward one day at a time as the stream
    advances. Current value: the mean of the last drift_window_hours observations.
    """

    def __init__(self, cfg: Config, reference_frame: pd.DataFrame):
        self.cfg = cfg
        self.columns = list(DRIFT_COLUMNS)
        missing = [c for c in self.columns if c not in reference_frame.columns]
        if missing:
            raise ValueError(f"reference frame is missing input columns: {missing}")
        if "ts" not in reference_frame.columns:
            raise ValueError("reference frame needs a 'ts' column")

        self._buffer: deque[tuple[pd.Timestamp, np.ndarray]] = deque()
        self._day_means: deque[tuple[object, np.ndarray]] = deque()
        self._last_alert: dict[str, pd.Timestamp] = {}

        if len(reference_frame) > 0:
            frame = reference_frame.sort_values("ts")
            by_day: dict = {}
            for row in frame.itertuples(index=False):
                stamp = pd.Timestamp(row.ts)
                vec = np.array([float(getattr(row, c)) for c in self.columns], dtype="float64")
                by_day.setdefault(stamp.date(), []).append(vec)
            for day, vecs in sorted(by_day.items()):
                if len(vecs) >= cfg.drift_min_observed:
                    self._day_means.append((day, np.vstack(vecs).mean(axis=0)))
            while len(self._day_means) > cfg.drift_reference_days:
                self._day_means.popleft()

    def _finalize_completed_days(self, today) -> None:
        known = {day for day, _ in self._day_means}
        by_day: dict = {}
        for stamp, vec in self._buffer:
            day = stamp.date()
            if day < today and day not in known:
                by_day.setdefault(day, []).append(vec)
        for day in sorted(by_day):
            vecs = by_day[day]
            if len(vecs) >= self.cfg.drift_min_observed:
                self._day_means.append((day, np.vstack(vecs).mean(axis=0)))
        while len(self._day_means) > self.cfg.drift_reference_days:
            self._day_means.popleft()

    def observe(self, ts, inputs: dict) -> dict | None:
        """Add one observed hour; return an alert record when a feature shifts."""
        stamp = pd.Timestamp(ts)
        vec = np.array([float(inputs[c]) for c in self.columns], dtype="float64")
        self._buffer.append((stamp, vec))

        keep_from = stamp.normalize() - pd.Timedelta(days=1)
        while self._buffer and self._buffer[0][0] < keep_from:
            self._buffer.popleft()
        self._finalize_completed_days(stamp.date())

        cur_start = stamp - pd.Timedelta(hours=self.cfg.drift_window_hours - 1)
        cur_rows = [v for s, v in self._buffer if s >= cur_start]
        if len(cur_rows) < self.cfg.drift_min_observed:
            return None
        if len(self._day_means) < max(self.cfg.drift_min_reference_days, 2):
            return None

        reference = np.vstack([mean for _, mean in self._day_means])
        cur_mean = np.vstack(cur_rows).mean(axis=0)
        breaches: dict[str, dict] = {}
        for j, col in enumerate(self.columns):
            ref_vals = reference[:, j]
            mu = float(ref_vals.mean())
            sd = float(ref_vals.std(ddof=1)) if len(ref_vals) > 1 else 0.0
            cur_v = float(cur_mean[j])
            if sd <= 1e-9:
                # a flat reference: no spread to standardise by
                if abs(cur_v - mu) <= 1e-9:
                    continue
                breaches[col] = {
                    "z": None,
                    "note": "reference has no spread; value differs from its constant mean",
                    "current_mean": round(cur_v, 4),
                    "reference_mean": round(mu, 4),
                    "reference_std": 0.0,
                }
                continue
            z = (cur_v - mu) / sd
            if abs(z) >= self.cfg.drift_z_threshold:
                breaches[col] = {
                    "z": round(float(z), 2),
                    "current_mean": round(cur_v, 4),
                    "reference_mean": round(mu, 4),
                    "reference_std": round(sd, 4),
                }
        if not breaches:
            return None

        cooldown = pd.Timedelta(hours=self.cfg.drift_alert_cooldown_hours)
        fresh = {
            col: value
            for col, value in breaches.items()
            if col not in self._last_alert or stamp - self._last_alert[col] >= cooldown
        }
        if not fresh:
            return None
        for col in fresh:
            self._last_alert[col] = stamp
        return {
            "event": "drift_alert",
            "ts": stamp.isoformat(),
            "features": fresh,
            "threshold": self.cfg.drift_z_threshold,
            "window_hours": self.cfg.drift_window_hours,
            "reference_days": self.cfg.drift_reference_days,
            "window_observed": len(cur_rows),
        }
