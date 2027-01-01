"""Read and check the raw hour.csv, then put it on the hourly clock.

`read_hourly` verifies the file's sha256, runs the schema checks, builds the timestamp
and drops `casual`, `registered`, `instant` and `dteday`. Missing hours are reported
separately and turned into rows with observed=False by `to_clock`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import schema
from .config import Config


class DataError(RuntimeError):
    """The raw data could not be trusted or could not be interpreted."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"raw data file not found: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise DataError(
            f"raw data sha256 mismatch for {path.name}: expected {expected}, got {actual}"
        )


def validate_hourly(df: pd.DataFrame) -> None:
    """Checks that must hold after the frame has a `ts` column."""
    if "ts" not in df.columns:
        raise DataError("frame has no 'ts' column")
    if df["ts"].isna().any():
        raise DataError("'ts' has missing values")
    if df["ts"].duplicated().any():
        raise DataError("'ts' has duplicate hours")
    if not df["ts"].is_monotonic_increasing:
        raise DataError("'ts' is not in increasing order")


def read_hourly(cfg: Config) -> pd.DataFrame:
    """Read and verify hour.csv, drop what models may not see, return one sorted frame.

    Columns: ts (hourly timestamp), the 12 inputs, cnt (target, never a feature).
    `casual`, `registered`, `instant` and `dteday` are no longer present.
    """
    path = Path(cfg.raw_csv_path)
    verify_sha256(path, cfg.raw_csv_sha256)

    raw = pd.read_csv(path)
    schema.validate_raw(raw)

    ts = pd.to_datetime(raw["dteday"], format="%Y-%m-%d") + pd.to_timedelta(
        raw["hr"], unit="h"
    )

    out = raw[list(schema.INPUT_COLUMNS)].copy()
    out.insert(0, "ts", ts.to_numpy())
    out[schema.TARGET_COLUMN] = raw[schema.TARGET_COLUMN].astype("float64").to_numpy()
    out = out.sort_values("ts", kind="stable").reset_index(drop=True)
    validate_hourly(out)
    return out


@dataclass(frozen=True)
class Gap:
    start: pd.Timestamp
    hours: int


@dataclass(frozen=True)
class GapReport:
    span_start: pd.Timestamp
    span_end: pd.Timestamp
    expected_hours: int
    observed_hours: int
    missing_hours: int
    gaps: tuple[Gap, ...]
    missing_by_year: dict

    @property
    def longest_gap_hours(self) -> int:
        return max((g.hours for g in self.gaps), default=0)


def gap_report(df: pd.DataFrame) -> GapReport:
    """Where the hourly clock has holes, over the span the data itself covers."""
    ts = pd.DatetimeIndex(df["ts"])
    if len(ts) == 0:
        raise DataError("cannot report gaps on an empty frame")
    ts = ts.sort_values()
    span_start, span_end = ts[0], ts[-1]
    full = pd.date_range(span_start, span_end, freq="h")
    missing = full.difference(ts)

    gaps: list[Gap] = []
    if len(missing) > 0:
        run_start = missing[0]
        run_len = 1
        for prev, cur in zip(missing[:-1], missing[1:]):
            if cur - prev == pd.Timedelta(hours=1):
                run_len += 1
            else:
                gaps.append(Gap(start=run_start, hours=run_len))
                run_start, run_len = cur, 1
        gaps.append(Gap(start=run_start, hours=run_len))

    by_year: dict[int, int] = {}
    for stamp in missing:
        by_year[int(stamp.year)] = by_year.get(int(stamp.year), 0) + 1

    return GapReport(
        span_start=span_start,
        span_end=span_end,
        expected_hours=len(full),
        observed_hours=len(ts),
        missing_hours=len(missing),
        gaps=tuple(gaps),
        missing_by_year=by_year,
    )


def to_clock(df: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DataFrame:
    """Reindex rows onto the complete hourly grid; missing hours get observed=False."""
    idx = pd.date_range(start, end, freq="h")
    present = pd.DatetimeIndex(df["ts"])

    grid = pd.DataFrame({"ts": idx})
    grid["observed"] = grid["ts"].isin(present)
    out = grid.merge(df, on="ts", how="left")
    out["observed"] = out["observed"].astype(bool)
    validate_hourly(out)
    return out
