"""Simulated live stream: the clock replayed one tick at a time, with a resumable cursor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd

from . import ingest, schema
from .config import Config


class ReplayError(ValueError):
    """Bad stream arguments."""


@dataclass(frozen=True)
class Tick:
    index: int  # position on the clock, 0-based
    ts: pd.Timestamp
    observed: bool
    inputs: dict | None  # the 12 raw inputs for this hour; None on a missing hour
    actual: float | None  # the target once observed; None on a missing hour


class ReplayStream:
    def __init__(
        self,
        frame: pd.DataFrame,
        cfg: Config,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        cursor: int = 0,
    ):
        start = cfg.replay_start if start is None else start
        end = cfg.replay_end if end is None else end
        self._clock = ingest.to_clock(frame, start, end)
        if not (0 <= int(cursor) <= len(self._clock)):
            raise ReplayError(f"cursor {cursor} outside 0..{len(self._clock)}")
        self._cursor = int(cursor)

    def __len__(self) -> int:
        return len(self._clock)

    @property
    def cursor(self) -> int:
        """Index of the next tick to be yielded."""
        return self._cursor

    def state(self) -> int:
        return self._cursor

    @classmethod
    def resume(
        cls,
        frame: pd.DataFrame,
        cfg: Config,
        cursor: int,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> "ReplayStream":
        return cls(frame, cfg, start=start, end=end, cursor=cursor)

    def __iter__(self) -> Iterator[Tick]:
        return self

    def __next__(self) -> Tick:
        if self._cursor >= len(self._clock):
            raise StopIteration
        row = self._clock.iloc[self._cursor]
        observed = bool(row["observed"])
        if observed:
            inputs = {c: row[c] for c in schema.INPUT_COLUMNS}
            actual: float | None = float(row["cnt"])
        else:
            inputs = None
            actual = None
        tick = Tick(
            index=self._cursor,
            ts=pd.Timestamp(row["ts"]),
            observed=observed,
            inputs=inputs,
            actual=actual,
        )
        self._cursor += 1
        return tick
