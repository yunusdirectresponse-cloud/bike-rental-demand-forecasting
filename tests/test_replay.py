from __future__ import annotations

import math
from itertools import islice

import pandas as pd
import pytest

from bikecast import features, replay, schema


def test_stream_covers_the_2012_clock(real, cfg):
    ticks = list(replay.ReplayStream(real, cfg))
    assert len(ticks) == 366 * 24
    assert [t.index for t in ticks] == list(range(len(ticks)))
    stamps = pd.DatetimeIndex([t.ts for t in ticks])
    assert stamps[0] == pd.Timestamp("2012-01-01 00:00")
    assert stamps[-1] == pd.Timestamp("2012-12-31 23:00")
    assert stamps.is_monotonic_increasing
    assert (stamps.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert stamps.duplicated().sum() == 0
    assert sum(t.observed for t in ticks) == 8734
    assert sum(not t.observed for t in ticks) == 50


def test_missing_ticks_carry_nothing(real, cfg):
    ticks = list(replay.ReplayStream(real, cfg))
    missing = [t for t in ticks if not t.observed]
    observed = [t for t in ticks if t.observed]
    assert len(missing) == 50
    for t in missing[:10]:
        assert t.inputs is None
        assert t.actual is None
    for t in observed[:10]:
        assert list(t.inputs.keys()) == list(schema.INPUT_COLUMNS)
        assert t.actual is not None and not math.isnan(t.actual)


def test_inputs_never_contain_target_columns(real, cfg):
    tick = next(t for t in replay.ReplayStream(real, cfg) if t.observed)
    for forbidden in ("cnt", "casual", "registered", "instant", "dteday"):
        assert forbidden not in tick.inputs


def test_resume_does_not_revisit_scored_hours(real, cfg):
    stream = replay.ReplayStream(real, cfg)
    first = list(islice(stream, 10))
    assert stream.cursor == 10
    assert stream.state() == 10

    resumed = replay.ReplayStream.resume(real, cfg, cursor=stream.cursor)
    rest = list(resumed)
    assert len(rest) == len(stream) - 10
    assert rest[0].ts == pd.Timestamp(first[-1].ts) + pd.Timedelta(hours=1)
    assert [t.index for t in rest] == list(range(10, len(stream)))


def test_resume_at_end_is_empty(real, cfg):
    stream = replay.ReplayStream(real, cfg)
    end = replay.ReplayStream.resume(real, cfg, cursor=len(stream))
    assert list(end) == []


def test_cursor_bounds(real, cfg):
    with pytest.raises(replay.ReplayError):
        replay.ReplayStream(real, cfg, cursor=-1)
    with pytest.raises(replay.ReplayError):
        replay.ReplayStream(real, cfg, cursor=366 * 24 + 1)


def test_stream_window_bounds(real, cfg):
    ticks = list(replay.ReplayStream(real, cfg, start="2012-01-01 00:00", end="2012-01-01 23:00"))
    assert len(ticks) == 24
    assert ticks[0].ts == pd.Timestamp("2012-01-01 00:00")
    assert ticks[-1].ts == pd.Timestamp("2012-01-01 23:00")


def test_features_at_tick_use_only_rows_before_tick(real, cfg):
    ticks = [t for t in replay.ReplayStream(real, cfg) if t.observed]
    full_builder = features.FeatureBuilder(real, cfg)
    for tick in ticks[::1500]:
        got = full_builder.at(tick.inputs, tick.ts)
        history = real[real["ts"] < tick.ts]
        prefix_builder = features.FeatureBuilder(history, cfg)
        want = prefix_builder.at(tick.inputs, tick.ts)
        for col in features.feature_columns(cfg):
            a, b = got[col], want[col]
            if isinstance(b, float) and math.isnan(b):
                assert math.isnan(a), (tick.ts, col)
            else:
                assert a == pytest.approx(b), (tick.ts, col)


def test_tick_at_is_observed_row_of_frame(real, cfg):
    tick = next(t for t in replay.ReplayStream(real, cfg) if t.observed)
    row = real.loc[real["ts"] == tick.ts].iloc[0]
    assert tick.actual == pytest.approx(float(row["cnt"]))
    assert tick.inputs["hr"] == pytest.approx(float(row["hr"]))
