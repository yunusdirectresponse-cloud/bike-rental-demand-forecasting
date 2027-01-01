from __future__ import annotations

import pandas as pd
import pytest

from bikecast import ingest, schema
from bikecast.config import Config
from conftest import make_raw_frame, write_project_csv


def test_sha256_matches_recorded(cfg):
    assert ingest.sha256_file(cfg.raw_csv_path) == cfg.raw_csv_sha256


def test_wrong_sha_is_refused(cfg):
    bad = Config(project_root=cfg.project_root, raw_csv_sha256="0" * 64)
    with pytest.raises(ingest.DataError, match="sha256"):
        ingest.read_hourly(bad)


def test_missing_file_is_refused(tmp_path):
    cfg = Config(project_root=tmp_path, raw_csv_sha256="0" * 64)
    with pytest.raises(ingest.DataError, match="not found"):
        ingest.read_hourly(cfg)


def test_real_frame_shape_and_columns(real):
    assert len(real) == 17379
    assert list(real.columns) == ["ts", *schema.INPUT_COLUMNS, "cnt"]
    for gone in ("casual", "registered", "instant", "dteday"):
        assert gone not in real.columns
    assert real["ts"].min() == pd.Timestamp("2011-01-01 00:00")
    assert real["ts"].max() == pd.Timestamp("2012-12-31 23:00")
    assert real["ts"].is_monotonic_increasing
    assert not real["cnt"].isna().any()


def test_real_frame_row_counts_by_year(real):
    years = real["ts"].dt.year.value_counts().to_dict()
    assert years == {2011: 8645, 2012: 8734}


def test_real_gap_report(real):
    report = ingest.gap_report(real)
    assert report.expected_hours == 17544
    assert report.observed_hours == 17379
    assert report.missing_hours == 165
    assert len(report.gaps) == 75
    assert report.longest_gap_hours == 36
    assert sum(g.hours for g in report.gaps) == 165
    assert report.missing_by_year == {2011: 115, 2012: 50}


def test_synthetic_gap_report(tmp_path):
    df = make_raw_frame(hours=48, drop_hours=tuple(range(10, 16)))
    cfg = write_project_csv(tmp_path, df)
    loaded = ingest.read_hourly(cfg)

    report = ingest.gap_report(loaded)
    assert report.expected_hours == 48
    assert report.observed_hours == 42
    assert report.missing_hours == 6
    assert len(report.gaps) == 1
    gap = report.gaps[0]
    assert gap.hours == 6
    assert gap.start == pd.Timestamp("2011-03-01 10:00")
    assert report.longest_gap_hours == 6


def test_synthetic_two_gaps(tmp_path):
    df = make_raw_frame(hours=72, drop_hours=(5, 6, 30, 31, 32))
    cfg = write_project_csv(tmp_path, df)
    loaded = ingest.read_hourly(cfg)

    report = ingest.gap_report(loaded)
    assert report.missing_hours == 5
    assert [(g.start, g.hours) for g in report.gaps] == [
        (pd.Timestamp("2011-03-01 05:00"), 2),
        (pd.Timestamp("2011-03-02 06:00"), 3),
    ]


def test_clock_grid_marks_missing_hours(tmp_path):
    df = make_raw_frame(hours=48, drop_hours=tuple(range(10, 16)))
    cfg = write_project_csv(tmp_path, df)
    loaded = ingest.read_hourly(cfg)

    grid = ingest.to_clock(loaded, "2011-03-01 00:00", "2011-03-02 23:00")
    assert len(grid) == 48
    assert grid["ts"].is_monotonic_increasing
    missing = grid.loc[~grid["observed"]]
    assert len(missing) == 6
    assert list(missing["ts"].dt.hour) == [10, 11, 12, 13, 14, 15]
    assert missing["cnt"].isna().all()
    assert grid.loc[grid["observed"], "cnt"].notna().all()


def test_clock_grid_on_real_data_gives_full_range(real, cfg):
    grid = ingest.to_clock(real, cfg.replay_start, cfg.replay_end)
    assert len(grid) == 366 * 24
    assert (~grid["observed"]).sum() == 50
    assert grid.loc[~grid["observed"], "cnt"].isna().all()


def test_duplicate_hours_refused():
    df = ingest.read_hourly(Config())
    doubled = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ingest.DataError, match="duplicate"):
        ingest.validate_hourly(doubled)
