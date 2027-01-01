from __future__ import annotations

import math

import pandas as pd
import pytest

from bikecast import features, schema
from conftest import make_observed_frame


def _row(frame, cfg, idx):
    builder = features.FeatureBuilder(frame, cfg)
    inputs = frame.iloc[idx][list(schema.INPUT_COLUMNS)].to_dict()
    return builder.at(inputs, frame["ts"].iloc[idx])


def test_feature_columns_follow_config(cfg):
    cols = features.feature_columns(cfg)
    assert cols[: len(schema.INPUT_COLUMNS)] == list(schema.INPUT_COLUMNS)
    for k in cfg.lags:
        assert f"lag_{k}" in cols
    for w in cfg.rolling_windows:
        for stat in ("mean", "max", "min"):
            assert f"roll_{w}_{stat}" in cols


def test_lags_and_rolling_on_simple_series(cfg):
    frame = make_observed_frame(hours=48)
    row = _row(frame, cfg, 30)  # ts = hour 30, cnt values 100..147

    assert row["lag_1"] == pytest.approx(129.0)
    assert row["lag_2"] == pytest.approx(128.0)
    assert row["lag_24"] == pytest.approx(106.0)
    assert math.isnan(row["lag_168"])  # nothing exists 168 h back

    # past 24 h = hours 6..29 -> values 106..129
    assert row["roll_24_mean"] == pytest.approx((106 + 129) / 2)
    assert row["roll_24_max"] == pytest.approx(129.0)
    assert row["roll_24_min"] == pytest.approx(106.0)

    # past 168 h = hours 0..29 -> values 100..129
    assert row["roll_168_mean"] == pytest.approx((100 + 129) / 2)
    assert row["roll_168_max"] == pytest.approx(129.0)
    assert row["roll_168_min"] == pytest.approx(100.0)


def test_lags_are_by_timestamp_not_by_row(cfg):
    # hours 10..15 are missing
    frame = make_observed_frame(hours=48, drop=tuple(range(10, 16)))
    at17 = frame.index[frame["ts"] == pd.Timestamp("2012-01-01 17:00")][0]
    row = _row(frame, cfg, at17)

    assert row["lag_1"] == pytest.approx(116.0)  # hour 16 is present
    assert math.isnan(row["lag_2"])  # hour 15 is missing
    assert math.isnan(row["lag_24"])  # hour -7 is before the frame

    # past 24 h = hours -7..16, observed: 0..9 and 16 -> 100..109 and 116
    values = list(range(100, 110)) + [116]
    assert row["roll_24_mean"] == pytest.approx(sum(values) / len(values))
    assert row["roll_24_max"] == pytest.approx(116.0)
    assert row["roll_24_min"] == pytest.approx(100.0)


def test_rolling_window_is_observed_hours_only(cfg):
    frame = make_observed_frame(hours=30, drop=tuple(range(10, 20)))
    # at hour 29 the past 24 h are hours 5..28, observed 5..9 and 20..28
    row = _row(frame, cfg, len(frame) - 1)
    values = list(range(105, 110)) + list(range(120, 129))
    assert row["roll_24_mean"] == pytest.approx(sum(values) / len(values))
    assert row["roll_24_max"] == pytest.approx(128.0)
    assert row["roll_24_min"] == pytest.approx(105.0)


def test_first_row_has_no_history(cfg):
    frame = make_observed_frame(hours=10)
    row = _row(frame, cfg, 0)
    for k in cfg.lags:
        assert math.isnan(row[f"lag_{k}"])
    for w in cfg.rolling_windows:
        for stat in ("mean", "max", "min"):
            assert math.isnan(row[f"roll_{w}_{stat}"])
    assert row["hr"] == pytest.approx(0.0)


def test_future_rows_do_not_change_features(cfg, real):
    t = pd.Timestamp("2012-06-15 12:00")
    assert t in set(real["ts"])

    builder = features.FeatureBuilder(real, cfg)
    inputs = real.loc[real["ts"] == t, list(schema.INPUT_COLUMNS)].iloc[0].to_dict()
    original = builder.at(inputs, t)

    # rewrite every row at or after t to garbage: target and inputs both
    mutated = real.copy()
    later = mutated["ts"] >= t
    mutated.loc[later, "cnt"] = -999.0
    for col in schema.INPUT_COLUMNS:
        mutated.loc[later, col] = -12345.0

    after = features.FeatureBuilder(mutated, cfg).at(inputs, t)
    assert after == original or all(
        (math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(after.values(), original.values())
    )

    # a row at t-1 is still allowed to be read
    t_prev = t - pd.Timedelta(hours=1)
    inputs_prev = real.loc[real["ts"] == t_prev, list(schema.INPUT_COLUMNS)].iloc[0].to_dict()
    before = features.FeatureBuilder(real, cfg).at(inputs_prev, t_prev)
    mutated2 = real.copy()
    mutated2.loc[mutated2["ts"] > t_prev, "cnt"] = -999.0
    mutated2.loc[mutated2["ts"] > t_prev, list(schema.INPUT_COLUMNS)] = -12345.0
    after2 = features.FeatureBuilder(mutated2, cfg).at(inputs_prev, t_prev)
    assert all(
        (math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(after2.values(), before.values())
    )


def test_inputs_at_t_are_used(cfg):
    frame = make_observed_frame(hours=30)
    builder = features.FeatureBuilder(frame, cfg)
    t = frame["ts"].iloc[20]
    row = builder.at(frame.iloc[20][list(schema.INPUT_COLUMNS)].to_dict(), t)
    tweaked = frame.iloc[20][list(schema.INPUT_COLUMNS)].to_dict()
    tweaked["temp"] = 0.99
    row2 = builder.at(tweaked, t)
    assert row["temp"] != row2["temp"]
    assert row2["temp"] == pytest.approx(0.99)
    assert row["lag_1"] == row2["lag_1"]


def test_table_columns_and_schema(feature_table, cfg):
    expected = ["ts", *features.feature_columns(cfg), "cnt"]
    assert list(feature_table.columns) == expected
    schema.assert_feature_frame([c for c in feature_table.columns if c not in ("ts", "cnt")])
    assert "casual" not in feature_table.columns
    assert "registered" not in feature_table.columns
    assert len(feature_table) == 17379


def test_table_matches_streaming_builder(cfg):
    frame = make_observed_frame(hours=48, drop=(12, 13, 14))
    table = features.build_feature_table(frame, cfg)
    builder = features.FeatureBuilder(frame, cfg)
    for i in range(len(frame)):
        inputs = frame.iloc[i][list(schema.INPUT_COLUMNS)].to_dict()
        row = builder.at(inputs, frame["ts"].iloc[i])
        for col in features.feature_columns(cfg):
            a, b = table[col].iloc[i], row[col]
            if isinstance(b, float) and math.isnan(b):
                assert pd.isna(a), (i, col)
            else:
                assert a == pytest.approx(b), (i, col)


def test_table_on_real_data_first_year(feature_table):
    first = feature_table[feature_table["ts"] < "2012-01-01"]
    assert len(first) == 8645
    # the first row of 2011 cannot have lags
    assert pd.isna(first["lag_1"].iloc[0])


def test_row_after_real_gap_has_nan_lag_1(feature_table, real):
    from bikecast import ingest

    report = ingest.gap_report(real)
    gap_2012 = [g for g in report.gaps if g.start.year == 2012][0]
    after = gap_2012.start + pd.Timedelta(hours=gap_2012.hours)
    row = feature_table.loc[feature_table["ts"] == after]
    assert len(row) == 1
    assert pd.isna(row["lag_1"].iloc[0])


def test_builder_refuses_bad_frames(cfg):
    frame = make_observed_frame(hours=10)
    with pytest.raises(features.FeatureError):
        features.FeatureBuilder(frame.iloc[::-1], cfg)  # unsorted
    dup = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(features.FeatureError):
        features.FeatureBuilder(dup, cfg)  # duplicate ts
    builder = features.FeatureBuilder(frame, cfg)
    with pytest.raises(features.FeatureError, match="temp"):
        builder.at({c: 0.0 for c in schema.INPUT_COLUMNS if c != "temp"}, frame["ts"].iloc[5])


def test_feature_frame_rejects_forbidden_still():
    with pytest.raises(schema.SchemaError, match="casual"):
        schema.assert_feature_frame([*schema.INPUT_COLUMNS, "casual"])
    with pytest.raises(schema.SchemaError, match="unknown"):
        schema.assert_feature_frame([*schema.INPUT_COLUMNS, "future_cnt"])
    schema.assert_feature_frame([*schema.INPUT_COLUMNS, "lag_1", "roll_24_mean"])
