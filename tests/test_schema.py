from __future__ import annotations

import pandas as pd
import pytest

from bikecast import schema
from conftest import make_raw_frame


def test_input_columns_never_include_forbidden_columns():
    forbidden = set(schema.FORBIDDEN_COLUMNS) | {schema.TARGET_COLUMN} | set(
        schema.INDEX_ONLY_COLUMNS
    )
    assert forbidden.isdisjoint(schema.INPUT_COLUMNS)


def test_raw_frame_passes_schema():
    schema.validate_raw(make_raw_frame())


def test_real_file_passes_schema(cfg):
    schema.validate_raw(pd.read_csv(cfg.raw_csv_path))


def test_missing_column_is_named():
    df = make_raw_frame().drop(columns=["hum"])
    with pytest.raises(schema.SchemaError, match="hum"):
        schema.validate_raw(df)


def test_unexpected_column_is_named():
    df = make_raw_frame()
    df["solar"] = 1.0
    with pytest.raises(schema.SchemaError, match="solar"):
        schema.validate_raw(df)


def test_hr_out_of_range():
    df = make_raw_frame()
    df.loc[3, "hr"] = 25
    with pytest.raises(schema.SchemaError, match="hr"):
        schema.validate_raw(df)


def test_negative_target():
    df = make_raw_frame()
    df.loc[0, "cnt"] = -1
    with pytest.raises(schema.SchemaError, match="cnt"):
        schema.validate_raw(df)


def test_wrong_dtype():
    df = make_raw_frame()
    df["cnt"] = df["cnt"].astype(float)
    with pytest.raises(schema.SchemaError, match="cnt"):
        schema.validate_raw(df)


def test_duplicate_instant():
    df = make_raw_frame()
    df.loc[1, "instant"] = df.loc[0, "instant"]
    with pytest.raises(schema.SchemaError, match="instant"):
        schema.validate_raw(df)


def test_feature_frame_accepts_only_inputs():
    frame = make_raw_frame()[list(schema.INPUT_COLUMNS)]
    schema.assert_feature_frame(frame.columns)


@pytest.mark.parametrize("bad", ["casual", "registered", "cnt", "instant", "dteday"])
def test_feature_frame_refuses_forbidden_and_index_columns(bad):
    frame = make_raw_frame()[list(schema.INPUT_COLUMNS)].copy()
    frame[bad] = 1
    with pytest.raises(schema.SchemaError, match=bad):
        schema.assert_feature_frame(frame.columns)


def test_feature_frame_refuses_incomplete():
    cols = list(schema.INPUT_COLUMNS)[:-1]
    with pytest.raises(schema.SchemaError, match="missing"):
        schema.assert_feature_frame(cols)
