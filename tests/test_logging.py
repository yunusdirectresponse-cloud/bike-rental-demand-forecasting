from __future__ import annotations

import json

import pytest

from bikecast import logging_setup
from bikecast.config import Config
from bikecast.logging_setup import JsonlLog


def test_append_and_read_roundtrip(tmp_path):
    log = JsonlLog(tmp_path / "logs" / "predictions.jsonl")
    log.append({"ts": "2012-01-01T00:00:00", "y_hat": 12.5, "model_version": "v1"})
    log.append({"ts": "2012-01-01T01:00:00", "y_hat": 9.0, "model_version": "v1"})

    records = log.read_all()
    assert len(records) == 2
    assert records[0]["y_hat"] == 12.5
    assert "at" in records[1]  # stamped in UTC when not given


def test_explicit_timestamp_is_kept(tmp_path):
    log = JsonlLog(tmp_path / "a.jsonl")
    log.append({"at": "2012-06-01T10:00:00Z", "event": "x"})
    assert log.read_all()[0]["at"] == "2012-06-01T10:00:00Z"


def test_file_grows_across_instances(tmp_path):
    path = tmp_path / "events.jsonl"
    JsonlLog(path).append({"event": "one"})
    JsonlLog(path).append({"event": "two"})
    assert [r["event"] for r in JsonlLog(path).read_all()] == ["one", "two"]
    assert len(JsonlLog(path)) == 2


def test_empty_or_missing_file_reads_empty(tmp_path):
    assert JsonlLog(tmp_path / "nope.jsonl").read_all() == []


def test_bad_line_raises(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"ok": 1}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        JsonlLog(path).read_all()


def test_log_files_live_under_logs_dir(tmp_path):
    cfg = Config(project_root=tmp_path)
    assert logging_setup.predictions_log(cfg).path == tmp_path / "logs" / "predictions.jsonl"
    assert logging_setup.alerts_log(cfg).path == tmp_path / "logs" / "alerts.jsonl"
    assert logging_setup.events_log(cfg).path == tmp_path / "logs" / "registry_events.jsonl"
