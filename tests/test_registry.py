from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bikecast import logging_setup, registry
from bikecast.config import Config
from bikecast.registry import ModelLoadError, Registry, RegistryError


def _cfg(tmp_path: Path) -> Config:
    return Config(project_root=tmp_path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_empty_registry_when_file_is_missing(tmp_path):
    reg = Registry(_cfg(tmp_path))
    assert reg.active_version is None
    assert reg.versions() == []
    assert reg.state["rollback_stack"] == []
    assert not reg.path.exists()


def test_promote_writes_registry_artifact_and_event(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    version = reg.promote(
        tiny_booster,
        trained_until="2011-12-31 23:00",
        mae_ref=42.5,
        params={"objective": "regression_l1"},
        gate={"promoted_on": "initial"},
        reason="initial model",
    )

    assert version == "v1"
    assert reg.active_version == "v1"
    state = json.loads(reg.path.read_text())
    assert state["active"] == "v1"
    assert state["rollback_stack"] == []
    entry = state["models"]["v1"]
    assert entry["file"] == "models/v1.txt"
    assert entry["status"] == "active"
    assert entry["mae_ref"] == 42.5
    assert entry["trained_until"] == "2011-12-31T23:00:00"

    artifact = cfg.models_dir / "v1.txt"
    assert artifact.is_file()
    assert entry["sha256"] == _sha(artifact)
    assert not list(cfg.registry_dir.rglob("*.pkl"))
    assert not list(cfg.registry_dir.rglob("*.joblib"))

    events = logging_setup.events_log(cfg).read_all()
    assert len(events) == 1
    assert events[0]["event"] == "promotion"
    assert events[0]["version"] == "v1"
    assert events[0]["previous_active"] is None
    assert "at" in events[0]


def test_second_promotion_moves_active_and_pushes_stack(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    v2 = reg.promote(tiny_booster, trained_until="2012-06-30 23:00", mae_ref=39.0)

    assert v2 == "v2"
    reg2 = Registry(cfg)  # fresh read from disk: the file is the truth
    assert reg2.active_version == "v2"
    assert reg2.state["rollback_stack"] == ["v1"]
    assert reg2.entry("v1")["status"] == "retired"
    assert reg2.entry("v2")["status"] == "active"
    assert reg2.versions() == ["v1", "v2"]
    assert len(logging_setup.events_log(cfg).read_all()) == 2


def test_load_active_booster_roundtrip(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    loaded = Registry(cfg).load_booster()
    X = np.random.default_rng(3).normal(size=(6, 4))
    assert np.allclose(loaded.predict(X), tiny_booster.predict(X))
    assert len(loaded.predict(X)) == 6


def test_tampered_artifact_is_refused(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    Registry(cfg).promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    path = cfg.models_dir / "v1.txt"
    text = path.read_text()
    path.write_text(text.replace("tree", "trea", 1))

    with pytest.raises(ModelLoadError, match="sha256 mismatch"):
        Registry(cfg).load_booster()


def test_missing_artifact_is_refused(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    Registry(cfg).promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    (cfg.models_dir / "v1.txt").unlink()

    with pytest.raises(ModelLoadError, match="missing"):
        Registry(cfg).load_booster()


def _rewrite_entry(reg_path: Path, version: str, **changes):
    state = json.loads(reg_path.read_text())
    state["models"][version].update(changes)
    reg_path.write_text(json.dumps(state))


def test_path_traversal_and_outside_paths_are_refused(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    outside = tmp_path / "outside.txt"
    outside.write_text(tiny_booster.model_to_string())
    outside_sha = _sha(outside)

    cases = [
        ("../../outside.txt", "traversal"),
        (str(outside), "absolute"),
        ("models/not_a_version.txt", "v<N>.txt"),
        ("models/v9.txt", "missing"),
    ]
    for ref, message in cases:
        _rewrite_entry(reg.path, "v1", file=ref, sha256=outside_sha)
        with pytest.raises(ModelLoadError, match=message):
            Registry(cfg).load_booster()


def test_symlink_out_of_models_directory_is_refused(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    outside = tmp_path / "outside.txt"
    outside.write_text(tiny_booster.model_to_string())
    link = cfg.models_dir / "v9.txt"
    os.symlink(outside, link)

    _rewrite_entry(reg.path, "v1", file="models/v9.txt", sha256=_sha(outside))
    with pytest.raises(ModelLoadError, match="outside models directory"):
        Registry(cfg).load_booster()


def test_pickle_content_is_refused_even_with_matching_sha(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    path = cfg.models_dir / "v1.txt"
    path.write_bytes(b"\x80\x04\x95 pickle-like bytes \x94.")
    _rewrite_entry(reg.path, "v1", sha256=_sha(path))

    with pytest.raises(ModelLoadError, match="pickle"):
        Registry(cfg).load_booster()


def test_non_model_text_is_refused(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    path = cfg.models_dir / "v1.txt"
    path.write_text("this is not a LightGBM model\n")
    _rewrite_entry(reg.path, "v1", sha256=_sha(path))

    with pytest.raises(ModelLoadError, match="not a loadable"):
        Registry(cfg).load_booster()


def test_rollback_restores_the_previous_version(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    reg.promote(tiny_booster, trained_until="2012-06-30 23:00", mae_ref=39.0)

    target = reg.rollback()
    assert target == "v1"
    fresh = Registry(cfg)
    assert fresh.active_version == "v1"
    assert fresh.state["previous"] == "v2"
    assert fresh.state["rollback_stack"] == []
    assert fresh.entry("v1")["status"] == "active"
    assert fresh.entry("v2")["status"] == "retired"

    events = logging_setup.events_log(cfg).read_all()
    assert events[-1]["event"] == "rollback"
    assert events[-1]["from"] == "v2"
    assert events[-1]["to"] == "v1"

    with pytest.raises(RegistryError, match="empty"):
        fresh.rollback()


def test_rollback_to_a_named_version(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    reg.promote(tiny_booster, trained_until="2012-06-30 23:00", mae_ref=39.0)
    reg.rollback()  # active v1

    assert reg.rollback(to="v2") == "v2"
    fresh = Registry(cfg)
    assert fresh.active_version == "v2"
    assert fresh.state["previous"] == "v1"


def test_rollback_to_unknown_or_active_version_is_refused(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    with pytest.raises(RegistryError, match="unknown version"):
        reg.rollback(to="v9")
    with pytest.raises(RegistryError, match="already active"):
        reg.rollback(to="v1")


def test_empty_registry_cannot_roll_back(tmp_path):
    with pytest.raises(RegistryError, match="no active"):
        Registry(_cfg(tmp_path)).rollback()


def test_invalid_registry_file_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.registry_dir.mkdir(parents=True)
    cfg.registry_path.write_text("{ not json")
    with pytest.raises(RegistryError, match="not valid JSON"):
        Registry(cfg)

    cfg.registry_path.write_text(
        json.dumps({"schema_version": 1, "active": "v5", "rollback_stack": [], "models": {}})
    )
    with pytest.raises(RegistryError, match="not in models"):
        Registry(cfg)


def test_rejection_is_logged_without_changing_state(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    reg.log_rejection(
        candidate_mae=55.0, active_mae=40.0, window_hours=168, reason="did not beat active by margin",
        trained_until="2012-03-01 00:00",
    )

    assert reg.active_version == "v1"
    assert reg.versions() == ["v1"]
    events = logging_setup.events_log(cfg).read_all()
    rejection = events[-1]
    assert rejection["event"] == "rejection"
    assert rejection["candidate_mae"] == 55.0
    assert rejection["active_mae"] == 40.0
    assert rejection["window_hours"] == 168


def test_status_lines_report_state_and_counts(tmp_path, tiny_booster):
    cfg = _cfg(tmp_path)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    reg.promote(tiny_booster, trained_until="2012-06-30 23:00", mae_ref=39.0)
    reg.log_rejection(candidate_mae=50.0, active_mae=39.0, window_hours=168, reason="worse")

    text = "\n".join(registry.status_lines(cfg))
    assert "active: v2" in text
    assert "rollback_stack: ['v1']" in text
    assert "v1  retired" in text
    assert "v2  active" in text
    assert "mae_ref=42.00" in text
    assert "promotions=2 rejections=1 rollbacks=0" in text


def test_status_lines_on_empty_registry(tmp_path):
    text = "\n".join(registry.status_lines(_cfg(tmp_path)))
    assert "active: none" in text
    assert "models: none yet" in text
