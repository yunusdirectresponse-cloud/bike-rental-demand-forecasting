from __future__ import annotations

import pytest

from bikecast import cli
from bikecast.config import Config
from bikecast.registry import Registry


@pytest.fixture()
def tmp_root(tmp_path, monkeypatch):
    monkeypatch.setenv("BIKECAST_ROOT", str(tmp_path))
    return tmp_path


def test_status_on_empty_project(tmp_root, capsys):
    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert f"registry: {tmp_root / 'registry' / 'registry.json'}" in out
    assert "active: none" in out
    assert "models: none yet" in out


def test_status_after_promotion(tmp_root, tiny_booster, capsys):
    cfg = Config(project_root=tmp_root)
    Registry(cfg).promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)

    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "active: v1" in out
    assert "v1  active" in out
    assert "promotions=1 rejections=0 rollbacks=0" in out


def test_rollback_command(tmp_root, tiny_booster, capsys):
    cfg = Config(project_root=tmp_root)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    reg.promote(tiny_booster, trained_until="2012-06-30 23:00", mae_ref=39.0)

    assert cli.main(["rollback"]) == 0
    assert "active is now v1" in capsys.readouterr().out
    assert Registry(cfg).active_version == "v1"

    assert cli.main(["rollback"]) == 1  # stack is now empty
    assert "rollback failed" in capsys.readouterr().err


def test_rollback_to_named_version_command(tmp_root, tiny_booster, capsys):
    cfg = Config(project_root=tmp_root)
    reg = Registry(cfg)
    reg.promote(tiny_booster, trained_until="2011-12-31 23:00", mae_ref=42.0)
    reg.promote(tiny_booster, trained_until="2012-06-30 23:00", mae_ref=39.0)
    cli.main(["rollback"])

    assert cli.main(["rollback", "--to", "v2"]) == 0
    assert "active is now v2" in capsys.readouterr().out
    assert Registry(cfg).active_version == "v2"
