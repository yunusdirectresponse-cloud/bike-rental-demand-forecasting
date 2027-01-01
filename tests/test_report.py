from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bikecast import monitor, report, trainer
from bikecast.config import Config
from bikecast.registry import Registry
from conftest import DATA_ROOT


def _run_small(tmp_path, feature_table, real):
    cfg = replace(Config(project_root=tmp_path, data_root=DATA_ROOT), n_estimators=25, num_leaves=8)
    registry = Registry(cfg)
    trainer.promote_initial_model(cfg, registry, feature_table)
    summary = monitor.run_replay(
        cfg, registry, real, feature_table, start="2012-05-10 00:00", end="2012-05-16 23:00"
    )
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    summary.frame.to_csv(cfg.reports_dir / "replay_predictions.csv", index=False)
    return cfg, summary


def test_report_is_built_from_artifacts(tmp_path, feature_table, real):
    cfg, summary = _run_small(tmp_path, feature_table, real)
    path = report.write_report(cfg)
    text = path.read_text(encoding="utf-8")

    assert path == cfg.reports_dir / "backtest_report.md"
    for heading in (
        "# bikecast: 2012 replay report",
        "## What was replayed",
        "## Overall comparison",
        "## By month",
        "## By hour of day",
        "## Versions and what each was active for",
        "## Promotions",
        "## Where retraining was tried and did not help",
        "## Appendix: all rejected candidates",
        "## Reproduce",
    ):
        assert heading in text, heading

    # the headline numbers in the report match the summary frame
    cm = summary.common_metrics
    assert f"{cm['system']['mae']:.2f}" in text
    assert f"{cm['last_week']['mae']:.2f}" in text
    assert f"{cm['frozen_v1']['mae']:.2f}" in text
    assert f"{cm['common_hours']:,}" in text or str(cm["common_hours"]) in text
    assert "8,784" not in text  # only the replayed window is described, not the full year


def test_report_handles_a_run_without_promotions(tmp_path, feature_table, real):
    cfg, summary = _run_small(tmp_path, feature_table, real)
    assert summary.promotions == 0  # a quiet week with the fast config
    text = report.build_report(cfg)
    assert "No promotion passed the gate in this run" in text
    assert "better than both" in text or "Months where the system was not better" in text


def test_report_includes_extratrees_row_when_benchmark_ran(tmp_path, feature_table, real):
    cfg, summary = _run_small(tmp_path, feature_table, real)
    first = report.build_report(cfg)
    assert "ExtraTrees" not in first

    frame = summary.frame.dropna(subset=["actual"])
    et = pd.DataFrame({"ts": frame["ts"], "actual": frame["actual"], "y_hat_et": frame["actual"] * 1.1})
    et.to_csv(cfg.reports_dir / "extratrees_predictions.csv", index=False)

    text = report.build_report(cfg)
    assert "ExtraTrees (trained on 2011, never retrained)" in text


def test_report_needs_artifacts(tmp_path):
    cfg = Config(project_root=tmp_path, data_root=DATA_ROOT)
    with pytest.raises(FileNotFoundError, match="no replay predictions"):
        report.build_report(cfg)
