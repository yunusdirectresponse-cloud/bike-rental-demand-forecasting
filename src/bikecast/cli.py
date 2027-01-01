"""`python -m bikecast`: status, rollback, replay, report."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import numpy as np
import pandas as pd

from . import extratrees, features, ingest, logging_setup, monitor, report, trainer
from .config import Config
from .registry import Registry, RegistryError, status_lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bikecast", description="Self-monitoring bike demand forecaster")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="print the active version, versions, metrics and log counts")

    rb = sub.add_parser("rollback", help="re-point active to the previous version (or --to a named one)")
    rb.add_argument("--to", default=None, help="version to activate instead of the rollback stack top")

    rp = sub.add_parser("replay", help="replay the simulated stream (default: the 2012 year)")
    rp.add_argument("--start", default=None, help="first hour of the replay (default: 2012-01-01 00:00)")
    rp.add_argument("--end", default=None, help="last hour of the replay (default: 2012-12-31 23:00)")
    rp.add_argument("--fresh", action="store_true", help="clear registry, models and logs first")

    sub.add_parser("report", help="rebuild reports/backtest_report.md from the replay artifacts")
    sub.add_parser("benchmark", help="train the ExtraTrees comparison on 2011 and score it on 2012")
    return parser


def reset_state(cfg: Config) -> None:
    """For --fresh: remove this project's registry, model artifacts and JSONL logs."""
    if cfg.registry_path.exists():
        cfg.registry_path.unlink()
    if cfg.models_dir.exists():
        for path in cfg.models_dir.glob("v*.txt"):
            path.unlink()
    for log_path in (
        cfg.logs_dir / "predictions.jsonl",
        cfg.logs_dir / "alerts.jsonl",
        cfg.logs_dir / "registry_events.jsonl",
    ):
        if log_path.exists():
            log_path.unlink()


def _run_replay(cfg: Config, args) -> int:
    cfg.ensure_dirs()
    if args.fresh:
        reset_state(cfg)

    frame = ingest.read_hourly(cfg)
    feature_table = features.build_feature_table(frame, cfg)

    registry = Registry(cfg)
    if registry.active_version is None:
        version, cand = trainer.promote_initial_model(cfg, registry, feature_table)
        print(
            f"initial model {version}: trained_until={cand.trained_until}, "
            f"mae_ref={cand.mae_ref:.2f}, train_rows={cand.n_train}, val_rows={cand.n_val}"
        )

    started = time.time()
    summary = monitor.run_replay(
        cfg, registry, frame, feature_table, start=args.start, end=args.end
    )
    runtime = time.time() - started
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    reports = cfg.reports_dir
    reports.mkdir(parents=True, exist_ok=True)
    summary.frame.to_csv(reports / "replay_predictions.csv", index=False)
    payload = {
        "start": str(summary.frame["ts"].iloc[0]) if len(summary.frame) else None,
        "end": str(summary.frame["ts"].iloc[-1]) if len(summary.frame) else None,
        "ticks": summary.ticks,
        "observed": summary.observed,
        "missing": summary.missing,
        "drift_alerts": summary.drift_alerts,
        "retrain_triggers": summary.retrain_triggers,
        "promotions": summary.promotions,
        "rejections": summary.rejections,
        "versions_used": summary.versions_used,
        "common_metrics": summary.common_metrics,
        "runtime_seconds": round(runtime, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
    }
    (reports / "replay_summary.json").write_text(
        json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8"
    )

    print(
        f"replay {payload['start']} .. {payload['end']}: "
        f"{summary.ticks} ticks ({summary.observed} observed, {summary.missing} missing)"
    )
    print(
        f"drift alerts: {summary.drift_alerts}  retrain triggers: {summary.retrain_triggers}  "
        f"promotions: {summary.promotions}  rejections: {summary.rejections}  "
        f"versions used: {', '.join(summary.versions_used)}"
    )
    print(f"runtime: {runtime:.1f}s  peak RSS: {peak_rss_mb:.0f} MB")
    cm = summary.common_metrics
    print(f"common hours: {cm['common_hours']}")
    for name in ("system", "last_week", "frozen_v1"):
        m = cm[name]
        if m["n"]:
            print(f"  {name:<10} n={m['n']}  mae={m['mae']:.2f}  rmse={m['rmse']:.2f}  bias={m['bias']:.2f}")
        else:
            print(f"  {name:<10} n=0")
    print(f"saved {reports / 'replay_predictions.csv'} and replay_summary.json")
    return 0


def _run_benchmark(cfg: Config) -> int:
    cfg.ensure_dirs()
    frame = ingest.read_hourly(cfg)
    feature_table = features.build_feature_table(frame, cfg)
    et = extratrees.train_extratrees(feature_table, cfg)
    preds = extratrees.predict_2012(et, feature_table, cfg)

    reports = cfg.reports_dir
    preds.to_csv(reports / "extratrees_predictions.csv", index=False)
    replay_path = reports / "replay_predictions.csv"
    replay = pd.read_csv(replay_path, parse_dates=["ts"]) if replay_path.exists() else None
    rows = extratrees.benchmark_rows(preds, replay)

    summary = {
        "model": "ExtraTreesRegressor",
        "n_estimators": 300,
        "min_samples_leaf": 2,
        "trained_rows": et.n_train,
        "val_start": str(et.val_start),
        "mae_ref": et.mae_ref,
        "n": int(len(rows)),
        "mae": float((rows["actual"] - rows["y_hat_et"]).abs().mean()),
        "rmse": float(np.sqrt(((rows["actual"] - rows["y_hat_et"]) ** 2).mean())),
        "bias": float((rows["y_hat_et"] - rows["actual"]).mean()),
    }
    (reports / "extratrees_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"ExtraTrees (n=300 trees, trained on {et.n_train} rows of 2011): "
        f"MAE {summary['mae']:.2f}, RMSE {summary['rmse']:.2f}, bias {summary['bias']:.2f} on {summary['n']:,} hours"
    )
    print(f"saved {reports / 'extratrees_predictions.csv'} and extratrees_summary.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()

    if args.command == "status":
        for line in status_lines(cfg):
            print(line)
        return 0

    if args.command == "rollback":
        try:
            target = Registry(cfg).rollback(to=args.to)
        except RegistryError as exc:
            print(f"rollback failed: {exc}", file=sys.stderr)
            return 1
        print(f"active is now {target}")
        return 0

    if args.command == "replay":
        return _run_replay(cfg, args)

    if args.command == "benchmark":
        return _run_benchmark(cfg)

    if args.command == "report":
        try:
            path = report.write_report(cfg)
        except (FileNotFoundError, ValueError) as exc:
            print(f"report failed: {exc}", file=sys.stderr)
            return 1
        print(f"wrote {path}")
        return 0

    return 2
