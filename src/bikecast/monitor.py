"""The replay loop.

Walks the clock hour by hour: predicts with the active model and both baselines, logs,
observes the target, feeds the error and drift monitors, and acts only on the error
monitor's retrain trigger. A candidate that passes the gate is promoted; one that fails
is logged as a rejection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import (
    baselines,
    drift,
    error_monitor as err_mod,
    features,
    gate,
    logging_setup,
    metrics,
    replay,
    trainer,
)
from .config import Config
from .registry import Registry


class MonitorError(RuntimeError):
    """The replay cannot start from the state it was given."""


@dataclass
class ReplaySummary:
    frame: pd.DataFrame
    ticks: int
    observed: int
    missing: int
    drift_alerts: int
    retrain_triggers: int
    promotions: int
    rejections: int
    versions_used: list[str]
    common_metrics: dict


def compute_common_metrics(result: pd.DataFrame) -> dict:
    """Metrics on the hours where the actual and every predictor exist."""
    mask = (
        result["observed"]
        & result["actual"].notna()
        & result["y_hat"].notna()
        & result["baseline_last_week"].notna()
        & result["baseline_frozen"].notna()
    )
    common = result[mask]
    out: dict = {"common_hours": int(len(common))}
    for col, name in (
        ("y_hat", "system"),
        ("baseline_last_week", "last_week"),
        ("baseline_frozen", "frozen_v1"),
    ):
        if len(common) == 0:
            out[name] = {"n": 0, "mae": None, "rmse": None, "bias": None}
        else:
            out[name] = metrics.summarize(common["actual"], common[col])
    return out


def run_replay(
    cfg: Config,
    registry: Registry,
    frame: pd.DataFrame,
    feature_table: pd.DataFrame,
    *,
    start=None,
    end=None,
) -> ReplaySummary:
    if registry.active_version is None:
        raise MonitorError("registry has no active model; promote the initial model first")
    if "v1" not in registry.versions():
        raise MonitorError("registry has no v1: the frozen baseline is v1")

    cols = features.feature_columns(cfg)
    table_by_ts = feature_table.set_index("ts")
    ref_rows = feature_table[feature_table["ts"] <= pd.Timestamp(cfg.train_end)]
    if len(ref_rows) == 0:
        raise MonitorError("no rows in the training window for the drift reference")

    drift_mon = drift.DriftMonitor(cfg, ref_rows)
    error_mon = err_mod.ErrorMonitor(cfg)
    last_week = baselines.SameHourLastWeek(frame)

    pred_log = logging_setup.predictions_log(cfg)
    alerts = logging_setup.alerts_log(cfg)
    events = logging_setup.events_log(cfg)

    active_version = registry.active_version
    booster = registry.load_booster()
    mae_ref = float(registry.entry(active_version)["mae_ref"])
    frozen_booster = registry.load_booster("v1")

    last_attempt_ts: pd.Timestamp | None = None
    n_drift = 0
    n_triggers = 0
    n_promotions = 0
    n_rejections = 0
    versions_used: list[str] = [active_version]

    stream = replay.ReplayStream(frame, cfg, start=start, end=end)
    records: list[dict] = []

    for tick in stream:
        if not tick.observed:
            records.append(
                {
                    "ts": tick.ts,
                    "observed": False,
                    "actual": np.nan,
                    "y_hat": np.nan,
                    "model_version": None,
                    "baseline_last_week": np.nan,
                    "baseline_frozen": np.nan,
                    "abs_error": np.nan,
                }
            )
            continue

        row = table_by_ts.loc[tick.ts]
        x_row = row[cols].to_frame().T
        y_hat = float(booster.predict(x_row)[0])
        y_frozen = float(frozen_booster.predict(x_row)[0])
        y_last_week = float(last_week.predict(tick))
        actual = float(tick.actual)
        abs_error = abs(actual - y_hat)

        error_mon.observe(tick.ts, abs_error)
        pred_log.append(
            {
                "ts": tick.ts.isoformat(),
                "model_version": active_version,
                "y_hat": y_hat,
                "actual": actual,
                "abs_error": abs_error,
                "baseline_last_week": None if np.isnan(y_last_week) else y_last_week,
                "baseline_frozen": y_frozen,
            }
        )

        records.append(
            {
                "ts": tick.ts,
                "observed": True,
                "actual": actual,
                "y_hat": y_hat,
                "model_version": active_version,
                "baseline_last_week": y_last_week,
                "baseline_frozen": y_frozen,
                "abs_error": abs_error,
            }
        )

        # drift: alert only, never touches the model
        drift_record = drift_mon.observe(tick.ts, tick.inputs)
        if drift_record is not None:
            alerts.append(drift_record)
            n_drift += 1

        # error: the only retrain trigger
        if error_mon.trigger(mae_ref) and err_mod.cooldown_passed(cfg, tick.ts, last_attempt_ts):
            n_triggers += 1
            alerts.append(
                {
                    "event": "retrain_trigger",
                    "ts": tick.ts.isoformat(),
                    "rolling_mae": error_mon.window_mae,
                    "threshold": cfg.error_factor * mae_ref,
                    "mae_ref": mae_ref,
                    "window_observed": error_mon.count,
                    "active_version": active_version,
                }
            )
            last_attempt_ts = tick.ts
            try:
                candidate = trainer.train_candidate(feature_table, cfg, now_ts=tick.ts)
            except trainer.TrainError as exc:
                events.append(
                    {"event": "training_failure", "ts": tick.ts.isoformat(), "error": str(exc)}
                )
            else:
                decision = gate.apply_gate(
                    cfg, registry, candidate, feature_table, now_ts=tick.ts
                )
                if decision.promoted:
                    n_promotions += 1
                    active_version = registry.active_version
                    versions_used.append(active_version)
                    booster = registry.load_booster()
                    mae_ref = float(registry.entry(active_version)["mae_ref"])
                    error_mon.clear()
                else:
                    n_rejections += 1

    columns = [
        "ts",
        "observed",
        "actual",
        "y_hat",
        "model_version",
        "baseline_last_week",
        "baseline_frozen",
        "abs_error",
    ]
    result = pd.DataFrame(records, columns=columns)
    return ReplaySummary(
        frame=result,
        ticks=len(result),
        observed=int(result["observed"].sum()),
        missing=int((~result["observed"]).sum()),
        drift_alerts=n_drift,
        retrain_triggers=n_triggers,
        promotions=n_promotions,
        rejections=n_rejections,
        versions_used=versions_used,
        common_metrics=compute_common_metrics(result),
    )
