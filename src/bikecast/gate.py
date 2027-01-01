"""Promotion gate.

Both models are scored on the observed hours of the last gate_window_hours ending at
now_ts, a window the candidate never trained on. It is promoted only if its MAE is at
most promotion_margin times the active model's. gate_decision() is the pure rule;
apply_gate() scores, decides, then promotes in the registry or logs a rejection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import features, metrics
from .config import Config
from .registry import Registry

CONSTANT_STD = 1e-6


class GateError(RuntimeError):
    """The gate was asked to compare something it must not."""


@dataclass
class GateDecision:
    promoted: bool
    reason: str
    candidate_mae: float | None
    active_mae: float | None
    window_observed: int
    gain: float | None = None  # 1 - candidate_mae / active_mae
    version: str | None = None


def gate_decision(
    *,
    candidate_mae: float | None,
    active_mae: float | None,
    candidate_std: float | None,
    window_observed: int,
    cfg: Config,
) -> GateDecision:
    """The pure promotion rule. No I/O, no state."""
    def reject(reason: str) -> GateDecision:
        return GateDecision(
            promoted=False,
            reason=reason,
            candidate_mae=candidate_mae,
            active_mae=active_mae,
            window_observed=int(window_observed),
        )

    if window_observed < cfg.gate_min_observed:
        return reject(
            f"only {window_observed} observed hours in the gate window (need {cfg.gate_min_observed})"
        )
    if candidate_mae is None or not np.isfinite(candidate_mae):
        return reject("candidate has no finite score on the gate window")
    if active_mae is None or not np.isfinite(active_mae) or active_mae <= 0:
        return reject("active model has no usable score on the gate window")
    if candidate_std is None or not np.isfinite(candidate_std) or candidate_std < CONSTANT_STD:
        return reject("candidate predictions are constant on the gate window")

    gain = float(1.0 - candidate_mae / active_mae)
    if candidate_mae <= cfg.promotion_margin * active_mae:
        return GateDecision(
            promoted=True,
            reason=(
                f"candidate MAE {candidate_mae:.2f} vs active {active_mae:.2f} "
                f"on {window_observed} hours (gain {gain:.1%}, margin {cfg.promotion_margin})"
            ),
            candidate_mae=candidate_mae,
            active_mae=active_mae,
            window_observed=int(window_observed),
            gain=gain,
        )
    return GateDecision(
        promoted=False,
        reason=(
            f"candidate MAE {candidate_mae:.2f} did not beat active {active_mae:.2f} "
            f"by the margin (needs <= {cfg.promotion_margin * active_mae:.2f})"
        ),
        candidate_mae=candidate_mae,
        active_mae=active_mae,
        window_observed=int(window_observed),
        gain=gain,
    )


def gate_window(feature_table: pd.DataFrame, cfg: Config, now_ts) -> pd.DataFrame:
    now = pd.Timestamp(now_ts)
    start = now - pd.Timedelta(hours=cfg.gate_window_hours - 1)
    window = feature_table[(feature_table["ts"] >= start) & (feature_table["ts"] <= now)]
    return window.sort_values("ts").reset_index(drop=True)


def apply_gate(
    cfg: Config,
    registry: Registry,
    candidate,
    feature_table: pd.DataFrame,
    *,
    now_ts,
) -> GateDecision:
    """Score the candidate against the active model on the recent window, then act."""
    now = pd.Timestamp(now_ts)
    window_start = now - pd.Timedelta(hours=cfg.gate_window_hours - 1)

    if pd.Timestamp(candidate.trained_until) > window_start - pd.Timedelta(hours=1):
        raise GateError(
            f"candidate trained until {candidate.trained_until}, overlapping the gate window from {window_start}"
        )
    if registry.active_version is None:
        raise GateError("no active model to compare against")

    window = gate_window(feature_table, cfg, now)
    cols = features.feature_columns(cfg)

    candidate_mae = candidate_std = active_mae = None
    if len(window) > 0:
        cand_pred = candidate.predict_rows(window, cfg)
        active_booster = registry.load_booster()
        active_pred = np.asarray(active_booster.predict(window[cols]), dtype="float64")
        candidate_mae = metrics.mae(window["cnt"], cand_pred)
        active_mae = metrics.mae(window["cnt"], active_pred)
        candidate_std = float(np.std(cand_pred))

    decision = gate_decision(
        candidate_mae=candidate_mae,
        active_mae=active_mae,
        candidate_std=candidate_std,
        window_observed=len(window),
        cfg=cfg,
    )

    if decision.promoted:
        gate_info = {
            "active_mae": active_mae,
            "candidate_mae": candidate_mae,
            "gain": decision.gain,
            "window_observed": int(len(window)),
            "window_start": str(window_start),
            "window_end": str(now),
            "margin": cfg.promotion_margin,
        }
        decision.version = registry.promote(
            candidate.booster,
            trained_until=candidate.trained_until,
            mae_ref=candidate.mae_ref,
            params=candidate.params,
            gate=gate_info,
            trained_at=now,
            reason=decision.reason,
        )
    else:
        registry.log_rejection(
            candidate_mae=candidate_mae,
            active_mae=active_mae,
            window_hours=int(len(window)),
            reason=decision.reason,
            trained_until=candidate.trained_until,
        )
    return decision
