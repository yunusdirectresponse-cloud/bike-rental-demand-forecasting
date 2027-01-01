"""Trains a LightGBM candidate on data up to now - back_off_hours (168 by default).

Inside the allowed range the last `validation_weeks` are held out, and the candidate's
`mae_ref` is its MAE on that slice, so it is measured on rows the model did not fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import features, metrics
from .config import Config


class TrainError(RuntimeError):
    """Not enough history (or the wrong table) to train a candidate."""


def lgb_params(cfg: Config) -> dict:
    return {
        "objective": cfg.objective,
        "num_leaves": cfg.num_leaves,
        "learning_rate": cfg.learning_rate,
        "min_data_in_leaf": cfg.min_child_samples,
        "num_threads": cfg.num_threads,
        "seed": cfg.seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }


@dataclass
class Candidate:
    booster: object
    trained_until: pd.Timestamp
    mae_ref: float
    params: dict
    n_train: int
    n_val: int
    train_start: pd.Timestamp | None = None
    val_start: pd.Timestamp | None = None

    def predict_rows(self, frame: pd.DataFrame, cfg: Config) -> np.ndarray:
        cols = features.feature_columns(cfg)
        return np.asarray(self.booster.predict(frame[cols]), dtype="float64")


def _check_columns(feature_table: pd.DataFrame, cfg: Config) -> None:
    need = ["ts", "cnt", *features.feature_columns(cfg)]
    missing = [c for c in need if c not in feature_table.columns]
    if missing:
        raise TrainError(f"feature table is missing columns: {missing[:5]}…")


def train_candidate(
    feature_table: pd.DataFrame,
    cfg: Config,
    *,
    now_ts,
    back_off_hours: int | None = None,
) -> Candidate:
    """Fit a candidate using rows up to now - back_off_hours; validate on the last weeks."""
    _check_columns(feature_table, cfg)
    cols = features.feature_columns(cfg)
    back_off = cfg.gate_window_hours if back_off_hours is None else int(back_off_hours)
    cutoff = pd.Timestamp(now_ts) - pd.Timedelta(hours=back_off)

    rows = feature_table[feature_table["ts"] <= cutoff].sort_values("ts").reset_index(drop=True)
    if len(rows) < 2:
        raise TrainError(f"no training rows at or before {cutoff}")

    val_start = rows["ts"].max() - pd.Timedelta(weeks=cfg.validation_weeks) + pd.Timedelta(hours=1)
    train_rows = rows[rows["ts"] < val_start]
    val_rows = rows[rows["ts"] >= val_start]
    if len(val_rows) == 0 or len(train_rows) < 10:
        raise TrainError(
            f"split too small at {cutoff}: {len(train_rows)} train rows, {len(val_rows)} validation rows"
        )

    import lightgbm as lgb

    params = lgb_params(cfg)
    train_set = lgb.Dataset(train_rows[cols], label=train_rows["cnt"].to_numpy(dtype="float64"))
    booster = lgb.train(params, train_set, num_boost_round=int(cfg.n_estimators))

    val_pred = booster.predict(val_rows[cols])
    mae_ref = metrics.mae(val_rows["cnt"], val_pred)

    return Candidate(
        booster=booster,
        trained_until=pd.Timestamp(rows["ts"].max()),
        mae_ref=float(mae_ref),
        params=params,
        n_train=int(len(train_rows)),
        n_val=int(len(val_rows)),
        train_start=pd.Timestamp(rows["ts"].min()),
        val_start=pd.Timestamp(val_rows["ts"].min()),
    )


def promote_initial_model(cfg: Config, registry, feature_table: pd.DataFrame) -> tuple[str, Candidate]:
    """Train v1 on everything before the replay starts and put it in the registry.

    The cutoff is the last hour before `replay_start`, so the first replay hour's
    target is never in v1's training data.
    """
    last_training_hour = pd.Timestamp(cfg.replay_start) - pd.Timedelta(hours=1)
    candidate = train_candidate(
        feature_table,
        cfg,
        now_ts=last_training_hour,
        back_off_hours=0,
    )
    version = registry.promote(
        candidate.booster,
        trained_until=candidate.trained_until,
        mae_ref=candidate.mae_ref,
        params=candidate.params,
        gate={
            "promoted_on": "initial",
            "val_start": str(candidate.val_start),
            "val_rows": candidate.n_val,
            "train_rows": candidate.n_train,
        },
        trained_at=cfg.replay_start,
        reason="initial model trained on 2011",
    )
    return version, candidate
