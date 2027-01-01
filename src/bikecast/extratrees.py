"""ExtraTrees comparison model: trained once on 2011, never retrained.

Same feature table and same 2011 split as v1, so it sits next to the frozen v1
benchmark in the report. sklearn trees cannot take NaN, so missing feature values are
filled with the training median of their column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import features, metrics
from .config import Config


class ExtraTreesError(RuntimeError):
    """The benchmark could not be trained."""


@dataclass
class ExtraTreesModel:
    model: object
    columns: list[str]
    median: pd.Series
    mae_ref: float
    n_train: int
    val_start: pd.Timestamp

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.columns].fillna(self.median).to_numpy(dtype="float64")
        return np.asarray(self.model.predict(x), dtype="float64")


def train_extratrees(feature_table: pd.DataFrame, cfg: Config, n_estimators: int = 300) -> ExtraTreesModel:
    """Fit ExtraTreesRegressor on 2011 rows, holding out the same validation slice as v1."""
    from sklearn.ensemble import ExtraTreesRegressor

    cols = features.feature_columns(cfg)
    missing = [c for c in ["ts", "cnt", *cols] if c not in feature_table.columns]
    if missing:
        raise ExtraTreesError(f"feature table is missing columns: {missing[:5]}")

    cutoff = pd.Timestamp(cfg.replay_start) - pd.Timedelta(hours=1)
    rows = feature_table[feature_table["ts"] <= cutoff].sort_values("ts")
    if len(rows) < 100:
        raise ExtraTreesError(f"not enough rows at or before {cutoff}")
    val_start = rows["ts"].max() - pd.Timedelta(weeks=cfg.validation_weeks) + pd.Timedelta(hours=1)
    train_rows = rows[rows["ts"] < val_start]
    val_rows = rows[rows["ts"] >= val_start]

    median = train_rows[cols].median(axis=0)
    median = median.fillna(0.0)
    x_train = train_rows[cols].fillna(median).to_numpy(dtype="float64")
    model = ExtraTreesRegressor(
        n_estimators=int(n_estimators),
        min_samples_leaf=2,
        random_state=cfg.seed,
        n_jobs=2,
    )
    model.fit(x_train, train_rows["cnt"].to_numpy(dtype="float64"))
    val_pred = model.predict(val_rows[cols].fillna(median).to_numpy(dtype="float64"))
    mae_ref = metrics.mae(val_rows["cnt"], val_pred)

    return ExtraTreesModel(
        model=model,
        columns=cols,
        median=median,
        mae_ref=float(mae_ref),
        n_train=int(len(train_rows)),
        val_start=pd.Timestamp(val_rows["ts"].min()),
    )


def predict_2012(et: ExtraTreesModel, feature_table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One prediction per observed 2012 row."""
    rows = feature_table[feature_table["ts"] >= pd.Timestamp(cfg.replay_start)].reset_index(drop=True)
    return pd.DataFrame(
        {"ts": rows["ts"].to_numpy(), "actual": rows["cnt"].to_numpy(dtype="float64"), "y_hat_et": et.predict(rows)}
    )


def benchmark_rows(preds: pd.DataFrame, replay_predictions: pd.DataFrame | None) -> pd.DataFrame:
    """Prediction rows on the common hours of the replay (or all rows if there is no replay)."""
    if replay_predictions is None:
        return preds.dropna(subset=["actual", "y_hat_et"]).reset_index(drop=True)
    replay = replay_predictions
    mask = (
        replay["observed"]
        & replay["actual"].notna()
        & replay["y_hat"].notna()
        & replay["baseline_last_week"].notna()
        & replay["baseline_frozen"].notna()
    )
    common_ts = replay.loc[mask, "ts"]
    merged = preds[preds["ts"].isin(set(common_ts))].reset_index(drop=True)
    return merged
