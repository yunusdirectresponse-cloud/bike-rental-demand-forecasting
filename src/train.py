"""Chronological evaluation aligned with the Week 1 project plan."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURE_COLUMNS, load_hourly_data, make_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
TEST_START = pd.Timestamp("2012-07-01")
CATEGORICAL = [
    "hour", "dayofweek", "month", "season", "holiday",
    "workingday", "is_weekend", "yr",
]
NUMERIC = [
    "lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168",
]


def score(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape": float(np.abs(actual - predicted).sum() / max(np.abs(actual).sum(), 1) * 100),
        "mean_signed_error": float(np.mean(predicted - actual)),
    }


def expanding_folds(data):
    """Three expanding validation folds, all before the fixed final test."""
    boundaries = [
        ("2011-09-01", "2011-11-01"),
        ("2012-01-01", "2012-03-01"),
        ("2012-04-01", "2012-07-01"),
    ]
    for train_end, valid_end in boundaries:
        train = data.loc[data.index < pd.Timestamp(train_end)]
        valid = data.loc[
            (data.index >= pd.Timestamp(train_end))
            & (data.index < pd.Timestamp(valid_end))
        ]
        if train.empty or valid.empty:
            raise ValueError(f"Empty time fold: {train_end} to {valid_end}")
        yield train, valid


def baselines(frame):
    return {
        "last_hour": frame["lag_1"].to_numpy(),
        "same_hour_yesterday": frame["lag_24"].to_numpy(),
        "same_hour_last_week": frame["lag_168"].to_numpy(),
    }


def build_models():
    ridge_preprocessor = ColumnTransformer(
        transformers=[
            ("calendar", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("history", StandardScaler(), NUMERIC),
        ]
    )
    return {
        "ridge": make_pipeline(ridge_preprocessor, Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=20,
            l2_regularization=1.0, random_state=42
        ),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Run python -m src.download_data first")
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    data = make_features(load_hourly_data(DATA_PATH))
    development = data.loc[data.index < TEST_START]
    test = data.loc[data.index >= TEST_START]
    if development.empty or test.empty:
        raise ValueError("Expected data before and after the July 2012 test boundary")

    candidates = build_models()
    fold_scores = {name: [] for name in candidates}
    for train, valid in expanding_folds(development):
        for name, model in candidates.items():
            model.fit(train[FEATURE_COLUMNS], train["cnt"])
            prediction = model.predict(valid[FEATURE_COLUMNS])
            fold_scores[name].append(score(valid["cnt"], prediction))
        for baseline_name, prediction in baselines(valid).items():
            fold_scores.setdefault(baseline_name, []).append(
                score(valid["cnt"], prediction)
            )

    mean_validation_mae = {
        name: float(np.mean([item["mae"] for item in scores]))
        for name, scores in fold_scores.items()
    }
    selected_name = min(candidates, key=lambda name: mean_validation_mae[name])

    selected = candidates[selected_name]
    selected.fit(development[FEATURE_COLUMNS], development["cnt"])
    predictions = selected.predict(test[FEATURE_COLUMNS])

    result = score(test["cnt"], predictions)
    result.update({
        "selected_model": selected_name,
        "test_start": str(test.index.min()),
        "test_end": str(test.index.max()),
        "test_rows": int(len(test)),
        "validation_fold_scores": fold_scores,
        "mean_validation_mae": mean_validation_mae,
        "test_baselines": {
            name: score(test["cnt"], prediction)
            for name, prediction in baselines(test).items()
        },
        "test_note": "July-December 2012 chronological holdout; not used for model selection.",
    })

    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({
        "timestamp": test.index,
        "actual_cnt": test["cnt"].to_numpy(),
        "predicted_cnt": predictions,
        "last_hour": test["lag_1"].to_numpy(),
        "same_hour_yesterday": test["lag_24"].to_numpy(),
        "same_hour_last_week": test["lag_168"].to_numpy(),
    }).to_csv(REPORTS / "test_predictions.csv", index=False)
    pd.DataFrame([
        {"model": name, "fold": index + 1, **metrics}
        for name, scores in fold_scores.items()
        for index, metrics in enumerate(scores)
    ]).to_csv(REPORTS / "fold_metrics.csv", index=False)
    joblib.dump(selected, MODELS / "selected_model.joblib")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
