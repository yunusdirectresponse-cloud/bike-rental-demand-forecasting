"""Chronological model comparison and held-out test evaluation."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, load_hourly_data, make_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def score(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mean_error_prediction_minus_actual": float(np.mean(predicted - actual)),
    }


def split_chronologically(data):
    n = len(data)
    train_end, valid_end = int(n * 0.70), int(n * 0.85)
    return data.iloc[:train_end], data.iloc[train_end:valid_end], data.iloc[valid_end:]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Run python -m src.download_data first")
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    data = make_features(load_hourly_data(DATA_PATH))
    train, valid, test = split_chronologically(data)
    xcols = FEATURE_COLUMNS
    candidates = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=20,
            l2_regularization=1.0, random_state=42
        ),
    }

    validation = {}
    for name, model in candidates.items():
        model.fit(train[xcols], train["cnt"])
        validation[name] = score(valid["cnt"], model.predict(valid[xcols]))
    validation["persistence_lag_1"] = score(valid["cnt"], valid["lag_1"].to_numpy())

    selected_name = min(candidates, key=lambda name: validation[name]["mae"])
    selected = candidates[selected_name]
    train_valid = pd.concat([train, valid])
    selected.fit(train_valid[xcols], train_valid["cnt"])

    predictions = selected.predict(test[xcols])
    result = score(test["cnt"], predictions)
    result.update({
        "selected_model": selected_name,
        "test_rows": int(len(test)),
        "test_start": str(test.index.min()),
        "test_end": str(test.index.max()),
        "validation_metrics": validation,
        "persistence_baseline": score(test["cnt"], test["lag_1"].to_numpy()),
    })
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({
        "timestamp": test.index,
        "actual_cnt": test["cnt"].to_numpy(),
        "predicted_cnt": predictions,
        "persistence_prediction": test["lag_1"].to_numpy(),
    }).to_csv(REPORTS / "test_predictions.csv", index=False)
    pd.DataFrame(validation).T.to_csv(REPORTS / "model_comparison.csv", index_label="model")
    joblib.dump(selected, MODELS / "selected_model.joblib")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
