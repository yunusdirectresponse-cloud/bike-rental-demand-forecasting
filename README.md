# Hourly Bike-Rental Demand Forecasting

A reproducible starter implementation for forecasting total bike rentals one hour ahead using the UCI Bike Sharing hourly dataset.

**Status:** implementation starter. No model metrics are claimed until the pipeline is run.

## Dataset
- Official source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- File: hour.csv from the official UCI archive.
- Target: cnt (total rentals).
- Attribution: Fanaee-T and Gama (2014), *Event labeling combining ensemble detectors and background knowledge*, Progress in Artificial Intelligence.

## Forecast design
This is a one-hour-ahead, one-step forecast using calendar variables and historical demand lags. Weather fields are excluded because future observed weather may not be available at forecast time. casual and registered are excluded because they sum directly to cnt and would leak the target. Lag and rolling features are shifted so the target row cannot contribute to its own predictors. Evaluation is chronological, not random.

## Quick start
Python 3.10 or newer:

    python -m venv .venv
    pip install -r requirements.txt
    python -m src.download_data
    python -m src.train
    pytest -q

The pipeline writes metrics.json, test_predictions.csv and model_comparison.csv to reports/, plus a fitted model under models/. These files are generated locally; no scores are fabricated or committed.

## Models and metrics
Compare a persistence baseline (previous hour), Ridge regression, Random Forest and HistGradientBoosting. Validation MAE selects the candidate; the test period is held back. Report MAE, RMSE and mean prediction error (bias).

## Scope and limitations
The target is system-wide demand, not station-level demand. This one-step setup assumes the previous hour's actual count is available. It is not a recursive multi-hour forecast or a production service. The UCI data represents Washington, D.C. in 2011-2012, so transfer to another city or current operations is not guaranteed.

## Reproducibility
The downloader records the official source URL and SHA-256 checksums. Raw data and generated results remain local and are excluded from Git.

## References
- UCI Bike Sharing Dataset: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- Fanaee-T, H. and Gama, J. (2014). https://doi.org/10.1007/s13748-013-0040-3
- scikit-learn documentation: https://scikit-learn.org/stable/
