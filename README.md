# Hourly Bike-Rental Demand Forecasting

A reproducible starter implementation for the Week 1 AI project plan. It forecasts total system rentals one hour ahead using the UCI Bike Sharing hourly dataset.

**Status:** code scaffold and methodology are published. No model performance result is claimed until the pipeline is run.

## Dataset
Official source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset  
Use the hourly file (hour.csv); target is cnt. The downloader stores the raw archive locally and records SHA-256 checksums.

## Forecast design and leakage controls
Use calendar features and historical demand available before the target hour. Do not use casual or registered because they sum to cnt. Do not use weather observed during the target hour because it is not available when the forecast is issued. Lag and rolling features are shifted so the target row cannot contribute to its own predictors.

## Evaluation plan
The final test window is **1 July through 31 December 2012**. It is held back until model selection is complete. Three expanding validation folds are used before the test window. Compare Ridge, Random Forest and histogram-based gradient boosting with simple baselines: last hour, same hour yesterday (t-24), and same hour last week (t-168). Report MAE, RMSE, WAPE and mean signed error. No random train/test split is used.

## Run
Python 3.10 or newer:

    python -m venv .venv
    pip install -r requirements.txt
    python -m src.download_data
    python -m src.train
    pytest -q

The training script writes metrics, fold-level scores, predictions and a fitted model locally. Generated data and results are excluded from Git. Do not report scores until you have run the code.

## Scope and limitations
This is a one-step, system-wide forecast. It assumes the previous hour's actual count is available when a forecast is issued. It does not implement recursive multi-hour prediction, station-level allocation, live feeds or automated fleet decisions. The source data is from Washington, D.C. in 2011-2012; performance cannot be assumed to transfer to another city or present-day demand.

## Repository structure
- src/download_data.py: official UCI download and checksum manifest
- src/features.py: timestamp validation and leakage-aware lag features
- src/train.py: expanding-fold validation and fixed chronological test
- tests/: feature leakage checks
- docs/methodology.md: modelling and evaluation notes

## References
- UCI Machine Learning Repository, Bike Sharing Dataset: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- Fanaee-T, H. and Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. https://doi.org/10.1007/s13748-013-0040-3
- scikit-learn documentation: https://scikit-learn.org/stable/
