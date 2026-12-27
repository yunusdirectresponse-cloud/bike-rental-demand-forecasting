# Methodology

## Forecast question
Estimate total system rentals in hour t using information available before hour t starts. Station-level demand is outside scope. The forecast is intended as a planning signal for a human operator.

## Data handling
Download the official UCI Bike Sharing archive, preserve the raw CSV, and record SHA-256 checksums. Parse date and hour into timestamps, sort chronologically, check duplicates and missing hours, and validate non-negative counts. The loader raises an error on duplicate timestamps so they can be investigated.

## Leakage controls and predictors
The dataset's casual and registered counts sum to cnt, so both are excluded. Weather fields observed during the target hour are excluded because they are unavailable at forecast issue time. Calendar predictors include hour, weekday, month, season, holiday, working-day status, weekend and year. Demand history includes t-1, t-24 and t-168 lags and rolling means ending at t-1. Ridge uses one-hot encoding for calendar fields and scaling for numeric history; tree models use the same feature set without requiring scaling.

## Validation and final test
The final test window is 1 July through 31 December 2012. It is not used for model selection. Before it, use three expanding validation folds: train before September 2011 and validate September-October 2011; train before January 2012 and validate January-February 2012; train before April 2012 and validate April-June 2012. Compare Ridge, Random Forest and HistGradientBoosting using mean validation MAE. Compare each fold and final test with three simple forecasts: last hour (t-1), same hour yesterday (t-24) and same hour last week (t-168).

## Metrics and reporting
Report MAE, RMSE, WAPE and mean signed error. Inspect errors by month and demand segment before drawing operational conclusions. Negative predictions should be clipped to zero only for the user-facing demonstration, while retaining raw predictions for metric calculation. If no model improves on the best seasonal-naive baseline, use the baseline rather than claiming the model is useful.

## Limitations
This is a one-step-ahead design and assumes the previous hour's actual count is known when a forecast is issued. It does not implement recursive multi-hour forecasting, station-level allocation or production deployment. The dataset represents Washington, D.C. in 2011-2012; transfer to another city or current demand must be evaluated separately.
