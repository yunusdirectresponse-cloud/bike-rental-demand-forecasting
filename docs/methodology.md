# Methodology

## Forecast question
Estimate total system rentals in hour t using information available before hour t starts. Station-level demand is outside scope.

## Data handling
Download the official UCI archive, preserve the raw CSV, and record SHA-256 checksums. Parse date and hour into timestamps, sort chronologically, check duplicates and missing hours, and validate non-negative counts. The loader raises an error on duplicate timestamps so they can be investigated.

## Leakage controls
The dataset's casual and registered counts sum to cnt, so both are excluded. Weather fields are excluded because future observed weather may not be available when the forecast is issued. Calendar features and shifted historical demand features are used instead.

## Evaluation
Use chronological 70% train, 15% validation and 15% test partitions. Select between Ridge, Random Forest and HistGradientBoosting using validation MAE. Refit the selected model on train plus validation, then evaluate once on the held-out test set. Compare with a persistence forecast using the previous hour's count. Report MAE, RMSE and mean prediction error.

## Limitations
This is a one-step-ahead design and assumes the previous hour's actual count is known. It does not implement recursive multi-hour forecasting, station-level allocation or production deployment. The dataset represents Washington, D.C. in 2011-2012; transfer to other locations or current demand must not be assumed.
