# Design notes

Notes on how this is put together and why the numbers in `config.py` are what they are. Written while
building, updated where the code ended up somewhere different.

## Data

UCI Bike Sharing `hour.csv`: 17,379 hourly rows from 2011-01-01 00:00 to 2012-12-31 23:00 (731 days).
The clock over that span has 17,544 hours, so 165 hours are missing: 75 gaps, the longest 36 hours,
115 missing in 2011 and 50 in 2012. 2011 has 8,645 rows, 2012 has 8,734.

Target is `cnt` (range 1–977, mean 189.5). `casual` and `registered` add up to `cnt` in every row, so both
are dropped at ingest — after that the frame literally does not contain them. `instant` and `dteday` are
only used to order rows and build the timestamp.

Inputs: `season, yr, mnth, hr, holiday, weekday, workingday, weathersit, temp, atemp, hum, windspeed`.

## Split

- Train on 2011. That gives the initial model, v1.
- Replay 2012 hour by hour. v1 stays in the registry, frozen, as the "never retrained" baseline.
- Initial training stops at 2011-12-31 23:00 so the first replay hour's target is never in v1's training
  data.

## The hour loop

Per tick `t`, in order:

1. Replay yields the hour. Missing hours advance the clock and do nothing else.
2. Features come from `features.py`, which reads only rows with timestamp `< t` (one `searchsorted` on the
   timestamps, then everything past that index is ignored).
3. Predict with whatever version is active; also score the two baselines on the same row.
4. Log the prediction.
5. Observe the target, compute the absolute error, feed the error monitor and the drift monitor.
6. Drift check: writes an alert at most. Nothing reads those alerts except you.
7. Error check: if the trigger fires, train a candidate and run the gate.
8. Promotion: registry updated, event logged, error buffer cleared. Rejection: event logged, nothing else
   changes.

## Features

- Known at the hour: the 12 input columns.
- From the past: `cnt` at t−1, t−2, t−24, t−168; mean, max and min of observed `cnt` over the previous
  24 h and 168 h.
- Lags are matched by timestamp, not by row position. If t−1 is missing the lag is NaN (LightGBM handles
  NaN natively). Rolling windows use the observed hours inside the window only.

## Error monitor (the only trigger)

Rolling 24 h MAE of the active model over observed hours. Retrain when it is above `1.5 × mae_ref`, where
`mae_ref` is the error the active model measured on its own validation slice at training time. Needs at
least 12 observed hours in the window. 48 h cooldown from the last training attempt.

## Drift monitor (alert only)

Per weather input: the mean of the last 24 h against the daily means of the previous 28 days; alert at
|z| ≥ 3.0. The 28-day baseline starts as the last 28 days of the training window and rolls forward one day
at a time.

First version used PSI of the 24 h window against the full training year. That fires constantly on normal
data: a single day of a seasonal series is always a narrow slice of a year's distribution (it gave about
1,100 alerts for 2012, roughly daily for temperature). The z-shift on daily means is the same idea with a
matched baseline; it gives 34 alerts for the year. `psi()` is still in `drift.py` for comparing two full
distributions.

`drift.py` imports nothing from `trainer`, `gate` or `registry`. It cannot change what is deployed.

## Promotion gate

The pure rule is in `gate_decision()`. Candidate is trained on rows up to t−168 h, with its last 4 weeks
held out as a validation slice (that slice gives the candidate's `mae_ref`). It is then scored on the
observed hours of the last 168 h, which it never trained on, against the active model on the same hours:

- promote if `candidate_mae <= 0.95 × active_mae` (5% margin)
- refuse if fewer than 24 observed hours in the window
- refuse if the candidate's predictions are constant on the window
- refuse if the candidate's `trained_until` overlaps the gate window (that is a bug, and raises)

Promotions and rejections both go to `logs/registry_events.jsonl`; a rejection records both MAEs and the
threshold it missed.

## Registry

`registry/registry.json` is the source of truth:

```json
{
  "schema_version": 1,
  "active": "v12",
  "rollback_stack": ["v1", "v2", "..."],
  "previous": null,
  "models": {
    "v1": {"file": "models/v1.txt", "sha256": "...", "status": "retired",
           "trained_at": "...", "trained_until": "2011-12-31T23:00:00",
           "mae_ref": 18.18, "gate": {...}, "params": {...}}
  }
}
```

Loading rules (`Registry.load_booster`):

- only `models/v<N>.txt` under `registry/models/`; absolute paths, `..` and symlinks pointing out are
  refused
- sha256 of the file must equal the registry entry
- the file must load as a LightGBM text booster; pickle bytes and plain text are refused even when the
  hash matches
- writes are atomic, and the file is re-validated every time it is read

Rollback: `python -m bikecast rollback` pops the stack; `--to vN` goes to any version. Both are logged.
There is no automatic rollback after a promotion.

## ExtraTrees comparison

An optional benchmark, not part of the monitored system: `python -m bikecast benchmark` fits an
`ExtraTreesRegressor` (300 trees, `min_samples_leaf=2`, seed 42) on the same 2011 training rows as v1 and
scores it on 2012 without retraining. sklearn trees cannot take NaN, so missing feature values are filled
with the column median of the training rows. Results go to `reports/extratrees_predictions.csv` and
`reports/extratrees_summary.json`; the report picks up its row when those files exist. On 2012 it lands at
MAE 50.40, between frozen LightGBM (45.38) and the same-hour-last-week baseline (60.61), and well behind the
retraining system (32.85).

## Logs

Append-only JSON Lines under `logs/`: `predictions.jsonl` (one line per observed hour: model version,
prediction, actual, error, both baselines), `alerts.jsonl` (drift alerts and retrain triggers),
`registry_events.jsonl` (promotions, rejections, rollbacks, training failures).

## Tests

137 pytest tests. The ones worth knowing about:

- leakage: rewrite every row at or after t to garbage, features for t must be identical; builder output for
  sampled ticks equals a builder given only the rows before those ticks
- missing hours: 1 h, 36 h and year-boundary gaps replay without errors, no metric ever touches a missing
  target, baseline falls out of the common set only for the hours it cannot predict
- drift: a shifted window raises a drift alert and nothing else — registry unchanged, no candidate trained
- gate: constant-output and shuffled-label candidates are rejected; boundary at exactly 0.95× is tested
- promotion + rollback: a candidate that wins on a synthetic regime shift is promoted, predictions switch
  version at the trigger hour, rollback restores the earlier model exactly
- registry safety: tampered sha, path traversal, symlink out of the models dir, pickle content, garbage
  text — all refused
- report: rebuilt from artifacts, numbers match the summary

## Limits

- One dataset, one replay year. The result says nothing about other cities or other years.
- Weather is treated as known before the hour starts.
- The 5% gate margin is a fixed number, not a significance test. 30 of the 47 rejected candidates were
  actually lower-MAE than the active model; they just missed the margin.
- Drift thresholds are calibrated to this data, and drift does not act by design.
