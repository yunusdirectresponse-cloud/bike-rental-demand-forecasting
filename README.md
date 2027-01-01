# bikecast

Next-hour bike demand forecaster for the UCI Bike Sharing hourly dataset (Washington, D.C., 2011–2012).
It scores the model one hour at a time, watches its input drift and its own error, retrains when the error
gets bad, and promotes a candidate only if the candidate beats the running model on the last week of data it
has never seen.

CPU only. The full 2012 replay runs in about 45 seconds at roughly 200 MB peak memory.

## Result on 2012

Replay: 8,784 clock hours (8,734 observed, 50 missing). Scored on the 8,684 hours where all three predictors
have a value:

| | MAE | RMSE | bias |
|---|---:|---:|---:|
| This system (12 versions over the year) | 32.85 | 53.75 | −7.54 |
| LightGBM trained on 2011, never retrained | 45.38 | 78.94 | −21.75 |
| Same hour last week | 60.61 | 103.99 | −0.16 |
| ExtraTrees, same 2011 rows, never retrained | 50.40 | 87.73 | −21.25 |

58 retrain triggers → 11 promotions (v1 to v12) and 47 rejections. 34 drift alerts were logged; none of them
touched the model.

The report (`reports/backtest_report.md`) has the by-month and by-hour tables, the promotion log, the full
rejection list, and the days where retraining did not help. It also carries an ExtraTrees comparison trained
on the same 2011 rows and never retrained (MAE 50.40), behind both the system and the frozen LightGBM.

## Getting started

Python 3.12.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py          # downloads hour.csv into data/raw/ and checks its sha256
python -m bikecast replay --fresh        # trains v1 on 2011, replays 2012, writes logs/ and reports/
python -m bikecast benchmark             # ExtraTrees comparison: train on 2011, score on 2012
python -m bikecast report                # rebuilds reports/backtest_report.md from the replay artifacts
python -m pytest                         # 137 tests
```

Other commands:

```bash
python -m bikecast status                # active version, versions table, promotion/rejection counts
python -m bikecast rollback              # back to the version before the active one
python -m bikecast rollback --to v3      # any version in the registry
python -m bikecast replay --start "2012-03-01 00:00" --end "2012-03-15 23:00"
```

## How it works

- **Replay.** 2012 is walked one hour at a time. A missing hour advances the clock but produces no
  prediction and no score.
- **Features.** Known at the hour (calendar + weather columns) plus the target's history strictly before
  the hour: lags 1, 2, 24 and 168 hours, and mean/max/min over the previous 24 and 168 hours. Lags are
  matched by timestamp, so a missing hour leaves NaN rather than shifting values.
- **Error monitor.** Rolling 24-hour MAE of the active model. Trigger retraining when it is above 1.5× the
  model's fit-time reference error, with at least 12 observed hours in the window and a 48-hour cooldown.
- **Trainer + gate.** A candidate is trained on rows up to t−168 only (the last 4 weeks of that are held
  out to measure its own reference error). It is scored against the active model on the last 168 hours,
  which it never saw. Promoted if its MAE is at most 0.95× the active model's, on the same hours.
- **Drift monitor.** Each weather input's trailing 24 h mean against the daily means of the previous 28
  days; |z| ≥ 3 writes an alert. It only logs. The drift module cannot import the trainer or the registry.
- **Registry.** `registry/registry.json` is the source of truth: active version, rollback stack, per-version
  file path, sha256, status, metrics. Models are LightGBM text files under `registry/models/` and are only
  loaded if their sha256 matches the registry. No pickle anywhere.
- **Logs.** JSON Lines: `logs/predictions.jsonl`, `logs/alerts.jsonl`, `logs/registry_events.jsonl`.

## Layout

```
data/raw/hour.csv                  raw UCI file, sha256 checked on every load
scripts/download_data.py           fetch hour.csv from UCI
src/bikecast/
  config.py                        paths, thresholds, windows, seed
  schema.py                        column contract, forbidden columns
  ingest.py                        verified load, hourly clock, gap report
  features.py                      lags and rolling features from history < t
  replay.py                        the simulated live clock (resumable cursor)
  baselines.py                     same-hour-last-week, frozen-model wrapper
  metrics.py                       MAE / RMSE / bias, rolling window MAE
  backtest.py                      replay a window, score predictors on common hours
  trainer.py                       LightGBM candidate on data <= t-168
  gate.py                          promotion rule and action
  registry.py                      registry.json, safe model load, promote/rollback, status
  drift.py                         input drift monitor (alert only)
  error_monitor.py                 rolling error + retrain trigger
  extratrees.py                    ExtraTrees comparison model (2011 train, scored on 2012)
  monitor.py                       the hour loop wiring all of it together
  report.py                        builds reports/backtest_report.md
  cli.py, __main__.py              python -m bikecast ...
tests/                             pytest suite (137 tests)
DESIGN.md                          design notes
reports/backtest_report.md         the run report
```

## Notes

- Single-step, system-wide forecast: one number for all stations, one hour ahead.
- Weather columns are treated as known before the hour starts. That is the dataset's convention; a live
  deployment would need a forecast and that assumption would need revisiting.
- The same-hour-last-week baseline has no value when t−168 is one of the missing hours, so the common set
  is 50 hours smaller than the observed set.
- Rollback is manual. There is no automatic rollback after a bad promotion.
- Data source: UCI Machine Learning Repository, Bike Sharing Dataset (275).
