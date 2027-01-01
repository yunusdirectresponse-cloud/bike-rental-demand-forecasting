# bikecast: 2012 replay report

On the 8,684 hours of 2012 where every predictor has a value, the system ran at MAE 32.85 against 45.38 for the model that is never retrained (v1) and 60.61 for the same hour last week: 27.6% and 45.8% lower respectively. That came from 58 retrain triggers, of which 11 became promotions and 47 were rejected, plus 34 drift alerts that changed nothing.

## What was replayed

- Dataset: UCI Bike Sharing `hour.csv`, 2011–2012, 17,379 hourly rows. The model starts as v1, trained on 2011 (8,645 rows).
- The simulated stream replays 2012 hour by hour: 8,784 ticks, 8,734 observed hours and 50 missing hours (no inputs, no prediction, no score).
- Retrain trigger: rolling 24 h MAE of the active model above 1.50× its fit-time `mae_ref`, with at least 12 observed hours in the window and a 48 h cooldown.
- Promotion gate: a candidate trained only on rows up to t−168 h must beat the active model's MAE on the observed hours of the last 168 h by a factor of 0.95 (a 5% margin), on the same hours, with a minimum of 24 observed hours in the window.
- Drift monitor: each weather input's trailing 24 h mean against the daily means of the last 28 days, alert at |z| ≥ 3.0; it writes alerts only and cannot call the trainer or the registry.
- Common hours: 8,684 of 8,734 observed hours — the observed hours where the active model, the frozen model and the same-hour-last-week baseline all have a value.
- Cost of the run: 47.8 s wall clock, 194 MB peak RSS, CPU only.

## Overall comparison

| Predictor | Hours | MAE | RMSE | Bias | Hours the system beats it |
| :--- | ---: | ---: | ---: | ---: | ---: |
| System (active model as it ran) | 8,684 | 32.85 | 53.75 | -7.54 | — |
| Frozen v1 (never retrained) | 8,684 | 45.38 | 78.94 | -21.75 | 52.8% |
| Same hour last week | 8,684 | 60.61 | 103.99 | -0.16 | 66.6% |
| ExtraTrees (trained on 2011, never retrained) | 8,684 | 50.40 | 87.73 | -21.25 | 60.5% |

Bias is the mean of prediction minus actual (negative = under-predicting). The system's error is lower than the frozen model's on 52.8% of hours (equal on 13.3% — the hours while v1 itself was active) and lower than the same-hour-last-week baseline's on 66.6% of hours. The ExtraTrees comparison uses the same 2011 training rows and features and is never retrained; its MAE is 50.40 on 8,684 of those hours.

## By month

| Month | Hours | System MAE | Frozen v1 MAE | Last-week MAE | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 2012-01 | 737 | 21.64 | 21.64 | 51.71 | better than both |
| 2012-02 | 689 | 22.69 | 22.62 | 46.38 | not better than frozen v1 |
| 2012-03 | 741 | 37.61 | 39.16 | 65.42 | better than both |
| 2012-04 | 716 | 42.79 | 43.92 | 69.45 | better than both |
| 2012-05 | 744 | 39.64 | 49.29 | 56.74 | better than both |
| 2012-06 | 720 | 39.02 | 53.58 | 58.21 | better than both |
| 2012-07 | 744 | 37.34 | 55.79 | 64.21 | better than both |
| 2012-08 | 744 | 29.69 | 56.08 | 42.22 | better than both |
| 2012-09 | 720 | 34.92 | 69.28 | 61.75 | better than both |
| 2012-10 | 708 | 37.25 | 65.41 | 67.09 | better than both |
| 2012-11 | 681 | 28.98 | 37.31 | 79.81 | better than both |
| 2012-12 | 740 | 22.33 | 29.70 | 65.47 | better than both |

Months where the system was not better than at least one baseline: 2012-02: system 22.69 vs frozen v1 22.62, last week 46.38.

## By hour of day

| Hour | Hours | System MAE | Frozen v1 MAE | Last-week MAE |
| :--- | ---: | ---: | ---: | ---: |
| 00 | 364 | 17.11 | 20.92 | 23.07 |
| 01 | 362 | 9.69 | 10.68 | 15.67 |
| 02 | 360 | 6.64 | 6.68 | 11.01 |
| 03 | 346 | 4.87 | 5.41 | 6.04 |
| 04 | 352 | 3.08 | 3.08 | 3.29 |
| 05 | 362 | 6.21 | 7.63 | 7.27 |
| 06 | 362 | 17.79 | 22.34 | 23.75 |
| 07 | 362 | 43.44 | 65.37 | 70.15 |
| 08 | 362 | 65.61 | 119.49 | 95.47 |
| 09 | 362 | 36.25 | 39.39 | 55.70 |
| 10 | 362 | 33.77 | 42.72 | 47.94 |
| 11 | 362 | 33.09 | 42.13 | 61.94 |
| 12 | 362 | 40.47 | 51.64 | 80.67 |
| 13 | 364 | 41.20 | 55.99 | 86.07 |
| 14 | 364 | 38.67 | 52.94 | 86.16 |
| 15 | 364 | 40.74 | 48.65 | 91.69 |
| 16 | 364 | 46.67 | 56.44 | 101.01 |
| 17 | 364 | 90.19 | 151.14 | 142.70 |
| 18 | 364 | 72.18 | 127.14 | 130.88 |
| 19 | 364 | 43.26 | 55.35 | 96.82 |
| 20 | 364 | 28.67 | 31.73 | 71.56 |
| 21 | 364 | 25.23 | 24.95 | 58.43 |
| 22 | 364 | 22.76 | 23.77 | 47.22 |
| 23 | 364 | 18.20 | 19.63 | 34.52 |

Hours where the system's MAE is not below the frozen model's: 04:00 (system 3.085 vs frozen 3.083); 21:00 (system 25.230 vs frozen 24.951) — ties to within a third of a unit on MAEs of a few units to ~25; every other hour is lower, and the same-hour-last-week baseline is beaten at all 24 hours.

## Versions and what each was active for

| Version | Active from | Active to | Hours | MAE (active) | Frozen v1 MAE (same hours) | Last-week MAE (same hours) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 2012-01-01 00:00 | 2012-02-18 15:00 | 1,159 | 21.52 | 21.52 | 45.74 |
| v2 | 2012-02-18 16:00 | 2012-04-07 12:00 | 1,164 | 35.55 | 36.30 | 62.60 |
| v3 | 2012-04-07 13:00 | 2012-04-20 17:00 | 314 | 44.91 | 46.96 | 47.10 |
| v4 | 2012-04-20 18:00 | 2012-05-16 19:00 | 626 | 40.91 | 45.11 | 77.38 |
| v5 | 2012-05-16 20:00 | 2012-06-11 18:00 | 623 | 42.45 | 56.29 | 64.92 |
| v6 | 2012-06-11 19:00 | 2012-07-11 01:00 | 703 | 35.06 | 47.70 | 53.85 |
| v7 | 2012-07-11 02:00 | 2012-07-22 15:00 | 278 | 38.19 | 57.48 | 75.09 |
| v8 | 2012-07-22 16:00 | 2012-08-19 18:00 | 675 | 30.22 | 57.81 | 44.46 |
| v9 | 2012-08-19 19:00 | 2012-09-19 03:00 | 729 | 35.20 | 62.99 | 63.41 |
| v10 | 2012-09-19 04:00 | 2012-10-15 11:00 | 632 | 35.07 | 68.49 | 56.47 |
| v11 | 2012-10-15 12:00 | 2012-10-27 00:00 | 277 | 36.98 | 70.50 | 50.61 |
| v12 | 2012-10-27 01:00 | 2012-12-31 23:00 | 1,504 | 26.00 | 34.27 | 74.55 |

v1 is identical to the frozen baseline by construction, so its span shows equal MAEs. Every later version was active for a span in which it beat both baselines on average.

## Promotions

| Promoted to | Trigger hour (replay) | Window hours | Active MAE | Candidate MAE | Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| v2 | 2012-02-18 15:00 | 168 | 21.10 | 20.00 | 5.2% |
| v3 | 2012-04-07 12:00 | 167 | 46.76 | 43.43 | 7.1% |
| v4 | 2012-04-20 17:00 | 168 | 51.12 | 44.63 | 12.7% |
| v5 | 2012-05-16 19:00 | 168 | 40.84 | 33.04 | 19.1% |
| v6 | 2012-06-11 18:00 | 168 | 41.06 | 38.96 | 5.1% |
| v7 | 2012-07-11 01:00 | 168 | 41.99 | 39.33 | 6.3% |
| v8 | 2012-07-22 15:00 | 168 | 36.40 | 34.09 | 6.3% |
| v9 | 2012-08-19 18:00 | 168 | 30.89 | 28.63 | 7.3% |
| v10 | 2012-09-19 03:00 | 168 | 32.58 | 29.89 | 8.3% |
| v11 | 2012-10-15 11:00 | 168 | 38.33 | 36.36 | 5.1% |
| v12 | 2012-10-27 00:00 | 168 | 34.81 | 30.52 | 12.3% |

Each candidate was trained on rows up to t−168 h and scored on the last 168 h of observed data it had never seen. Gains on the gate window ranged from 5.1% to 19.1%.

## Where retraining was tried and did not help

### Rejected candidates (47)

Of the 58 retrain triggers, 47 candidates were rejected by the gate (and 0 training attempts failed). In 30 of those 47, the candidate's MAE on the gate window was in fact lower than the active model's but by less than the 5% margin; in 17 it was equal or worse. The candidate-to-active MAE ratio ranged from 0.951 to 1.048 (median 0.987).

Each rejection cost one training run and changed nothing else: the active version, the rolling error buffer and the predictions stayed as they were. The full list is in the appendix.

### Days where the active model lost to the frozen baseline

The system's daily MAE was higher than the frozen model's on 54 of 366 days (and higher than the same-hour-last-week baseline's on 71 days). Retraining did not rescue those days. The gate only promotes a candidate that is at least 5% better on its window, so a short stretch of harder demand leaves the current model in place.

| Day | Hours | System MAE | Frozen v1 MAE | Difference |
| :--- | ---: | ---: | ---: | ---: |
| 2012-07-04 | 24 | 87.53 | 72.38 | +15.16 |
| 2012-06-10 | 24 | 38.98 | 27.09 | +11.88 |
| 2012-04-28 | 24 | 44.77 | 33.20 | +11.57 |
| 2012-11-18 | 24 | 34.17 | 23.48 | +10.69 |
| 2012-10-30 | 11 | 46.78 | 36.39 | +10.39 |
| 2012-04-22 | 24 | 19.53 | 9.61 | +9.92 |
| 2012-08-25 | 24 | 55.92 | 47.24 | +8.68 |
| 2012-10-28 | 24 | 42.34 | 34.51 | +7.83 |

Losing days came in 33 separate runs; the longest ran 6 days (2012-04-01 to 2012-04-06), the worst single day was 2012-07-04 with a 15.2 MAE gap.

## Monitors: what they saw, and what they were allowed to do

- Retrain triggers: 58; promotions: 11; rejections: 47; training failures: 0.
- Drift alerts: 34 over the year (alert-only by construction).

| Feature | Drift alerts |
| :--- | ---: |
| weathersit | 12 |
| atemp | 8 |
| windspeed | 8 |
| temp | 5 |
| hum | 2 |

No drift alert changed the registry or started training. The drift module imports nothing from the trainer, gate or registry, and the injected-drift test checks the registry stays untouched when inputs shift and the error threshold does not fire.
Drift calibration: the first version used PSI of the 24 h window against the training-year distribution. A single 24 h window is always a narrow slice of a seasonal distribution, so it alerted ~1,105 times on normal 2012 weather. The shipped monitor compares the trailing 24 h mean with daily means of the trailing 28 days instead (|z| ≥ 3), which is what the count above shows. The reasoning is in DESIGN.md.

## Appendix: all rejected candidates

| Logged at (UTC) | Trained until | Candidate MAE | Active MAE | Needed (≤) | Ratio | Window h | Active version |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2027-01-01T21:58:25Z | 2011-12-31T14:00 | 20.69 | 21.20 | 20.14 | 0.976 | 167 | v1 |
| 2027-01-01T21:58:25Z | 2012-01-02T14:00 | 21.69 | 22.20 | 21.09 | 0.977 | 168 | v1 |
| 2027-01-01T21:58:25Z | 2012-01-04T14:00 | 24.75 | 25.37 | 24.10 | 0.976 | 167 | v1 |
| 2027-01-01T21:58:26Z | 2012-01-06T14:00 | 26.57 | 26.45 | 25.12 | 1.005 | 167 | v1 |
| 2027-01-01T21:58:27Z | 2012-01-16T17:00 | 18.06 | 18.34 | 17.42 | 0.985 | 167 | v1 |
| 2027-01-01T21:58:28Z | 2012-01-21T17:00 | 23.89 | 23.01 | 21.86 | 1.038 | 168 | v1 |
| 2027-01-01T21:58:28Z | 2012-01-23T22:00 | 23.04 | 22.54 | 21.41 | 1.022 | 168 | v1 |
| 2027-01-01T21:58:29Z | 2012-01-28T19:00 | 20.73 | 20.56 | 19.53 | 1.008 | 168 | v1 |
| 2027-01-01T21:58:29Z | 2012-01-30T19:00 | 21.06 | 22.16 | 21.05 | 0.951 | 167 | v1 |
| 2027-01-01T21:58:31Z | 2012-02-20T08:00 | 22.49 | 22.70 | 21.57 | 0.990 | 167 | v2 |
| 2027-01-01T21:58:32Z | 2012-02-22T08:00 | 25.94 | 26.45 | 25.12 | 0.981 | 167 | v2 |
| 2027-01-01T21:58:33Z | 2012-02-25T14:00 | 28.41 | 29.29 | 27.82 | 0.970 | 167 | v2 |
| 2027-01-01T21:58:33Z | 2012-02-29T18:00 | 20.72 | 21.18 | 20.12 | 0.978 | 168 | v2 |
| 2027-01-01T21:58:34Z | 2012-03-03T11:00 | 20.41 | 21.08 | 20.03 | 0.968 | 168 | v2 |
| 2027-01-01T21:58:35Z | 2012-03-05T11:00 | 22.75 | 23.35 | 22.19 | 0.974 | 167 | v2 |
| 2027-01-01T21:58:35Z | 2012-03-07T11:00 | 28.70 | 29.05 | 27.60 | 0.988 | 167 | v2 |
| 2027-01-01T21:58:36Z | 2012-03-09T11:00 | 33.01 | 33.86 | 32.16 | 0.975 | 167 | v2 |
| 2027-01-01T21:58:36Z | 2012-03-11T11:00 | 43.06 | 44.12 | 41.91 | 0.976 | 168 | v2 |
| 2027-01-01T21:58:37Z | 2012-03-13T11:00 | 48.02 | 48.32 | 45.90 | 0.994 | 168 | v2 |
| 2027-01-01T21:58:38Z | 2012-03-15T11:00 | 49.45 | 50.52 | 47.99 | 0.979 | 168 | v2 |
| 2027-01-01T21:58:38Z | 2012-03-17T11:00 | 59.93 | 59.85 | 56.86 | 1.001 | 168 | v2 |
| 2027-01-01T21:58:39Z | 2012-03-19T11:00 | 52.52 | 51.98 | 49.38 | 1.010 | 168 | v2 |
| 2027-01-01T21:58:40Z | 2012-03-21T12:00 | 46.03 | 46.96 | 44.62 | 0.980 | 168 | v2 |
| 2027-01-01T21:58:40Z | 2012-03-23T12:00 | 40.89 | 40.78 | 38.74 | 1.003 | 168 | v2 |
| 2027-01-01T21:58:41Z | 2012-03-25T12:00 | 39.55 | 39.76 | 37.77 | 0.995 | 168 | v2 |
| 2027-01-01T21:58:42Z | 2012-03-27T12:00 | 40.30 | 41.73 | 39.64 | 0.966 | 167 | v2 |
| 2027-01-01T21:58:42Z | 2012-03-29T12:00 | 44.93 | 46.51 | 44.18 | 0.966 | 167 | v2 |
| 2027-01-01T21:58:44Z | 2012-04-07T12:00 | 38.80 | 38.76 | 36.82 | 1.001 | 167 | v3 |
| 2027-01-01T21:58:44Z | 2012-04-09T12:00 | 44.67 | 44.17 | 41.96 | 1.011 | 167 | v3 |
| 2027-01-01T21:58:46Z | 2012-04-22T14:00 | 33.47 | 35.15 | 33.40 | 0.952 | 168 | v4 |
| 2027-01-01T21:58:48Z | 2012-05-16T17:00 | 40.24 | 38.41 | 36.49 | 1.048 | 168 | v5 |
| 2027-01-01T21:58:49Z | 2012-05-22T21:00 | 37.97 | 38.07 | 36.17 | 0.997 | 168 | v5 |
| 2027-01-01T21:58:50Z | 2012-05-25T18:00 | 40.22 | 41.17 | 39.11 | 0.977 | 168 | v5 |
| 2027-01-01T21:58:51Z | 2012-05-28T07:00 | 45.04 | 46.25 | 43.94 | 0.974 | 168 | v5 |
| 2027-01-01T21:58:51Z | 2012-06-02T12:00 | 48.22 | 48.35 | 45.93 | 0.997 | 168 | v5 |
| 2027-01-01T21:58:54Z | 2012-06-27T13:00 | 32.58 | 33.13 | 31.47 | 0.983 | 168 | v6 |
| 2027-01-01T21:58:55Z | 2012-07-09T21:00 | 42.45 | 42.01 | 39.91 | 1.010 | 168 | v7 |
| 2027-01-01T21:58:56Z | 2012-07-13T14:00 | 31.98 | 31.43 | 29.86 | 1.017 | 168 | v7 |
| 2027-01-01T21:58:57Z | 2012-07-18T19:00 | 40.34 | 39.45 | 37.48 | 1.023 | 168 | v8 |
| 2027-01-01T21:59:00Z | 2012-08-18T16:00 | 33.40 | 33.84 | 32.15 | 0.987 | 168 | v9 |
| 2027-01-01T21:59:01Z | 2012-08-26T21:00 | 31.30 | 32.12 | 30.52 | 0.974 | 168 | v9 |
| 2027-01-01T21:59:02Z | 2012-09-02T10:00 | 33.83 | 34.88 | 33.13 | 0.970 | 168 | v9 |
| 2027-01-01T21:59:03Z | 2012-09-04T10:00 | 41.15 | 42.28 | 40.17 | 0.973 | 168 | v9 |
| 2027-01-01T21:59:04Z | 2012-09-18T17:00 | 35.33 | 34.89 | 33.14 | 1.013 | 168 | v10 |
| 2027-01-01T21:59:05Z | 2012-09-25T08:00 | 35.82 | 34.63 | 32.89 | 1.034 | 168 | v10 |
| 2027-01-01T21:59:07Z | 2012-10-12T18:00 | 40.27 | 40.08 | 38.08 | 1.005 | 168 | v11 |
| 2027-01-01T21:59:09Z | 2012-10-29T00:00 | 31.42 | 30.19 | 28.68 | 1.041 | 142 | v12 |

## What this doesn't claim

- One replay year (2012) on one dataset. The baselines and the gate are evaluated only on the 8,684 common hours; the same-hour-last-week baseline has no prediction for the 50 hours whose t−168 h is missing, which is why the common set is smaller than the observed set.
- The drift monitor is alert-only and calibrated to this data (|z| ≥ 3 on daily-mean baselines); it is a detector for the operator, not an input to deployment.
- Rollback is manual (`python -m bikecast rollback`), logged and tested; there is no automatic rollback after a bad promotion (it was listed as optional in the design and left off).
- The 5% gate margin rejected 30 candidates that were slightly better on the window but not clearly better; a smaller margin would promote more often and could also promote noise.

## Reproduce

```bash
python -m bikecast replay --fresh     # trains v1, replays 2012, writes reports/ and logs/
python -m bikecast report            # rebuilds this report from those artifacts
python -m bikecast status            # active version, versions, counts
python -m pytest                     # the test suite
```
