# ADR 0018: Validation folds and a 21-session embargo

Status: Accepted (owner, 2026-12-06) · Frozen in `configs/experiment_plan.yaml` `folds`.
Supersedes the embargo clause of ADR 0007 ("at least the longest feature lookback").

## Decision
- Expanding training from 2016-01-04. Three validation windows by calendar:
  - V1: 2020-01-02 to 2021-06-30 (377 sessions), training to 2019-11-29;
  - V2: 2021-07-01 to 2022-12-30 (379 sessions), training to 2021-06-01;
  - V3: 2023-01-03 to 2023-12-04 (232 sessions), training to 2022-11-30.
- Embargo: 21 sessions strictly between the last training date and the first validation date.
- Early stopping uses the last 15 % of each training window, behind the same embargo. It never
  uses the validation fold.

## Why 21 sessions is enough
- A label at t is the open-to-open return from t+1 to t+2, so labels span 2 sessions. Any
  embargo of 2 or more sessions prevents a training label from overlapping a validation date.
- Features use data up to t only. A validation window's features reaching back into training
  dates is not leakage, because they are past data at prediction time.
- ADR 0007's longer embargo (the longest lookback, 252 sessions) mainly cost a year of
  training data per fold. It does not protect against a leak that 21 sessions leaves open.

## Consequences
- The validation folds are contiguous. A candidate's out-of-sample positions are stitched from
  2020-01-02 to 2023-11-30, the last date with a known label before the holdout.
