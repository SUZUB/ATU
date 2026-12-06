# ADR 0010: Holdout = last three years, boundary 2023-12-05

Status: Accepted (owner decision 1, 2026-12-06) · Frozen in `configs/protocol.yaml` (hash in
`configs/protocol.sha256`) · Supersedes the "last two years" in ADR 0007 and the plan.

## Decision
- The holdout is the last three years of bars. Boundary rule: the first NYSE trading day on or
  after 2023-12-05, which is **2023-12-05** itself (a Tuesday).
- Exact dates with the cache as downloaded on 2026-12-06:
  - development: 2016-01-04 to **2023-12-04**, 1,994 sessions;
  - holdout: **2023-12-05** to 2026-12-04, 753 sessions.
- The boundary is a fixed date. Bars added later extend the holdout; they never move the boundary.
- Only the owner unlocks the holdout, by creating `holdout_unlock.txt`. Tooling never creates
  that file; a test checks that it is absent from the repository.
- `atu2/datasets/holdout_guard.py` (T-LEAK-3):
  - It refuses holdout dates unless it is opened for the final run.
  - Development loads read with `BarCache.read(before=2023-12-05)` (a Parquet row filter), so
    holdout rows are never loaded at all.
- The protocol can't change after a result has been seen. Any change needs a new ADR and
  resets the trial count.

## Consequences
- Development data is about 7.9 years. With the 252-day warm-up and the longest lookbacks,
  baselines trade from about 2017 to 2023-11.
- Known exposure before this decision: M1 data checks (validation, split scan, universe
  rule) read the whole cache, including what is now holdout. That was price/volume QA, not
  modelling, and no strategy result was computed on it. The owner was told on 2026-12-06.
- Liquidity exception: see ADR 0012.

## Exception: audited liquidity path (owner decision, 2026-12-06)
The cost-tier calibration (ADR 0012) may read the latest 60 sessions. That is allowed only
under these conditions:
- It reads through one narrow path, `BarCache.read_dollar_volume(ticker, since)`.
  - It returns a single Series of daily dollar volume (raw close x shares).
  - No price column leaves the method, and every call is logged ("audited liquidity read").
- It reads only that, plus Alpaca quotes and asset flags. It never reads prices or returns.
- Tests in `tests/datasets/test_liquidity_exception.py` check that:
  - the output carries no prices;
  - only `atu2 data spreads` calls the path;
  - the calibration code imports and calls no return function and no general reader;
  - the general guard still refuses holdout dates.

The general guard (`HoldoutGuard`, `BarCache.read(before=...)`) is unchanged. No other code
may read holdout dates before `atu2 evaluate --final`.
