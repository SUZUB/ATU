# ADR 0017: Exposure caps for the baselines (M2)

Status: Accepted (owner decision, 2026-12-06) · Config: `configs/backtest.yaml` `baselines`.
Plan open decision 4 ("caps decided in M2 from baseline behaviour").

## Decision
- **Per-asset cap:** volatility scaling, target / realised volatility, is capped at **10x** per asset.
- **Portfolio cap:** gross exposure, sum_i |w_t,i|, is capped at **2x** capital for the main run.
  - On a day above the cap, every weight of that day is scaled down by the same factor, so
    relative positions are unchanged.
  - Tested by a property test: the cap is never exceeded, and a day under the cap is untouched.
- **Uncapped variant:** reported next to every main configuration (keys ending in `/uncapped`).
  The gate judges only the capped main run.
- **Exposure statistics:** every configuration reports the mean, 95th percentile and maximum
  of daily gross exposure.

## Consequences
- Low-volatility funds (short Treasuries, for example) would otherwise dominate gross
  exposure under 15 % per-asset vol targeting. The 2x cap keeps the book plausibly fundable.
  The uncapped variant shows what the cap costs or saves.
