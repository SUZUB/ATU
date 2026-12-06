# ADR 0014: Nested feature sets A, B, C, F, P and the adoption rule

Status: Accepted (owner decision 5, 2026-12-06) · Frozen in `configs/protocol.yaml` `features`
before any feature is built (M4). Amends FR-04 (adds realised volatility; MACD pairs fixed).

## Decision
Every feature at date t uses data up to the close of t. Scalers are fitted on past data only.
"Vol" below means the 60-day EWM volatility of daily returns, unless stated otherwise.

- **A**
  - Vol-normalised returns over 1, 21, 63, 126 and 252 days: r(t-h, t) / (vol x sqrt(h)).
  - MACD responses at 8/24, 16/48 and 32/96 (Baz et al., the same definition as the MACD baseline).
  - Realised volatility over 20 and 60 days.
- **B** = A plus:
  - distance to the 252-day high and low;
  - Donchian position over 20, 55 and 120 days;
  - 5-day return;
  - 20-day relative volume.
- **C** = B plus:
  - cross-sectional momentum rank (252-day vol-normalised return, among assets tradable at t);
  - SPY 20-day volatility;
  - 60-day rolling correlation to SPY.
- **F** = the adopted one of A, B or C, plus swing features and Fibonacci retracement levels
  23.6, 38.2, 50 and 61.8 %.
- **P** = the same base and the same swing features, with placebo levels 30, 45 and 70 %.

**Swing rule, fixed now**
- Over the last 126 trading days, H = the highest high and L = the lowest low.
- If H came after L, the swing is up: level price = H - level x (H - L). Otherwise it is
  down: level price = L + level x (H - L).
- Swing features: direction (+1 or -1) and position in the range, (close - L) / (H - L).
- Level features: for each level, the signed distance (close - level price) / (H - L), plus
  the signed distance to the nearest level.

**Adoption**
- A larger set is adopted only if it beats the simpler set on validation net Sharpe (2 bps,
  open-to-open) in at least 2 of 3 folds. Ties go to the simpler set.
- F is adopted only if it also beats P under the same rule.
- Every set evaluated counts in the trial counter.
- Fold dates are proposed and frozen at the start of M4, before any training. They are not
  set in this ADR.

**Overlap note (owner, 2026-12-06):** F's swing position (close - L) / (H - L) over 126 days
overlaps with B's Donchian position, a channel position over 20, 55 and 120 days. A win of F
over B could therefore come from the shared range information, not from the Fibonacci levels.
So F is judged against P (the same swing features with placebo levels), not against B. F is
adopted only when it beats P under the 2-of-3 fold rule. Beating B is necessary but not enough.

**Excluded:** RSI, Bollinger bands, moving-average crosses, ADX, Ichimoku and candlestick patterns.
