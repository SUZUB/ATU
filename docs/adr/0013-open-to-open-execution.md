# ADR 0013: Signal after the close of t, trade at the open of t+1, open-to-open returns

Status: Accepted (owner decision 4, 2026-12-06) · Frozen in `configs/protocol.yaml` `execution`.
Supersedes the close-to-close timing in ADR 0002 and the plan's backtest section.

## Decision
- The signal for day t uses data up to the close of t.
- The trade happens at the open of t+1. The position earns the open-to-open return from
  open t+1 to open t+2.
- The training loss (M4) and every backtest use these returns.
- Adjusted open = raw open x (adj_close / close) of the same day. Corporate actions take
  effect at the ex-date open, so a day's factor applies to all of that day's prices.
  Tested across a 4-for-1 split.
- Code: `atu2/data/returns.py` `forward_returns(prices, "open_to_open")`. Row t holds the
  return earned by the position decided at t.
- Close-to-close is kept only as a reference column. The baseline report shows the shift:
  open-to-open minus close-to-close net Sharpe at 2 bps.

## Consequences
- On the synthetic planted trend, the extra overnight delay costs the momentum baselines
  about 0.1 to 0.2 Sharpe. The real-data shift is reported at Gate A.
- Volume-weighted fills and opening-auction slippage are still not modelled; paper trading
  (M7) measures them (R16).
