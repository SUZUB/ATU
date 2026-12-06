"""Cross-asset features (FR-06, ADR 0014 set C).

- rank: for each date, the rank of a score among the assets tradable at t with a finite score,
  scaled to [-1, 1] (lowest -1, highest +1, a single asset 0). Assets not tradable are NaN and
  do not affect the others' ranks.
- market features: the market ticker's realised volatility, and each asset's rolling
  correlation of daily returns with the market.
"""

import numpy as np
import pandas as pd


def cross_sectional_rank(score: pd.DataFrame, tradable: pd.DataFrame) -> pd.DataFrame:
    """Per-date rank of `score` among tradable assets, scaled to [-1, 1]."""
    s = score.where(tradable)
    r = s.rank(axis=1, method="average")
    n = s.notna().sum(axis=1)
    scaled = (2.0 * (r.sub(1.0)).div((n - 1).replace(0, np.nan), axis=0) - 1.0).where(s.notna())
    single = np.broadcast_to((n == 1).to_numpy()[:, None], s.shape)
    out: pd.DataFrame = scaled.mask(single & s.notna().to_numpy(), 0.0)
    return out


def rolling_market_corr(adj_close: pd.DataFrame, market: str, window: int) -> pd.DataFrame:
    """Rolling correlation of each asset's daily returns with the market's over `window` days."""
    r = adj_close / adj_close.shift(1) - 1.0
    out: pd.DataFrame = r.rolling(window, min_periods=window).corr(r[market])
    return out
