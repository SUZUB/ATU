"""Return and volatility features (FR-04, ADR 0014). Every value at t uses adjusted closes up to t.

- daily vol: EWM standard deviation (span `span` days) of daily close-to-close returns, daily units
- vol-normalised return over h days: (p_t / p_{t-h} - 1) / (vol_t * sqrt(h))
- realised vol over w days: rolling standard deviation of daily returns, annualised (x sqrt(252))
"""

import numpy as np
import pandas as pd

from atu2.core.metrics import TRADING_DAYS_PER_YEAR


def daily_vol(adj_close: pd.DataFrame, span: int) -> pd.DataFrame:
    """EWM volatility of daily returns (fraction per day), NaN until `span` returns exist."""
    r = adj_close / adj_close.shift(1) - 1.0
    vol: pd.DataFrame = r.ewm(span=span, min_periods=span).std()
    return vol


def vol_normalised_return(adj_close: pd.DataFrame, vol: pd.DataFrame, h: int) -> pd.DataFrame:
    """h-day return divided by vol x sqrt(h) (a z-score-like quantity)."""
    out: pd.DataFrame = (adj_close / adj_close.shift(h) - 1.0) / (vol * np.sqrt(h))
    return out


def realised_vol(adj_close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Annualised rolling volatility of daily returns over `window` days."""
    r = adj_close / adj_close.shift(1) - 1.0
    out: pd.DataFrame = r.rolling(window, min_periods=window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    return out
