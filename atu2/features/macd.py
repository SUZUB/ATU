"""MACD responses of Baz et al. (2015), as used by the Momentum Transformer papers (FR-04, ADR 0014).

For a pair (S, L): MACD = EWMA_S(p) - EWMA_L(p) with half-life log(0.5) / log(1 - 1/n);
q = MACD / std_63(p); y = q / std_252(q); response = y * exp(-y^2 / 4) / 0.89 (about [-1, 1]).
Uses prices up to t only. The MACD baseline averages the responses over its pairs.
"""

import numpy as np
import pandas as pd

MACD_RESPONSE_NORM = 0.89  # Baz et al.: makes the response's maximum about 1


def _halflife(n: int) -> float:
    return float(np.log(0.5) / np.log(1.0 - 1.0 / n))


def macd_response(adj_close: pd.DataFrame, fast: int, slow: int, price_std: int, signal_std: int) -> pd.DataFrame:
    """Response of one (fast, slow) pair; NaN until `slow`, `price_std` and `signal_std` days exist."""
    m_fast = adj_close.ewm(halflife=_halflife(fast), min_periods=slow).mean()
    m_slow = adj_close.ewm(halflife=_halflife(slow), min_periods=slow).mean()
    q = (m_fast - m_slow) / adj_close.rolling(price_std, min_periods=price_std).std()
    y = q / q.rolling(signal_std, min_periods=signal_std).std()
    out: pd.DataFrame = y * np.exp(-(y**2) / 4.0) / MACD_RESPONSE_NORM
    return out
