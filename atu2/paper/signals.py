"""Signal sources for the paper bot (model-agnostic): positions z in [-1, 1] per asset for the last session.

The bot depends only on the `SignalSource` protocol; the frozen ensemble is implemented in
atu2/experiments/inference.py (layering: paper may not import experiments or training). The
FALLBACK long/flat trend source is here and is labelled FALLBACK in every report.
"""

from typing import Protocol

import numpy as np
import pandas as pd

from atu2.core.types import PriceFrame

FALLBACK_LABEL = "FALLBACK long/flat trend (not the gated model)"


class SignalSource(Protocol):
    """Positions for the last session in `prices` (index: tickers), from data up to that session only."""

    @property
    def name(self) -> str:
        """Short name, e.g. 'ensemble' or 'fallback'."""

    @property
    def label(self) -> str:
        """Plain-language label for reports."""

    def positions(self, prices: PriceFrame) -> pd.Series:
        """Z per ticker for prices.dates[-1]."""


class TrendFallback:
    """Long (z = 1) when the total-return close is above its value `lookback_days` sessions ago, else flat."""

    def __init__(self, lookback_days: int) -> None:
        self.lookback_days = lookback_days

    @property
    def name(self) -> str:
        """Source name."""
        return "fallback"

    @property
    def label(self) -> str:
        """The FALLBACK label."""
        return FALLBACK_LABEL

    def positions(self, prices: PriceFrame) -> pd.Series:
        """1 (long) or 0 (flat) per ticker; NaN where the history is too short."""
        px = prices.adj_close
        if len(px) <= self.lookback_days:
            return pd.Series(np.nan, index=px.columns)
        past = px.iloc[-1 - self.lookback_days]
        return (px.iloc[-1] > past).astype(float).where(px.iloc[-1].notna() & past.notna())


def invalid_positions(z: pd.Series, tickers: list[str], max_abs: float) -> str:
    """Why z is invalid for trading ('' if valid): missing tickers, NaN or values outside [-max_abs, max_abs]."""
    missing = [t for t in tickers if t not in z.index]
    if missing:
        return f"no position for {', '.join(missing[:5])}"
    v = z.reindex(tickers).to_numpy(dtype=float)
    if not np.all(np.isfinite(v)):
        return "NaN or infinite positions"
    if np.any(np.abs(v) > max_abs + 1e-9):
        return f"positions outside [-{max_abs:g}, {max_abs:g}]"
    return ""
