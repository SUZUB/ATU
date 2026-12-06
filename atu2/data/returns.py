"""Adjusted prices and forward returns for each execution timing (ADR 0013).

The cache stores raw open/high/low/close and the total-return adjusted close. The
adjustment factor of a day, f_t = adj_close_t / close_t, applies to every price of that
day (corporate actions take effect at the open of the ex-date), so the adjusted open is
open_t * f_t.

`forward_returns(prices, timing)` returns a frame R in which row t is the return earned by
a position decided after the close of t:
- "open_to_open" (the protocol): traded at the open of t+1, held to the open of t+2:
  R_t = adj_open_{t+2} / adj_open_{t+1} - 1
- "close_to_close" (the plan's original simplification, kept for comparison only):
  R_t = adj_close_{t+1} / adj_close_t - 1
Rows whose interval is not fully inside the data are NaN. Units: fractions per day.
"""

from typing import Literal

import pandas as pd

from atu2.core.types import PriceFrame

Timing = Literal["open_to_open", "close_to_close"]
TIMINGS: tuple[Timing, ...] = ("open_to_open", "close_to_close")


def adjusted_open(prices: PriceFrame) -> pd.DataFrame:
    """Open prices on the same total-return basis as adj_close."""
    return prices.open * (prices.adj_close / prices.close)


def daily_returns(prices: PriceFrame) -> pd.DataFrame:
    """Close-to-close total returns ending at t (known at the close of t): adj_close_t / adj_close_{t-1} - 1."""
    return prices.adj_close / prices.adj_close.shift(1) - 1.0


def forward_returns(prices: PriceFrame, timing: Timing) -> pd.DataFrame:
    """Return earned by a position decided after the close of t (see module docstring)."""
    if timing == "open_to_open":
        o = adjusted_open(prices)
        return o.shift(-2) / o.shift(-1) - 1.0
    if timing == "close_to_close":
        c = prices.adj_close
        return c.shift(-1) / c - 1.0
    raise ValueError(f"unknown timing '{timing}'; expected one of {TIMINGS}")
