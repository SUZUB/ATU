"""Baseline strategies (FR-08): vol-scaled time-series momentum, MACD rule, long-only and
equal-volatility buy and hold. Every signal at t uses adjusted closes up to t only.

Signals z_t,i in [-1, 1]:
- tsmom      sign of the `tsmom_lookback_days` total return (Moskowitz, Ooi, Pedersen 2012)
- macd       Baz et al. (2015) as used by the Momentum Transformer papers: for each pair (S, L)
             MACD = EWMA_S(p) - EWMA_L(p) with half-life log(0.5)/log(1 - 1/n); q = MACD / std_63(p);
             y = q / std_252(q); response y * exp(-y^2 / 4) / 0.89; averaged over the pairs
- long_only  1 (equal capital weight, no vol scaling)
- equal_vol  1 (vol-scaled: equal-volatility buy and hold)
Directions (ADR 0011): "long_short" keeps z; "long_flat" uses max(z, 0).

Weights (fractions of capital), as in the plan's portfolio formula:
    w_t,i = z_t,i * min(sigma_tgt / sigma_t,i, max_vol_scale) / N_t
sigma_t,i is the annualised EWM volatility (span `vol_ewm_span_days`) of daily close-to-close
returns up to t; N_t the number of tradable assets at t. long_only uses w = 1 / N_t.
Weights are NaN where an asset is not tradable (warm-up, missing data).

Portfolio gross-exposure cap (owner decision, 2026-12-06): when sum_i |w_t,i| exceeds
`gross_cap`, every weight of that day is scaled down by the same factor so the gross is
exactly the cap. The main run uses `max_gross_exposure` (2.0); `gross_cap=None` gives the
uncapped variant that is reported next to it.

`scale` multiplies every lookback; the gate's neighbouring-settings check runs scale 0.75 and 1.25.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from atu2.core.metrics import TRADING_DAYS_PER_YEAR
from atu2.core.types import PriceFrame
from atu2.data.returns import daily_returns
from atu2.features.macd import macd_response

BaselineName = Literal["tsmom", "macd", "long_only", "equal_vol"]
BASELINES: tuple[BaselineName, ...] = ("tsmom", "macd", "long_only", "equal_vol")
Direction = Literal["long_short", "long_flat"]


@dataclass(frozen=True)
class BaselineSettings:
    """Baseline parameters; all lookbacks in trading days, vol target as an annual fraction."""

    vol_target_annual: float
    vol_ewm_span_days: int
    max_vol_scale: float
    max_gross_exposure: float
    tsmom_lookback_days: int
    macd_pairs_days: tuple[tuple[int, int], ...]
    macd_price_std_days: int
    macd_signal_std_days: int

    def validate(self) -> None:
        """Positive parameters, fast < slow in every MACD pair."""
        if self.vol_target_annual <= 0 or self.max_vol_scale <= 0 or self.vol_ewm_span_days < 2:
            raise ValueError("baselines: vol target, max scale > 0 and span >= 2 required")
        if self.max_gross_exposure <= 0:
            raise ValueError("baselines: max_gross_exposure must be > 0")
        if any(s >= slow for s, slow in self.macd_pairs_days):
            raise ValueError("baselines: every MACD pair needs fast < slow")


def _days(n: int, scale: float) -> int:
    return max(2, round(n * scale))


def ewm_volatility(prices: PriceFrame, span_days: int) -> pd.DataFrame:
    """Annualised EWM volatility of daily returns up to t (NaN until `span_days` returns exist)."""
    r = daily_returns(prices)
    vol: pd.DataFrame = r.ewm(span=span_days, min_periods=span_days).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    return vol


def macd_signal(
    adj_close: pd.DataFrame, pairs: tuple[tuple[int, int], ...], price_std: int, signal_std: int
) -> pd.DataFrame:
    """Baz et al. combined MACD response in about [-1, 1]: the mean of the pair responses."""
    total = pd.DataFrame(0.0, index=adj_close.index, columns=adj_close.columns)
    for fast, slow in pairs:
        total = total + macd_response(adj_close, fast, slow, price_std, signal_std)
    return total / len(pairs)


def signal(name: BaselineName, prices: PriceFrame, s: BaselineSettings, scale: float = 1.0) -> pd.DataFrame:
    """Raw signal z in [-1, 1] (NaN until defined)."""
    p = prices.adj_close
    if name == "tsmom":
        n = _days(s.tsmom_lookback_days, scale)
        past = p / p.shift(n) - 1.0
        return pd.DataFrame(np.sign(past.to_numpy()), index=p.index, columns=p.columns)
    if name == "macd":
        pairs = tuple((_days(a, scale), _days(b, scale)) for a, b in s.macd_pairs_days)
        return macd_signal(p, pairs, _days(s.macd_price_std_days, scale), _days(s.macd_signal_std_days, scale))
    if name in ("long_only", "equal_vol"):
        return pd.DataFrame(1.0, index=p.index, columns=p.columns).where(p.notna())
    raise ValueError(f"unknown baseline '{name}'")


def cap_gross_exposure(weights: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Scales each day's weights down proportionally so that sum_i |w_t,i| <= cap (NaN kept)."""
    gross = weights.abs().sum(axis=1)
    factor = (cap / gross.where(gross > cap)).fillna(1.0)
    return weights.mul(factor, axis=0)


def gross_exposure(weights: pd.DataFrame) -> pd.Series:
    """Daily gross exposure sum_i |w_t,i| (fraction of capital)."""
    return weights.abs().sum(axis=1)


def baseline_weights(
    name: BaselineName,
    prices: PriceFrame,
    s: BaselineSettings,
    direction: Direction,
    scale: float = 1.0,
    *,
    capped: bool = True,
) -> pd.DataFrame:
    """Portfolio weights per asset (NaN where not tradable); see module docstring."""
    z = signal(name, prices, s, scale)
    if direction == "long_flat":
        z = z.clip(lower=0.0)
    if name == "long_only":
        tradable = prices.tradable
        n = tradable.sum(axis=1).replace(0, np.nan)
        w = z.where(tradable).div(n, axis=0)
        return _finish(w, tradable, s.max_gross_exposure if capped else None)
    return positions_to_weights(z, prices, s, capped=capped, vol_span=_days(s.vol_ewm_span_days, scale))


def positions_to_weights(
    z: pd.DataFrame, prices: PriceFrame, s: BaselineSettings, *, capped: bool = True, vol_span: int | None = None
) -> pd.DataFrame:
    """
    Vol-scaled weights of positions z in [-1, 1] (dates x assets, NaN = undefined):
    w = z min(sigma_tgt / sigma, max_vol_scale) / N_t, then the gross cap. Used by the baselines
    and by every trained model, so both are weighted identically.
    """
    tradable = prices.tradable
    n = tradable.sum(axis=1).replace(0, np.nan)
    vol = ewm_volatility(prices, vol_span or s.vol_ewm_span_days)
    lev = (s.vol_target_annual / vol).clip(upper=s.max_vol_scale)
    w = (z * lev).where(tradable).div(n, axis=0)
    return _finish(w, tradable, s.max_gross_exposure if capped else None)


def _finish(w: pd.DataFrame, tradable: pd.DataFrame, cap: float | None) -> pd.DataFrame:
    # an asset that is tradable but whose signal is still undefined stays flat; before any
    # asset has a defined weight the row is NaN (warm-up, dropped by the engine)
    any_defined = np.broadcast_to(w.notna().any(axis=1).to_numpy()[:, None], w.shape)
    w = w.fillna(0.0).where(any_defined).where(tradable)
    return cap_gross_exposure(w, cap) if cap is not None else w
