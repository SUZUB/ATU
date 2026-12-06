"""Linear basis-point trading costs plus an optional short-borrow cost (FR-13, ADR 0012).

Trading cost on day t is sum_i bps_i / 10 000 * |w_t,i - w_t-1,i| (one-way bps per unit of
position change, a change from flat counts in full). Borrow cost on day t is
sum_i max(-w_t,i, 0) * borrow_bps_per_year / 10 000 / 252 (short weights pay a daily carry).

`CostModel.flat(bps)` charges every asset the same (the gate case, 2 bps). `per_asset` maps
tickers to their own bps (the tiered sensitivity, once the owner approves the calibration).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from atu2.core.metrics import TRADING_DAYS_PER_YEAR
from atu2.core.types import bps_to_fraction


@dataclass(frozen=True)
class CostModel:
    """Cost settings: default_bps one-way, optional per-asset overrides, borrow in bps per year."""

    default_bps: float
    per_asset_bps: Mapping[str, float] = field(default_factory=dict)
    borrow_bps_per_year: float = 0.0

    @classmethod
    def flat(cls, bps: float, borrow_bps_per_year: float = 0.0) -> "CostModel":
        """Same one-way bps for every asset."""
        return cls(default_bps=bps, borrow_bps_per_year=borrow_bps_per_year)

    def __post_init__(self) -> None:
        if self.default_bps < 0 or self.borrow_bps_per_year < 0 or any(v < 0 for v in self.per_asset_bps.values()):
            raise ValueError("costs must be non-negative")

    def bps_for(self, tickers: list[str]) -> pd.Series:
        """One-way bps per ticker."""
        return pd.Series([float(self.per_asset_bps.get(t, self.default_bps)) for t in tickers], index=tickers)

    def trading_cost(self, weights: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """(cost per day as a fraction of capital, turnover per day = sum |dw|)."""
        changes = weights.diff().fillna(weights).abs()
        rates = self.bps_for([str(c) for c in weights.columns]).map(bps_to_fraction).astype(float)
        cost = (changes * rates.to_numpy()).sum(axis=1)
        return cost, changes.sum(axis=1)

    def borrow_cost(self, weights: pd.DataFrame) -> pd.Series:
        """Daily borrow carry on short weights, as a fraction of capital."""
        daily = float(bps_to_fraction(self.borrow_bps_per_year)) / TRADING_DAYS_PER_YEAR
        return weights.clip(upper=0.0).abs().sum(axis=1) * daily
