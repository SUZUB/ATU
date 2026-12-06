"""Backtest engine (FR-12, ADR 0013).

Weights decided after the close of t earn the forward return of row t (open t+1 -> open t+2
under the protocol's open-to-open timing; see atu2.data.returns.forward_returns). Costs are
charged on the absolute weight change at the trade (atu2.backtest.costs). Weights are
target weights rebalanced every day (no drift between rebalances), as in the reference papers.

Rows are kept from the first date with any non-NaN weight (warm-up rows before it are
dropped, not counted as flat days) up to the last date whose forward return is known for at
least one asset. Inside that range a NaN weight is flat (0) and a NaN return (asset not
trading in the interval) earns 0.
"""

import pandas as pd

from atu2.backtest.costs import CostModel
from atu2.core.errors import ContractError
from atu2.core.types import ReturnSeries


def run_backtest(weights: pd.DataFrame, forward: pd.DataFrame, costs: CostModel, timing: str) -> ReturnSeries:
    """Gross, cost and net daily returns of `weights` (dates x assets, fractions of capital)."""
    if not weights.index.equals(forward.index) or not weights.columns.equals(forward.columns):
        raise ContractError("run_backtest: weights and forward returns must share dates and assets")
    active = weights.notna().any(axis=1)
    known = forward.notna().any(axis=1)
    if not active.any() or not known.any():
        raise ContractError("run_backtest: no date with both a weight and a known forward return")
    first = active.idxmax()
    last = known[::-1].idxmax()
    w = weights.loc[first:last].fillna(0.0)
    r = forward.loc[first:last]
    gross = (w * r.fillna(0.0)).sum(axis=1)
    trading, turnover = costs.trading_cost(w)
    borrow = costs.borrow_cost(w)
    cost = trading + borrow
    return ReturnSeries(
        gross=gross,
        trading_cost=trading,
        borrow_cost=borrow,
        cost=cost,
        net=gross - cost,
        turnover=turnover,
        weights=w,
        asset_returns=r,
        timing=timing,
    )


def with_flat_cost(rs: ReturnSeries, bps: float, borrow_bps_per_year: float = 0.0) -> ReturnSeries:
    """The same weights and returns re-costed at a flat one-way bps (cost sweep)."""
    costs = CostModel.flat(bps, borrow_bps_per_year)
    trading, turnover = costs.trading_cost(rs.weights)
    borrow = costs.borrow_cost(rs.weights)
    cost = trading + borrow
    return ReturnSeries(
        rs.gross, trading, borrow, cost, rs.gross - cost, turnover, rs.weights, rs.asset_returns, rs.timing
    )
