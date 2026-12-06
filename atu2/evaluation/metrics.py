"""Metric table of one ReturnSeries and the break-even cost (FR-15).

The pure per-series functions live in atu2.core.metrics (ADR 0001). Units: annual return and
volatility are fractions per year, drawdown a positive fraction, turnover the mean daily
sum_i |dw| (fraction of capital), break-even cost one-way bps.
"""

import numpy as np

from atu2.core import metrics as m
from atu2.core.types import ReturnSeries


def breakeven_bps(rs: ReturnSeries) -> float:
    """
    Flat one-way cost (bps) at which the mean net daily return is zero:
    mean(gross - borrow) / mean(turnover) * 10 000. +inf without turnover and a positive
    edge; negative when the gross edge itself is negative.
    """
    edge = float(np.mean(rs.gross - rs.borrow_cost))
    turn = float(np.mean(rs.turnover))
    if turn <= 0:
        return float("inf") if edge > 0 else float("-inf") if edge < 0 else 0.0
    return edge / turn * 10_000.0


def summary(rs: ReturnSeries) -> dict[str, float]:
    """Net and gross metrics of a return series (see module docstring for units)."""
    net = rs.net.to_numpy(dtype=float)
    return {
        "ann_return": m.annualised_return(net),
        "ann_vol": m.annualised_volatility(net),
        "sharpe": m.sharpe_ratio(net),
        "sortino": m.sortino_ratio(net),
        "max_drawdown": m.max_drawdown(net),
        "hit_rate": m.hit_rate(net),
        "turnover": float(np.mean(rs.turnover)),
        "gross_sharpe": m.sharpe_ratio(rs.gross.to_numpy(dtype=float)),
        "breakeven_bps": breakeven_bps(rs),
        "days": float(len(net)),
    }
