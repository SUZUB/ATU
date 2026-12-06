"""Cost sweep (FR-15): the same weights re-costed at every reported flat level (0, 1, 2, 3, 5 bps
from configs/gate.yaml) and, when approved, at the tiered per-asset costs (ADR 0012).
"""

from collections.abc import Mapping, Sequence

import pandas as pd

from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest, with_flat_cost
from atu2.core.types import ReturnSeries
from atu2.evaluation.metrics import summary


def cost_sweep(rs: ReturnSeries, levels_bps: Sequence[float], borrow_bps_per_year: float = 0.0) -> pd.DataFrame:
    """One row per flat cost level (index: bps), columns from `summary`."""
    rows = {float(b): summary(with_flat_cost(rs, b, borrow_bps_per_year)) for b in levels_bps}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "cost_bps"
    return out


def tiered_summary(
    rs: ReturnSeries, per_asset_bps: Mapping[str, float], borrow_bps_per_year: float = 0.0
) -> dict[str, float]:
    """Metrics with per-asset one-way bps (the tiered sensitivity)."""
    costs = CostModel(
        default_bps=max(per_asset_bps.values()),
        per_asset_bps=dict(per_asset_bps),
        borrow_bps_per_year=borrow_bps_per_year,
    )
    return summary(run_backtest(rs.weights, rs.asset_returns, costs, rs.timing))
