"""Start-of-day reconciliation and slippage (FR-19; runbook "Position drift", "Slippage vs model").

Before computing anything the daily cycle compares the broker's positions (shares) with the
quantities the previous run intended, and measures the slippage of the previous run's filled
orders against the session open they were meant to fill at:
    slippage_bps = sign * (fill price - open) / open * 1e4,  sign = +1 buy, -1 sell
(positive = worse than the open).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Gap:
    """Broker quantity differs from the intended quantity (shares)."""

    symbol: str
    intended: float
    broker: float

    @property
    def difference(self) -> float:
        """Broker - intended (shares)."""
        return self.broker - self.intended


def reconcile(intended: Mapping[str, float], broker: Mapping[str, float], tol_shares: float = 1e-6) -> list[Gap]:
    """Every symbol whose broker quantity differs from the intended one by more than tol_shares."""
    out = []
    for s in sorted(set(intended) | set(broker)):
        a, b = float(intended.get(s, 0.0)), float(broker.get(s, 0.0))
        if abs(a - b) > tol_shares:
            out.append(Gap(s, a, b))
    return out


def slippage_bps(side: str, fill_price: float, open_price: float) -> float:
    """Signed slippage against the open in basis points (positive = cost)."""
    sign = 1.0 if side == "buy" else -1.0
    return sign * (fill_price - open_price) / open_price * 1e4


def fills_report(
    orders: list[dict[str, Any]], statuses: Mapping[str, dict[str, Any] | None], opens: Mapping[str, float]
) -> list[dict[str, Any]]:
    """Per previous order: status, filled quantity, fill price and slippage against the open (if filled)."""
    out = []
    for o in orders:
        st = statuses.get(o["client_order_id"])
        row: dict[str, Any] = {**o, "status": st.get("status") if st else "unknown"}
        price = st.get("filled_avg_price") if st else None
        if price is not None and o["symbol"] in opens:
            row["filled_qty"] = float(st.get("filled_qty") or 0) if st else 0.0
            row["fill_price"] = float(price)
            row["slippage_bps"] = slippage_bps(o["side"], float(price), opens[o["symbol"]])
        out.append(row)
    return out
