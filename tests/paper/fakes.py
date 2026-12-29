"""Fake broker and recorded HTTP responses for the paper bot (no network in tests)."""

from dataclasses import dataclass, field
from typing import Any

from atu2.paper.broker_adapter import BrokerError, Order


@dataclass
class FakeBroker:
    """In-memory paper account: submitted orders fill at the next session's open via `fill`."""

    cash_equity: float = 100_000.0
    holdings: dict[str, float] = field(default_factory=dict)
    orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    reject: set[str] = field(default_factory=set)  # symbols whose orders are rejected
    submitted: list[Order] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "fake"

    def equity(self) -> float:
        return self.cash_equity

    def positions(self) -> dict[str, float]:
        return {k: v for k, v in self.holdings.items() if v}

    def order_status(self, client_id: str) -> dict[str, Any] | None:
        return self.orders.get(client_id)

    def submit(self, order: Order) -> dict[str, Any]:
        self.submitted.append(order)
        if order.symbol in self.reject:
            raise BrokerError(f"order {order.client_order_id}: HTTP 422 rejected")
        rec = {"client_order_id": order.client_order_id, "status": "accepted", "order": order}
        self.orders[order.client_order_id] = rec
        return rec

    def fill(self, opens: dict[str, float], slip_bps: float = 0.0) -> None:
        """Fills every accepted order at the open plus slip (worse for the trader)."""
        for rec in self.orders.values():
            if rec["status"] != "accepted":
                continue
            o: Order = rec["order"]
            sign = 1 if o.side == "buy" else -1
            price = opens[o.symbol] * (1 + sign * slip_bps / 1e4)
            self.holdings[o.symbol] = self.holdings.get(o.symbol, 0.0) + sign * o.qty
            rec.update(status="filled", filled_qty=str(o.qty), filled_avg_price=str(price))


@dataclass
class Recorded:
    status_code: int
    body: Any
    text: str = ""

    def json(self) -> Any:
        return self.body


@dataclass
class RecordedHttp:
    """Answers GET/POST from a {(method, path): response} table and records every call."""

    table: dict[tuple[str, str], Recorded]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def _answer(self, method: str, url: str, **kw: Any) -> Recorded:
        self.calls.append({"method": method, "url": url, **kw})
        path = url.split("alpaca.markets", 1)[1]
        return self.table[(method, path)]

    def get(self, url: str, *, headers, params, timeout) -> Recorded:
        return self._answer("GET", url, headers=headers, params=params)

    def post(self, url: str, *, headers, json, timeout) -> Recorded:
        return self._answer("POST", url, headers=headers, json=json)
