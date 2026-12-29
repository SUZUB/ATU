"""Broker interface for the paper bot (FR-19, NFR-12): Alpaca PAPER trading only.

There is no live-trading code path: the only trading host in ATU 2 is the hard-coded
PAPER_TRADING_URL, the adapter takes no URL argument, and a test scans the code for any other
trading host. Orders are whole-share market-on-open orders (`time_in_force: opg`, Alpaca does not
accept fractional OPG orders) with an idempotent client order id per (day, symbol, side), so a
repeated run on the same day sends nothing twice.

`OfflineBroker` is the dry-run default: no network at all; it assumes the previous run's target
quantities were filled and reports a configured equity. Keys come from atu2.core.credentials
(environment variables) and are sent only as request headers, never logged.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from atu2.core.credentials import AlpacaCredentials
from atu2.core.errors import ATUError

PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
TIMEOUT_SECONDS = 20.0
Side = Literal["buy", "sell"]


class BrokerError(ATUError):
    """The broker refused or failed a request (the message never contains a key)."""


@dataclass(frozen=True)
class Order:
    """A whole-share market-on-open order for the next session."""

    symbol: str
    qty: int
    side: Side
    client_order_id: str
    time_in_force: str = "opg"
    type: str = "market"


def client_order_id(session: str, symbol: str, side: Side) -> str:
    """Idempotent id for the orders computed after the close of `session` (YYYY-MM-DD)."""
    return f"atu2-{session.replace('-', '')}-{symbol}-{side}"


class Broker(Protocol):
    """What the daily cycle needs from a broker."""

    @property
    def name(self) -> str:
        """Short label for reports, e.g. 'alpaca-paper' or 'offline (dry run)'."""

    def equity(self) -> float:
        """Account equity in account currency."""

    def positions(self) -> dict[str, float]:
        """Current quantity (shares, signed) per symbol."""

    def order_status(self, client_id: str) -> dict[str, Any] | None:
        """The order with this client id (status, filled_qty, filled_avg_price) or None if unknown."""

    def submit(self, order: Order) -> dict[str, Any]:
        """Submits one order and returns the broker's record."""


class HttpResponse(Protocol):
    """The part of a requests.Response the adapter uses."""

    status_code: int
    text: str

    def json(self) -> Any:
        """Decoded JSON body."""


class TradingHttp(Protocol):
    """requests-style get/post; tests pass a recorded-response fake."""

    def get(self, url: str, *, headers: Mapping[str, str], params: Mapping[str, Any], timeout: float) -> HttpResponse:
        """GET."""

    def post(self, url: str, *, headers: Mapping[str, str], json: Mapping[str, Any], timeout: float) -> HttpResponse:
        """POST with a JSON body."""


def requests_http() -> TradingHttp:  # pragma: no cover - real network only
    """The real HTTP client (requests), imported only when paper orders are actually sent."""
    import requests  # noqa: PLC0415

    return requests  # type: ignore[return-value]


@dataclass
class AlpacaPaperBroker:
    """Alpaca's paper-trading REST API at PAPER_TRADING_URL (the only trading host; not configurable)."""

    credentials: AlpacaCredentials = field(repr=False)
    http: TradingHttp = field(repr=False)

    @property
    def name(self) -> str:
        """Broker label."""
        return "alpaca-paper"

    def _headers(self) -> dict[str, str]:
        return {"APCA-API-KEY-ID": self.credentials.key_id, "APCA-API-SECRET-KEY": self.credentials.secret}

    def _get(self, path: str, params: Mapping[str, Any] | None = None) -> HttpResponse:
        return self.http.get(
            PAPER_TRADING_URL + path, headers=self._headers(), params=params or {}, timeout=TIMEOUT_SECONDS
        )

    @staticmethod
    def _ok(r: HttpResponse, what: str) -> Any:
        if r.status_code // 100 != 2:
            raise BrokerError(f"{what}: HTTP {r.status_code} {r.text[:200]}")
        return r.json()

    def equity(self) -> float:
        """Account equity (USD)."""
        return float(self._ok(self._get("/v2/account"), "account")["equity"])

    def positions(self) -> dict[str, float]:
        """Quantity (shares) per symbol."""
        return {p["symbol"]: float(p["qty"]) for p in self._ok(self._get("/v2/positions"), "positions")}

    def order_status(self, client_id: str) -> dict[str, Any] | None:
        """The order with this client id, or None (HTTP 404)."""
        r = self._get("/v2/orders:by_client_order_id", {"client_order_id": client_id})
        if r.status_code == 404:
            return None
        out: dict[str, Any] = self._ok(r, "order lookup")
        return out

    def submit(self, order: Order) -> dict[str, Any]:
        """POSTs one market-on-open order to the paper account."""
        body = {
            "symbol": order.symbol,
            "qty": str(order.qty),
            "side": order.side,
            "type": order.type,
            "time_in_force": order.time_in_force,
            "client_order_id": order.client_order_id,
        }
        r = self.http.post(
            PAPER_TRADING_URL + "/v2/orders", headers=self._headers(), json=body, timeout=TIMEOUT_SECONDS
        )
        out: dict[str, Any] = self._ok(r, f"order {order.client_order_id}")
        return out


@dataclass
class OfflineBroker:
    """Dry run without any network: the previous targets count as filled; nothing is ever sent."""

    assumed_equity: float
    holdings: dict[str, float] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """Broker label."""
        return "offline (dry run)"

    def equity(self) -> float:
        """The assumed equity (USD)."""
        return self.assumed_equity

    def positions(self) -> dict[str, float]:
        """The previous targets, as if filled."""
        return dict(self.holdings)

    def order_status(self, client_id: str) -> dict[str, Any] | None:
        """Always None: nothing was ever sent."""
        return None

    def submit(self, order: Order) -> dict[str, Any]:
        """Refuses: a dry run never sends."""
        raise BrokerError("the offline broker never sends orders (dry run)")
