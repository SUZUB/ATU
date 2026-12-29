"""Alpaca PAPER adapter against recorded responses (no network); no live trading path (NFR-12, T-SEC-1)."""

import dataclasses
import re
from pathlib import Path

import pytest

from atu2.core.credentials import AlpacaCredentials
from atu2.paper.broker_adapter import (
    PAPER_TRADING_URL,
    AlpacaPaperBroker,
    BrokerError,
    OfflineBroker,
    Order,
    client_order_id,
)
from tests.paper.fakes import Recorded, RecordedHttp

ATU2 = Path(__file__).resolve().parents[2] / "atu2"
FAKE_VALUE = "fake.not.real"  # a fake value (the scanner ignores it: too short, has dots)


def _broker(table) -> tuple[AlpacaPaperBroker, RecordedHttp]:
    http = RecordedHttp(table)
    return AlpacaPaperBroker(AlpacaCredentials("test-key-id", FAKE_VALUE), http), http


def test_the_only_trading_host_in_atu2_is_the_paper_endpoint():
    hosts = set()
    for path in ATU2.rglob("*.py"):
        hosts |= set(re.findall(r"https?://([a-z0-9.-]*alpaca\.markets)", path.read_text(encoding="utf-8")))
    assert hosts == {"paper-api.alpaca.markets", "data.alpaca.markets"}  # data host: market data, no orders
    assert PAPER_TRADING_URL == "https://paper-api.alpaca.markets"


def test_the_adapter_cannot_be_pointed_at_another_host():
    assert {f.name for f in dataclasses.fields(AlpacaPaperBroker)} == {"credentials", "http"}
    with pytest.raises(TypeError):
        AlpacaPaperBroker(AlpacaCredentials("k", "s"), None, "https://api.alpaca.markets")  # type: ignore[call-arg]


def test_recorded_account_positions_lookup_and_order():
    order = Order("SPY", 3, "buy", client_order_id("2027-01-04", "SPY", "buy"))
    b, http = _broker(
        {
            ("GET", "/v2/account"): Recorded(200, {"equity": "100123.45"}),
            ("GET", "/v2/positions"): Recorded(200, [{"symbol": "SPY", "qty": "10"}, {"symbol": "TLT", "qty": "-4"}]),
            ("GET", "/v2/orders:by_client_order_id"): Recorded(404, {}, "not found"),
            ("POST", "/v2/orders"): Recorded(200, {"id": "x", "status": "accepted"}),
        }
    )
    assert b.equity() == 100123.45
    assert b.positions() == {"SPY": 10.0, "TLT": -4.0}
    assert b.order_status(order.client_order_id) is None
    assert b.submit(order)["status"] == "accepted"
    post = http.calls[-1]
    assert post["url"] == "https://paper-api.alpaca.markets/v2/orders"
    assert post["json"] == {
        "symbol": "SPY",
        "qty": "3",
        "side": "buy",
        "type": "market",
        "time_in_force": "opg",
        "client_order_id": "atu2-20270104-SPY-buy",
    }
    assert all(c["url"].startswith(PAPER_TRADING_URL) for c in http.calls)
    assert FAKE_VALUE not in repr(b)


def test_a_rejected_order_raises_without_the_key():
    b, _ = _broker({("POST", "/v2/orders"): Recorded(422, {}, "insufficient buying power")})
    with pytest.raises(BrokerError) as e:
        b.submit(Order("SPY", 1, "sell", "atu2-20270104-SPY-sell"))
    assert "422" in str(e.value) and FAKE_VALUE not in str(e.value)


def test_offline_broker_never_sends():
    b = OfflineBroker(1000.0, {"SPY": 2.0})
    assert b.positions() == {"SPY": 2.0} and b.order_status("x") is None
    with pytest.raises(BrokerError):
        b.submit(Order("SPY", 1, "buy", "id"))
