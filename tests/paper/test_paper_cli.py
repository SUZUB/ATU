"""`atu2 paper run` / `atu2 paper kill` end to end on a tiny synthetic market (T-E2E-1): locked without
the unlock file and the M5b result, ensemble refused after a failed Gate B, FALLBACK dry run without
any network, PAPER orders only to the paper endpoint (recorded responses)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from atu2 import cli
from atu2.cli import main
from atu2.core.errors import HoldoutAccessError
from tests.experiments.test_m5a import _cli_args, _tiny_plan
from tests.experiments.test_m5b import _market_with_holdout
from tests.paper.fakes import Recorded, RecordedHttp
from tests.synthetic.generators import planted_trend

LAST = planted_trend(n_assets=4, n_days=2250, seed=5, start="2016-01-04").prices.index[-1]
NOW = pd.Timestamp(f"{LAST.date()} 21:00", tz="America/New_York").isoformat()


@pytest.fixture(scope="module")
def market(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("paper")
    _market_with_holdout(root)
    return root


def _args(root: Path, *extra: str) -> list[str]:
    plan, record = _tiny_plan(root, cap=100)
    return ["paper", "run", "--repo", str(root), "--now", NOW, *_cli_args(root, plan, record, "runs")[:-2], *extra]


def _gate(root: Path, verdict: str) -> None:
    (root / "runs" / "m5b").mkdir(parents=True, exist_ok=True)
    (root / "runs" / "m5b" / "holdout.json").write_text(json.dumps({"verdict": verdict}), encoding="utf-8")


def _no_network(*a, **k):
    raise AssertionError("network used")


def test_paper_run_is_locked_without_the_unlock_file(market):
    unlock = market / "holdout_unlock.txt"
    unlock.unlink(missing_ok=True)
    with pytest.raises(HoldoutAccessError):
        main(_args(market))


def test_paper_run_needs_the_m5b_result_and_a_passed_gate_for_the_ensemble(market, capsys):
    (market / "holdout_unlock.txt").write_text("test only\n", encoding="utf-8")
    (market / "runs" / "m5b" / "holdout.json").unlink(missing_ok=True)
    assert main(_args(market)) == 1
    assert "after the M5b holdout evaluation" in capsys.readouterr().out
    _gate(market, "FAIL")
    assert main(_args(market)) == 1
    assert "only --signal fallback (FALLBACK)" in capsys.readouterr().out


def test_fallback_dry_run_uses_no_network(market, capsys, monkeypatch):
    (market / "holdout_unlock.txt").write_text("test only\n", encoding="utf-8")
    _gate(market, "FAIL")
    monkeypatch.setattr(cli, "requests_http", _no_network)
    assert main(_args(market, "--signal", "fallback")) in (0, cli.EXIT_PAPER_ALERTS)
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "FALLBACK" in out
    report = market / "runs" / "paper" / str(LAST.date()) / "report-dry-run.md"
    assert "FALLBACK" in report.read_text(encoding="utf-8") and "nothing was sent" in report.read_text(encoding="utf-8")


def test_send_posts_opg_orders_to_the_paper_endpoint_only(market, capsys, monkeypatch, tmp_path):
    (market / "holdout_unlock.txt").write_text("test only\n", encoding="utf-8")
    _gate(market, "FAIL")
    http = RecordedHttp(
        {
            ("GET", "/v2/account"): Recorded(200, {"equity": "100000"}),
            ("GET", "/v2/positions"): Recorded(200, []),
            ("GET", "/v2/orders:by_client_order_id"): Recorded(404, {}, "not found"),
            ("POST", "/v2/orders"): Recorded(200, {"status": "accepted"}),
        }
    )
    monkeypatch.setattr(cli, "requests_http", lambda: http)
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key-id")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret-not-real")  # pragma: allowlist secret
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET", raising=False)
    (market / "runs" / "paper" / "state-paper.json").unlink(missing_ok=True)
    code = main(_args(market, "--signal", "fallback", "--send"))
    out = capsys.readouterr().out
    assert code in (0, cli.EXIT_PAPER_ALERTS), out
    assert "test-secret-not-real" not in out
    posts = [c for c in http.calls if c["method"] == "POST"]
    assert posts  # the synthetic trends give long FALLBACK positions
    assert all(c["url"] == "https://paper-api.alpaca.markets/v2/orders" for c in http.calls if c["method"] == "POST")
    assert all(c["json"]["time_in_force"] == "opg" for c in posts)
    assert all(c["json"]["client_order_id"].startswith(f"atu2-{LAST:%Y%m%d}-") for c in posts)


def test_paper_kill_engages_the_switch(market, capsys):
    assert main(["paper", "kill", "--repo", str(market), "--reason", "test"]) == 0
    assert (market / "runs" / "paper" / "KILL").read_text(encoding="utf-8").strip().endswith("owner: test")
    (market / "runs" / "paper" / "KILL").unlink()  # the owner's manual restart (test only)
