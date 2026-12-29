"""Tiered costs end to end offline (ADR 0012, T-E2E-1): `data spreads` writes an unapproved draft;
`cost-sensitivity` refuses until the owner approves it, then reports flat vs tiered costs."""

import json

import yaml

from atu2 import cli
from atu2.core.credentials import CREDENTIAL_ENV_VARS
from atu2.data.cache import BarCache
from tests.data.fakes import CREDS, make_bars
from tests.synthetic.frames import write_cache
from tests.synthetic.generators import planted_trend
from tests.test_cli_backtest import (
    REPO,
    _FakeQuotes,
    run,
    small_config,  # noqa: F401  (a pytest fixture, used by name)
)

TICKERS = ["A00", "A01", "A02", "A03"]


def test_spreads_draft_then_sensitivity_only_after_approval(tmp_path, capsys, monkeypatch, small_config):  # noqa: F811
    for name in CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APCA_API_KEY_ID", CREDS.key_id)
    monkeypatch.setenv("APCA_API_SECRET_KEY", CREDS.secret)
    data_cfg = yaml.safe_load((REPO / "configs" / "data.yaml").read_text(encoding="utf-8"))
    data_cfg["download"]["data_dir"] = str(tmp_path / "data")
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    cache = BarCache(tmp_path / "data" / "raw" / "sip", "sip")
    for i, t in enumerate(TICKERS):
        cache.write(t, make_bars("2026-06-01", 140, seed=i, price=50.0 * (i + 1)), "sip")
    monkeypatch.setattr(cli, "make_quote_client", lambda c, creds: _FakeQuotes(credentials=creds, settings=c.spreads))
    code, out = run(capsys, "data", "spreads", "--data-config", cfg_path, "--tickers", *TICKERS)
    assert code == 0, out
    draft = next((tmp_path / "data" / "reports").glob("cost_tiers_draft_*.yaml"))
    assert "approved: false" in draft.read_text(encoding="utf-8") and "NOT APPLIED" in out

    write_cache(planted_trend(n_assets=4, n_days=1500, seed=2), tmp_path / "cache")
    runs = tmp_path / "runs"
    code, out = run(
        capsys,
        "backtest",
        "--config",
        small_config,
        "--data-dir",
        tmp_path / "cache",
        "--all-cached",
        "--synthetic",
        "--runs-dir",
        runs,
    )
    assert code == 0, out
    run_id = out.split("next: atu2 evaluate --run ")[1].split()[0]
    tiers = tmp_path / "cost_tiers.yaml"
    code, out = run(capsys, "cost-sensitivity", "--run", run_id, "--runs-dir", runs, "--tiers", tiers)
    assert code == 1 and "does not exist" in out
    tiers.write_text(draft.read_text(encoding="utf-8"), encoding="utf-8")
    code, out = run(capsys, "cost-sensitivity", "--run", run_id, "--runs-dir", runs, "--tiers", tiers)
    assert code == 1 and "not approved" in out
    data = yaml.safe_load(tiers.read_text(encoding="utf-8"))
    data["approved"] = True  # the owner's flip (test only)
    tiers.write_text(yaml.safe_dump(data), encoding="utf-8")
    code, out = run(capsys, "cost-sensitivity", "--run", run_id, "--runs-dir", runs, "--tiers", tiers)
    assert code == 0, out
    assert "not the gate" in out and "tsmom/long_short/open_to_open" in out
    r = json.loads((runs / run_id / "cost_sensitivity.json").read_text(encoding="utf-8"))
    s = r["series"]["tsmom/long_short/open_to_open"]
    assert set(s["flat_sharpe"]) == {"0", "1", "2", "3", "5"}
    assert abs(sum(s["turnover_share"].values()) - 1.0) < 1e-9
    assert r["hard_to_borrow"] == []  # the fake quotes flag only BBB
