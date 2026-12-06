"""FR-22 (backtest, evaluate, report, data spreads): end to end offline on synthetic samples (T-E2E-1)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from atu2 import cli
from atu2.core.credentials import CREDENTIAL_ENV_VARS
from atu2.data.cache import BarCache
from atu2.data.settings import universe_hash
from atu2.data.spreads import AlpacaQuoteClient
from tests.data.fakes import CREDS, make_bars
from tests.synthetic.frames import write_cache
from tests.synthetic.generators import planted_trend, random_walk

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def small_config(tmp_path):
    """The real experiment config with fewer bootstrap and placebo draws (speed only)."""
    cfg = yaml.safe_load((REPO / "configs" / "backtest.yaml").read_text(encoding="utf-8"))
    cfg["strategies"] = ["tsmom", "long_only"]
    cfg["evaluation"].update(
        bootstrap_samples=200, skill_random_draws=100, placebo_runs=5, placebo_bootstrap_samples=100
    )
    path = tmp_path / "backtest.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    return code, capsys.readouterr().out


def test_backtest_evaluate_report_end_to_end(tmp_path, small_config, capsys):
    write_cache(planted_trend(n_assets=4, n_days=1500, seed=2), tmp_path / "cache")
    runs = tmp_path / "runs"
    common = ["--runs-dir", runs]
    code, out = run(
        capsys,
        "backtest",
        "--config",
        small_config,
        "--data-dir",
        tmp_path / "cache",
        "--all-cached",
        "--synthetic",
        *common,
    )
    assert code == 0, out
    assert "holdout from 2023-12-05 is not loaded" in out and "tsmom/long_short/open_to_open" in out and "shift" in out
    run_id = out.split("next: atu2 evaluate --run ")[1].split()[0]
    code, out = run(capsys, "evaluate", "--run", run_id, *common)
    assert code == 0 and "gate hash ffea7119" in out and ("PASS" in out or "FAIL" in out)
    code, out = run(capsys, "report", "--run", run_id, *common)
    assert code == 0 and "## Gate" in out and (runs / run_id / "report.html").exists()
    # Gate A determinism: a second identical run has identical metrics
    code, out2 = run(
        capsys,
        "backtest",
        "--config",
        small_config,
        "--data-dir",
        tmp_path / "cache",
        "--all-cached",
        "--synthetic",
        *common,
    )
    second = out2.split("next: atu2 evaluate --run ")[1].split()[0]
    code, out = run(capsys, "report", "--run", run_id, "--compare", second, *common)
    assert code == 0 and "IDENTICAL" in out
    entries = [json.loads(x) for x in (runs / "registry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2 * len({e["config_hash"] for e in entries})


def test_metrics_that_differ_are_reported(tmp_path, small_config, capsys):
    runs = tmp_path / "runs"
    for i, gen in enumerate((planted_trend, random_walk)):
        write_cache(gen(n_assets=3, n_days=900, seed=1), tmp_path / f"c{i}")
        run(
            capsys,
            "backtest",
            "--config",
            small_config,
            "--data-dir",
            tmp_path / f"c{i}",
            "--all-cached",
            "--synthetic",
            "--runs-dir",
            runs,
        )
    a, b = sorted(p.name for p in runs.iterdir() if p.is_dir())
    code, out = run(capsys, "report", "--run", a, "--compare", b, "--runs-dir", runs)
    assert code == 1 and "DIFFER" in out


def test_implausible_sharpe_on_real_data_stops(tmp_path, small_config, capsys):
    write_cache(planted_trend(n_assets=6, n_days=1500, seed=2, drift_to_vol=0.4), tmp_path / "cache")
    code, out = run(
        capsys,
        "backtest",
        "--config",
        small_config,
        "--data-dir",
        tmp_path / "cache",
        "--all-cached",
        "--runs-dir",
        tmp_path / "runs",
    )
    assert code == cli.EXIT_IMPLAUSIBLE and "treat as a bug" in out


def test_backtest_refuses_without_tickers_and_stops_on_bad_data(tmp_path, small_config, capsys):
    cache = BarCache(tmp_path / "cache" / "raw" / "sip", "sip")
    code, out = run(
        capsys, "backtest", "--config", small_config, "--data-dir", tmp_path / "cache", "--runs-dir", tmp_path / "r"
    )
    # default: the confirmed universe (37 tickers), which this empty cache does not hold
    assert code == 1 and "no cached development data" in out
    proposed = tmp_path / "universe.yaml"
    data = yaml.safe_load((REPO / "configs" / "universe.yaml").read_text(encoding="utf-8"))
    data["status"] = "proposed"
    del data["confirmed"], data["confirmed_on"]
    proposed.write_text(yaml.safe_dump(data), encoding="utf-8")
    record = tmp_path / "universe.sha256"
    record.write_text(universe_hash(proposed), encoding="utf-8")
    code, out = run(
        capsys,
        "backtest",
        "--config",
        small_config,
        "--data-dir",
        tmp_path / "cache",
        "--universe",
        proposed,
        "--universe-record",
        record,
        "--runs-dir",
        tmp_path / "r",
    )
    assert code == 2 and "not confirmed" in out
    bars = make_bars("2019-01-02", 600, seed=1)
    bars.iloc[300:, bars.columns.get_loc("adj_close")] *= 0.5
    cache.write("AAA", bars, "sip")
    code, out = run(
        capsys,
        "backtest",
        "--config",
        small_config,
        "--data-dir",
        tmp_path / "cache",
        "--tickers",
        "AAA",
        "--runs-dir",
        tmp_path / "r",
    )
    assert code == 1 and "STOP" in out and "failed validation" in out


def test_backtest_refuses_a_config_that_contradicts_the_protocol(tmp_path, small_config, capsys):
    cfg = yaml.safe_load(small_config.read_text(encoding="utf-8"))
    cfg["main_timing"] = "close_to_close"
    small_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    code, out = run(capsys, "backtest", "--config", small_config, "--all-cached", "--runs-dir", tmp_path / "r")
    assert code == 2 and "protocol" in out


class _FakeQuotes(AlpacaQuoteClient):
    def half_spreads(self, symbol, windows):
        self.requests_made += len(windows)
        return np.array([0.5, 1.0, 1.5]) * (1 + len(symbol) % 3)

    def borrow_flags(self, symbol):
        return {"shortable": True, "easy_to_borrow": symbol != "BBB"}


def test_data_spreads_prints_the_table_and_applies_nothing(tmp_path, capsys, monkeypatch):
    for name in CREDENTIAL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APCA_API_KEY_ID", CREDS.key_id)
    monkeypatch.setenv("APCA_API_SECRET_KEY", CREDS.secret)
    data_cfg = yaml.safe_load((REPO / "configs" / "data.yaml").read_text(encoding="utf-8"))
    data_cfg["download"]["data_dir"] = str(tmp_path / "data")
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    cache = BarCache(tmp_path / "data" / "raw" / "sip", "sip")
    for i, t in enumerate(["AAA", "BBB", "CCCC"]):
        cache.write(t, make_bars("2026-06-01", 140, seed=i, price=50.0 * (i + 1)), "sip")
    monkeypatch.setattr(cli, "make_quote_client", lambda c, creds: _FakeQuotes(credentials=creds, settings=c.spreads))
    code, out = run(capsys, "data", "spreads", "--data-config", cfg_path, "--tickers", "AAA", "BBB", "CCCC")
    assert code == 0, out
    assert "cost-tier calibration" in out and "HARD TO BORROW?" in out and "NOT APPLIED" in out
    assert CREDS.key_id not in out and CREDS.secret not in out
    report = json.loads(next((tmp_path / "data" / "reports").glob("spreads_*.json")).read_text(encoding="utf-8"))
    assert {r["ticker"] for r in report["table"]} == {"AAA", "BBB", "CCCC"} and len(report["tiers"]) == 3
    code, out = run(capsys, "data", "spreads", "--data-config", cfg_path, "--tickers", "ZZZ")
    assert code == 2 and "no cached bars" in out
    monkeypatch.delenv("APCA_API_KEY_ID")
    assert run(capsys, "data", "spreads", "--data-config", cfg_path, "--tickers", "AAA")[0] == 2
