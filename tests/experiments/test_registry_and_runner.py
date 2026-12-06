"""T-REG-1 (failed runs still count), T-DET-1 (same config, data and seed give identical metrics)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from atu2.core.config import load_gate
from atu2.experiments.registry import Registry, git_sha
from atu2.experiments.runner import (
    evaluate_run,
    load_experiment,
    load_series,
    main_keys,
    run_baselines,
    save_run,
    series_key,
)
from tests.synthetic.frames import market_frame
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
GATE = load_gate(REPO / "configs" / "gate.yaml", REPO / "configs" / "gate.sha256")
CFG = replace(load_experiment(REPO / "configs" / "backtest.yaml"), strategies=("tsmom", "long_only"))


def test_t_reg_1_failed_run_still_increases_the_trial_count(tmp_path):
    reg = Registry(tmp_path / "registry.jsonl")
    assert reg.trial_count() == 0 and reg.entries() == []
    a = reg.record(run_id="r1", config_hash="c1", data_hash="d", seed=1, status="ok", metrics={"sharpe": 1.0}, sha="s")
    b = reg.record(
        run_id="r2", config_hash="c2", data_hash="d", seed=1, status="failed", details={"error": "boom"}, sha="s"
    )
    assert (a["trial_index"], b["trial_index"]) == (1, 2) and reg.trial_count() == 2
    c = reg.record(run_id="r3", config_hash="c1", data_hash="d", seed=1, status="ok", sha="s")  # reproduction
    assert c["trial_index"] == 1 and reg.trial_count() == 2
    lines = (tmp_path / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[1])["status"] == "failed"


def test_git_sha_outside_a_repository(tmp_path):
    assert git_sha(tmp_path / "missing") == "unknown"
    assert len(git_sha(REPO).split("+")[0]) == 40


def test_t_det_1_two_runs_give_identical_metrics_and_reload_exactly(tmp_path):
    pf = market_frame(planted_trend(n_assets=4, n_days=1200, seed=3))
    reg = Registry(tmp_path / "registry.jsonl")
    folders = []
    for run_id in ("run-a", "run-b"):
        series = run_baselines(CFG, pf, GATE)
        folders.append(save_run(CFG, pf, series, GATE, run_id=run_id, runs_dir=tmp_path, registry=reg))
    a, b = (json.loads((f / "results.json").read_text(encoding="utf-8")) for f in folders)
    assert a["results"] == b["results"] and a["data_hash"] == b["data_hash"]
    assert a["trial_count"] == b["trial_count"] == len(series)  # a reproduction is not a new trial
    key = series_key("tsmom", "long_short", "open_to_open")
    again = load_series(folders[0], key, "open_to_open")
    assert again.net.equals(series[key].net) and again.weights.equals(series[key].weights)
    # every configuration starts and ends on the same dates
    assert len({(s.gross.index[0], s.gross.index[-1]) for k, s in series.items() if "close" not in k}) == 1
    # borrow reported with and without; exposure stats everywhere; capped main run, uncapped variant
    r = a["results"]
    main = r[key]
    variant = r[series_key("tsmom", "long_short", "open_to_open", uncapped=True)]
    assert main["net_sharpe_at_central_without_borrow"] >= main["sweep"]["2"]["sharpe"]  # borrow only costs
    assert main["borrow_cost_per_year"] > 0 and CFG.borrow_bps_per_year == 50.0
    assert main["gross_exposure"]["max"] <= CFG.baselines.max_gross_exposure + 1e-12
    assert variant["gross_exposure"]["max"] >= main["gross_exposure"]["max"]
    assert all({"mean", "p95", "max"} <= set(v["gross_exposure"]) for v in r.values())
    gates = evaluate_run(folders[0], CFG, GATE, "gh", reg)
    assert set(gates["gates"]) == set(main_keys(CFG)) and (folders[0] / "gate.json").exists()


def test_config_checks():
    with pytest.raises(ValueError):
        replace(CFG, main_timing="close_to_close", timings=("open_to_open",)).validate()
