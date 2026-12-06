"""Gate checks (FR-15, FR-18), metrics, cost sweep and the one-page report."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest
from atu2.core.config import load_gate
from atu2.core.types import GateCheck, GateResult
from atu2.evaluation.cost_sweep import cost_sweep, tiered_summary
from atu2.evaluation.gate import evaluate_gate
from atu2.evaluation.metrics import breakeven_bps, summary
from atu2.evaluation.report import equity_svg, render

REPO = Path(__file__).resolve().parents[2]
GATE = load_gate(REPO / "configs" / "gate.yaml", REPO / "configs" / "gate.sha256")


def _rs(edge=0.0005, n=1000, seed=0, flip_every=5):
    rng = np.random.default_rng(seed)
    idx = pd.RangeIndex(n)
    r = pd.DataFrame(rng.normal(edge, 0.01, (n, 2)), index=idx, columns=["A", "B"])
    w = pd.DataFrame(0.5, index=idx, columns=["A", "B"])
    w.iloc[::flip_every, 0] = 0.4  # some turnover
    return run_backtest(w, r, CostModel.flat(2.0), "open_to_open")


def test_breakeven_and_summary_by_hand():
    rs = _rs()
    be = breakeven_bps(rs)
    assert be == pytest.approx(rs.gross.mean() / rs.turnover.mean() * 1e4)
    sweep = cost_sweep(rs, [0.0, be])
    assert sweep.loc[be, "ann_return"] == pytest.approx(0.0, abs=1e-12)
    assert sweep.loc[0.0, "sharpe"] == pytest.approx(sweep.loc[0.0, "gross_sharpe"])
    assert list(sweep.index) == [0.0, be]
    s = summary(rs)
    assert set(s) >= {"sharpe", "sortino", "max_drawdown", "hit_rate", "turnover", "breakeven_bps"}
    flat = run_backtest(rs.weights * 0 + 0.5, rs.asset_returns, CostModel.flat(2.0), "x")
    flat_be = breakeven_bps(flat)  # one initial trade only: tiny turnover, huge break-even
    assert flat_be > 1000
    zero = run_backtest(rs.weights * 0, rs.asset_returns, CostModel.flat(2.0), "x")
    assert breakeven_bps(zero) == 0.0


def test_cost_sweep_is_monotone_and_tiered_costs_sit_between():
    rs = _rs()
    sweep = cost_sweep(rs, GATE.reported_cost_levels_bps)
    assert list(sweep.index) == [0.0, 1.0, 2.0, 3.0, 5.0]
    assert sweep["sharpe"].is_monotonic_decreasing
    tiered = tiered_summary(rs, {"A": 1.0, "B": 5.0})
    assert sweep.loc[5.0, "sharpe"] <= tiered["sharpe"] <= sweep.loc[1.0, "sharpe"]


def test_gate_passes_a_strong_edge_and_lists_every_failure_of_a_weak_one():
    strong = _rs(edge=0.002)
    g = evaluate_gate(strong, GATE, "h", n_trials=3, placebo_p=0.5, neighbour_net_sharpes=[2.0, 2.5])
    assert g.passed and g.verdict == "PASS" and g.reasons == [] and len(g.checks) == 5 and g.gate_hash == "h"
    weak = _rs(edge=-0.001)
    g = evaluate_gate(weak, GATE, "h", n_trials=30, placebo_p=0.05, neighbour_net_sharpes=[])
    assert g.verdict == "FAIL"
    failed = {c.name for c in g.checks if not c.passed}
    assert failed == {
        "net_sharpe_at_central_cost",
        "deflated_sharpe_probability",
        "breakeven_cost_multiple",
        "placebo_p_value",
        "neighbour_sharpe_retention",
    }


def test_neighbour_retention_and_placebo_boundaries():
    rs = _rs(edge=0.002)
    sr = next(
        c.value
        for c in evaluate_gate(rs, GATE, "h", n_trials=1, placebo_p=0.5, neighbour_net_sharpes=[1.0]).checks
        if c.name == "net_sharpe_at_central_cost"
    )
    half = evaluate_gate(rs, GATE, "h", n_trials=1, placebo_p=0.10, neighbour_net_sharpes=[sr * 0.49])
    names = {c.name for c in half.checks if not c.passed}
    assert names == {"neighbour_sharpe_retention", "placebo_p_value"}  # p must be strictly above 0.10


def test_gate_result_without_checks_is_not_a_pass():
    assert not GateResult((), "h").passed
    assert GateResult((GateCheck("x", 1.0, 0.0, True, "ok"),), "h").verdict == "PASS"


def test_report_renders_tables_gate_and_svg():
    rs = _rs(edge=0.001)
    sweep = cost_sweep(rs, GATE.reported_cost_levels_bps)
    results = {
        "run_id": "r1",
        "experiment": "e",
        "first_price_date": "2010-01-04",
        "last_price_date": "2015-01-02",
        "tickers": ["A", "B"],
        "data_hash": "abcdef0123456789abcdef",
        "trial_count": 4,
        "central_cost_bps": 2.0,
        "cost_levels_bps": [0.0, 1.0, 2.0, 3.0, 5.0],
        "results": {
            "k/ls/oo": {
                "sweep": {f"{b:g}": v for b, v in sweep.to_dict(orient="index").items()},
                "net_sharpe_at_central_without_borrow": 0.5,
                "gross_exposure": {"mean": 1.2, "p95": 1.9, "max": 2.0},
            }
        },
    }
    gates = {"gate_hash": "gh", "trial_count": 4, "gates": {"k/ls/oo": {"verdict": "FAIL", "reasons": ["x too low"]}}}
    md, page = render(results, gates, {"k/ls/oo": rs.net}, ["k/ls/oo"], [])
    assert "| k/ls/oo |" in md and "**FAIL**" in md and "x too low" in md and "`gh`" in md
    assert "<svg" in page and "<polyline" in page
    assert "| k/ls/oo | 1.20 | 1.90 | 2.00 | 0.50 |" in md
    md3, _ = render(results, None, {}, ["k/ls/oo"], [], variant_keys=["k/ls/oo"])
    assert "without the portfolio gross cap" in md3
    md2, _ = render(results, None, {}, ["k/ls/oo"], ["k/ls/oo"])
    assert "Not evaluated yet" in md2 and "Timing comparison" in md2
    assert equity_svg({}, "t") == ""
    flat_curve = equity_svg({"z": pd.Series([0.0, 0.0])}, "t")
    assert "polyline" in flat_curve and not math.isnan(0.0)
