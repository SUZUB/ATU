"""Minimum Sharpe for DSR >= 0.95: consistent with deflated_sharpe, monotone in trials and spread;
the registry's cross-trial Sharpes (one median per trial, last entry per seed)."""

import importlib.util
import json
import statistics
from pathlib import Path

import numpy as np
import pytest

from atu2.evaluation.dsr import deflated_sharpe, min_sharpe_for_dsr
from atu2.experiments.registry import Registry, trial_sharpes

REPO = Path(__file__).resolve().parents[2]


def test_minimum_sharpe_rises_with_trials_and_spread():
    a = min_sharpe_for_dsr(753, 40, 0.3)
    b = min_sharpe_for_dsr(753, 150, 0.3)
    c = min_sharpe_for_dsr(753, 150, 1.0)
    assert 0 < a < b < c
    # SR0 uses max(sampling variance of the Sharpe, cross-trial variance), as deflated_sharpe does: below
    # sqrt(252 / 752) = 0.58 annual, the cross-trial spread does not bind on 753 sessions
    assert min_sharpe_for_dsr(753, 150, 0.5) == pytest.approx(min_sharpe_for_dsr(753, 150, 0.2))
    assert min_sharpe_for_dsr(753, 1, 0.0) == pytest.approx(1.6449 * np.sqrt(252 / 752), rel=1e-3)  # plain PSR


def test_a_series_at_the_minimum_sharpe_sits_on_the_0_95_line():
    target = min_sharpe_for_dsr(753, 72, 0.3)
    z = np.random.default_rng(0).standard_normal(753)
    z = (z - z.mean()) / z.std(ddof=1)  # exact mean 0, std 1; skew/kurtosis near normal
    x = z * 0.01 + target / np.sqrt(252) * 0.01
    var_trials = (0.3 / np.sqrt(252)) ** 2
    assert deflated_sharpe(x, 72, var_trials) == pytest.approx(0.95, abs=0.01)


def test_trial_sharpes_take_one_median_per_trial_and_the_last_entry_per_seed(tmp_path):
    reg = Registry(tmp_path / "r.jsonl")
    for seed, v in ((1, 0.1), (2, 0.3), (3, 0.2), (1, 0.5)):  # seed 1 re-logged: the later value counts
        reg.record(
            run_id="x",
            config_hash="A",
            data_hash="d",
            seed=seed,
            status="ok",
            metrics={"net_sharpe_central": v},
            sha="s",
        )
    reg.record(
        run_id="y",
        config_hash="B",
        data_hash="d",
        seed=0,
        status="ok",
        metrics={"net_sharpe_at_central": -0.4},
        sha="s",
    )
    reg.record(run_id="z", config_hash="C", data_hash="d", seed=0, status="failed", metrics={}, sha="s")
    assert trial_sharpes(reg.entries()) == {"A": pytest.approx(0.3), "B": pytest.approx(-0.4)}


def test_table_script_reads_the_registry_and_prints_every_trial_count(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("mst", REPO / "scripts" / "min_sharpe_table.py")
    assert spec and spec.loader
    mst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mst)
    path = tmp_path / "registry.jsonl"
    rows = [
        {"config_hash": h, "seed": 0, "status": "ok", "metrics": {"net_sharpe_central": v}}
        for h, v in (("a", 0.1), ("b", 0.5), ("c", -0.2))
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert mst.main(["--registry", str(path)]) == 0
    out = capsys.readouterr().out
    std = statistics.stdev([0.1, 0.5, -0.2])
    assert f"registry std {std:.2f} (3 trials)" in out
    for n in (40, 72, 100, 150):
        assert f"\n{n:>6} | " in out
    assert mst.main(["--registry", str(tmp_path / "none.jsonl")]) == 0
    assert "assumed spreads only" in capsys.readouterr().out
