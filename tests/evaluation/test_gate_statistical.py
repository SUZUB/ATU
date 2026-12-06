"""T-EVAL-1 and T-EVAL-2: the whole gate on seeded synthetic markets (statistical, every commit)."""

from dataclasses import replace
from pathlib import Path

import pytest

from atu2.core.config import load_gate
from atu2.experiments.runner import gate_for_series, load_experiment, run_baselines, series_key
from tests.synthetic.frames import market_frame
from tests.synthetic.generators import planted_trend, random_walk

REPO = Path(__file__).resolve().parents[2]
GATE = load_gate(REPO / "configs" / "gate.yaml", REPO / "configs" / "gate.sha256")
# the configured experiment, narrowed to the one configuration (and its neighbours) the test judges
CFG = replace(
    load_experiment(REPO / "configs" / "backtest.yaml"),
    strategies=("tsmom",),
    directions=("long_short",),
    timings=("open_to_open",),
)
N_TRIALS = 16  # baselines x directions x (1 + 2 neighbours) would be 24; same order of magnitude


def _gate(market, strategy="tsmom"):
    series = run_baselines(CFG, market_frame(market), GATE)
    key = series_key(strategy, "long_short", CFG.main_timing)
    neighbours = [series[f"{key}@{s:g}"] for s in CFG.neighbour_scales]
    return gate_for_series(CFG, series[key], neighbours, GATE, gate_hash="test", n_trials=N_TRIALS)


@pytest.mark.parametrize("seed", [1, 2])
def test_t_eval_1_pure_noise_fails_and_placebo_shows_no_skill(seed):
    result = _gate(random_walk(n_assets=8, n_days=2500, seed=seed))
    assert result.verdict == "FAIL"
    placebo = next(c for c in result.checks if c.name == "placebo_p_value")
    assert placebo.passed and placebo.value > 0.2


@pytest.mark.parametrize("seed", [1, 2])
def test_t_eval_2_planted_trend_passes(seed):
    result = _gate(planted_trend(n_assets=8, n_days=2500, seed=seed))
    assert result.verdict == "PASS", result.reasons
