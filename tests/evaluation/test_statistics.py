"""Ported statistics agree with the legacy orb_eval.py (and scipy); placebo and skill tests behave."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2.evaluation.bootstrap import block_bootstrap_ci
from atu2.evaluation.dsr import deflated_sharpe, expected_max_sharpe, sample_kurtosis, sample_skew
from atu2.evaluation.placebo import placebo_pvalue, random_direction_pvalue

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
oe = pytest.importorskip("orb_eval")  # legacy reference implementation (tests only; atu2 never imports it)
stats = pytest.importorskip("scipy.stats")

RNG = np.random.default_rng(0)
GOOD = RNG.normal(0.002, 0.01, 1000)
NOISE = RNG.normal(0.0, 0.01, 1000)


def test_bootstrap_matches_legacy_and_detects_an_edge():
    for kind in ("mean", "sharpe"):
        assert block_bootstrap_ci(GOOD, kind=kind, seed=3) == pytest.approx(
            oe.block_bootstrap_ci(GOOD, kind=kind, seed=3)
        )
    lo, _, p = block_bootstrap_ci(GOOD, kind="mean")
    assert lo > 0 and p < 0.05
    assert block_bootstrap_ci([1.0])[2] == 1.0
    with pytest.raises(ValueError):
        block_bootstrap_ci(GOOD, kind="median")  # type: ignore[arg-type]


@pytest.mark.parametrize("n_trials", [1, 5, 40])
def test_deflated_sharpe_matches_legacy(n_trials):
    for x in (GOOD, NOISE, RNG.standard_t(4, 800) * 0.01 + 0.0005):
        assert deflated_sharpe(x, n_trials) == pytest.approx(oe.deflated_sharpe(x, n_trials), abs=1e-9)
    assert deflated_sharpe(GOOD, 5) > 0.95 > deflated_sharpe(NOISE, 5)
    assert deflated_sharpe([0.0, 0.0, 0.0], 3) == 0.0 and expected_max_sharpe(1, 1.0) == 0.0


def test_moments_match_scipy():
    x = RNG.standard_t(5, 500)
    assert sample_skew(x) == pytest.approx(float(stats.skew(x, bias=False)))
    assert sample_kurtosis(x) == pytest.approx(float(stats.kurtosis(x, fisher=False, bias=False)))
    assert sample_skew(np.ones(5)) == 0.0 and sample_kurtosis(np.ones(5)) == 3.0


def test_more_trials_deflate_more():
    assert deflated_sharpe(GOOD * 0.3, 100) < deflated_sharpe(GOOD * 0.3, 2) < deflated_sharpe(GOOD * 0.3, 1)


def _assets(t=1500, n=6, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.RangeIndex(t)
    r = pd.DataFrame(rng.normal(0, 0.01, (t, n)), index=idx)
    return r


def test_random_direction_test_separates_skill_from_luck():
    r = _assets()
    oracle = np.sign(r) * 0.1  # knows the return: maximal direction skill
    assert random_direction_pvalue((oracle * r).to_numpy(), n_random=300) < 0.01
    assert random_direction_pvalue((-oracle * r).to_numpy(), n_random=300) > 0.99
    blind = pd.DataFrame(np.sign(np.random.default_rng(9).normal(size=r.shape)), index=r.index) * 0.1
    assert 0.02 < random_direction_pvalue((blind * r).to_numpy(), n_random=300) < 0.98
    assert random_direction_pvalue(np.zeros(10)) == 1.0


def test_placebo_shows_no_skill_even_for_a_perfect_signal():
    r = _assets()
    oracle = np.sign(r) * 0.1
    p = placebo_pvalue(oracle, r, n_placebo=15, n_boot=300, seed=4)
    assert 0.2 < p < 0.8  # random directions with the oracle's sizes: no skill
