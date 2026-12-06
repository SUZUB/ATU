"""Reference values recorded from the legacy orb_eval.py and scipy (2026-12-06), so the ports are
checked even where scipy is not installed (CI)."""

import numpy as np
import pytest

from atu2.evaluation.bootstrap import block_bootstrap_ci
from atu2.evaluation.dsr import deflated_sharpe, sample_kurtosis, sample_skew

X = np.random.default_rng(42).standard_t(5, 300) * 0.01 + 0.0008


def test_moments_match_recorded_scipy_values():
    assert sample_skew(X) == pytest.approx(-0.22600328668483632, rel=1e-12)
    assert sample_kurtosis(X) == pytest.approx(4.75695850786358, rel=1e-12)


@pytest.mark.parametrize(
    ("n_trials", "expected"), [(1, 0.815296177006559), (10, 0.2491982774330781), (100, 0.051232457599114226)]
)
def test_deflated_sharpe_matches_recorded_legacy_values(n_trials, expected):
    assert deflated_sharpe(X, n_trials) == pytest.approx(expected, rel=1e-9)


def test_bootstrap_matches_recorded_legacy_values():
    lo, hi, p = block_bootstrap_ci(X, kind="sharpe", seed=5, n_boot=500)
    assert (lo, hi, p) == pytest.approx((-1.0209959384005254, 2.2630582919027695, 0.208), rel=1e-12)
