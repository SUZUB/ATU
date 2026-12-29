"""Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014), ported from the legacy orb_eval.py
without the scipy dependency (statistics.NormalDist and bias-corrected sample moments,
identical to scipy.stats.skew/kurtosis with bias=False).

On per-period (daily, not annualised) returns:
    SR     = mean / std
    sigma2 = 1 - skew * SR + (kurt - 1) / 4 * SR^2          (kurt is non-excess)
    v      = max(sigma2 / (T - 1), var_sr_trials)
    SR0    = sqrt(v) * ((1 - g) * z(1 - 1/N) + g * z(1 - 1/(N e)))     g = Euler-Mascheroni
    DSR    = Phi((SR - SR0) * sqrt(T - 1) / sqrt(sigma2))
SR0 is the Sharpe a best-of-N search shows by luck alone; N = the registry's trial count.
N <= 1 gives SR0 = 0 (the plain probabilistic Sharpe ratio).
"""

from statistics import NormalDist

import numpy as np
import numpy.typing as npt

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def sample_skew(x: npt.NDArray[np.float64]) -> float:
    """Bias-corrected sample skewness (scipy.stats.skew(x, bias=False))."""
    n = len(x)
    d = x - x.mean()
    m2, m3 = float(np.mean(d**2)), float(np.mean(d**3))
    if n < 3 or m2 == 0:
        return 0.0
    return float(m3 / m2**1.5 * np.sqrt(n * (n - 1)) / (n - 2))


def sample_kurtosis(x: npt.NDArray[np.float64]) -> float:
    """Bias-corrected non-excess kurtosis (scipy.stats.kurtosis(x, fisher=False, bias=False))."""
    n = len(x)
    d = x - x.mean()
    m2, m4 = float(np.mean(d**2)), float(np.mean(d**4))
    if n < 4 or m2 == 0:
        return 3.0
    g2 = m4 / m2**2 - 3.0
    return float(((n + 1) * g2 + 6.0) * (n - 1) / ((n - 2) * (n - 3)) + 3.0)


def expected_max_sharpe(n_trials: int, variance: float) -> float:
    """SR0: the per-period Sharpe the best of `n_trials` unskilled trials shows by luck."""
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    return float(
        np.sqrt(variance) * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n * np.e)))
    )


def deflated_sharpe(returns: npt.ArrayLike, n_trials: int, var_sr_trials: float | None = None) -> float:
    """Probability (0..1) that the true Sharpe exceeds the luck bar SR0 (see module docstring)."""
    x = np.asarray(returns, dtype=float).ravel()
    x = x[np.isfinite(x)]
    t = len(x)
    if t < 3 or np.std(x, ddof=1) == 0:
        return 0.0
    sr = float(np.mean(x) / np.std(x, ddof=1))
    sigma2 = max(1.0 - sample_skew(x) * sr + (sample_kurtosis(x) - 1.0) / 4.0 * sr**2, 1e-12)
    v = max(sigma2 / (t - 1), float(var_sr_trials or 0.0))
    sr0 = expected_max_sharpe(n_trials, v)
    return float(_N.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(sigma2)))


def min_sharpe_for_dsr(
    n_obs: int,
    n_trials: int,
    trial_sharpe_std_annual: float,
    level: float = 0.95,
    periods_per_year: int = 252,
) -> float:
    """
    Smallest annualised Sharpe whose deflated Sharpe probability reaches `level`, for normal
    returns (skew 0, kurtosis 3) over `n_obs` periods, with the cross-trial spread of Sharpe
    ratios `trial_sharpe_std_annual` (annual units) entering SR0 exactly as in deflated_sharpe.
    Bisection on the annual Sharpe in [-1, 20]; precision 1e-10.
    """
    var_trials = (trial_sharpe_std_annual / np.sqrt(periods_per_year)) ** 2

    def prob(sr_annual: float) -> float:
        sr = sr_annual / np.sqrt(periods_per_year)
        sigma2 = 1.0 + sr**2 / 2.0
        v = max(sigma2 / (n_obs - 1), var_trials)
        sr0 = expected_max_sharpe(n_trials, v)
        return float(_N.cdf((sr - sr0) * np.sqrt(n_obs - 1) / np.sqrt(sigma2)))

    lo, hi = -1.0, 20.0
    while hi - lo > 1e-10:
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if prob(mid) < level else (lo, mid)
    return hi
