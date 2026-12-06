"""Moving-block bootstrap confidence intervals (FR-15), ported from the legacy orb_eval.py.

Blocks of `block` consecutive days keep short-range autocorrelation intact. Units: `returns`
are daily fractions; the Sharpe statistic is annualised with `periods_per_year`.
"""

from typing import Literal

import numpy as np
import numpy.typing as npt

from atu2.core.metrics import TRADING_DAYS_PER_YEAR


def block_bootstrap_ci(
    returns: npt.ArrayLike,
    *,
    kind: Literal["mean", "sharpe"] = "sharpe",
    block: int = 5,
    n_boot: int = 2000,
    alpha: float = 0.05,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    seed: int = 0,
) -> tuple[float, float, float]:
    """
    (lo, hi, share <= 0): the (alpha/2, 1 - alpha/2) percentile interval of the bootstrap
    statistic and the share of bootstrap statistics at or below zero (a one-sided p-value
    for "the statistic is positive"). NaN interval and 1.0 with fewer than 2 points.
    """
    x = np.asarray(returns, dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan"), float("nan"), 1.0
    if kind not in ("mean", "sharpe"):
        raise ValueError("kind must be 'mean' or 'sharpe'")
    block = int(max(1, min(block, n)))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    samples = x[idx]
    if kind == "mean":
        stat = samples.mean(axis=1)
    else:
        sd = samples.std(axis=1, ddof=1)
        safe = np.where(sd > 0, sd, 1.0)
        stat = np.where(sd > 0, samples.mean(axis=1) / safe * np.sqrt(periods_per_year), 0.0)
    lo, hi = np.percentile(stat, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(np.mean(stat <= 0))
