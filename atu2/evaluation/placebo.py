"""Random-direction skill test and random-direction placebo (FR-15), generalised from the legacy
orb_eval.random_direction_test to a portfolio of assets.

Both use block sign flips: one random sign per asset per block of `block_days` consecutive
days, so the random alternatives keep the persistence of real positions (a per-day flip
would understate the variance of persistent positions and overstate significance).

`random_direction_pvalue` (diagnostic): the strategy's per-asset daily contributions
c_t,i = w_t,i * R_t,i against `n_random` copies with block-flipped signs; the p-value is the
share of copies whose total is at least the observed one (small = the chosen directions
add value beyond their sizes and timing of exposure).

`placebo_pvalue` (the gate's placebo, configs/gate.yaml min_placebo_p_value): `n_placebo`
random-direction signals |w_t,i| * s_i,block are run through the same gross-return
calculation, and each placebo's one-sided block-bootstrap p-value for "Sharpe > 0" is
taken. The reported value is their median: about 0.5 for a correct harness; a small value
means random signals look skilled, i.e. the harness itself is broken.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd

from atu2.evaluation.bootstrap import block_bootstrap_ci

BATCH = 50


def _block_signs(rng: np.random.Generator, k: int, t: int, n: int, block_days: int) -> npt.NDArray[np.float64]:
    """(k, t, n) array of +/-1, constant within blocks of `block_days` rows per asset."""
    n_blocks = -(-t // block_days)
    signs = rng.integers(0, 2, size=(k, n_blocks, n)).astype(np.float64) * 2.0 - 1.0
    out: npt.NDArray[np.float64] = np.repeat(signs, block_days, axis=1)[:, :t, :]
    return out


def random_direction_pvalue(
    contributions: npt.ArrayLike, n_random: int = 1000, block_days: int = 21, seed: int = 0
) -> float:
    """p-value of the observed directions against block-random ones (see module docstring)."""
    c = np.nan_to_num(np.asarray(contributions, dtype=float))
    if c.ndim == 1:
        c = c[:, None]
    if not np.any(c):
        return 1.0
    observed = float(c.sum())
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_random:
        k = min(BATCH, n_random - done)
        totals = np.einsum("ktn,tn->k", _block_signs(rng, k, c.shape[0], c.shape[1], block_days), c)
        hits += int(np.sum(totals >= observed - 1e-15))
        done += k
    return hits / n_random


def placebo_pvalue(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    *,
    n_placebo: int = 20,
    block_days: int = 21,
    n_boot: int = 500,
    seed: int = 0,
) -> float:
    """Median one-sided bootstrap p-value of random-direction placebos (see module docstring)."""
    w = np.abs(np.nan_to_num(weights.to_numpy(dtype=float)))
    r = np.nan_to_num(asset_returns.to_numpy(dtype=float))
    rng = np.random.default_rng(seed)
    signs = _block_signs(rng, n_placebo, w.shape[0], w.shape[1], block_days)
    pvals = []
    for k in range(n_placebo):
        gross = (signs[k] * w * r).sum(axis=1)
        _, _, p_le0 = block_bootstrap_ci(gross, kind="sharpe", block=block_days, n_boot=n_boot, seed=seed + 1 + k)
        pvals.append(p_le0)
    return float(np.median(pvals))
