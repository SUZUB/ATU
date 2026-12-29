"""Position caps for the paper bot (FR-19, FR-20, T-EXE-1).

Weights are fractions of account equity per asset (signed; short is negative).
1. Every |w_i| is clipped to `max_position` (fraction of equity per asset).
2. If sum_i |w_i| still exceeds `max_gross` (fraction of equity), all weights are scaled down by the
   same factor so the sum equals `max_gross`; directions and relative sizes are kept.
Turnover is sum_i |w_i - w_prev_i| (fraction of equity traded in one rebalance).
"""

from collections.abc import Mapping

import numpy as np

from atu2.core.errors import ConfigError


def cap_weights(weights: Mapping[str, float], max_position: float, max_gross: float) -> dict[str, float]:
    """Per-asset clip then a proportional gross cap (see module docstring). NaN weights become 0."""
    if max_position <= 0 or max_gross <= 0:
        raise ConfigError("max_position and max_gross must be positive")
    w = {k: float(np.clip(v, -max_position, max_position)) if np.isfinite(v) else 0.0 for k, v in weights.items()}
    gross = sum(abs(v) for v in w.values())
    if gross > max_gross:
        scale = max_gross / gross
        w = {k: v * scale for k, v in w.items()}
    return w


def turnover(target: Mapping[str, float], current: Mapping[str, float]) -> float:
    """Sum |target - current| over the union of assets (fraction of equity)."""
    keys = set(target) | set(current)
    return float(sum(abs(target.get(k, 0.0) - current.get(k, 0.0)) for k in keys))
