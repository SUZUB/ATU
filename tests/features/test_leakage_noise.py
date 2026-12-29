"""Leakage re-check by noise (adopted from the reference kit; complements T-LEAK-1's truncation):
every bar after a cut is replaced with random noise, and every feature at or before the cut must be
bitwise identical. A deliberately leaky feature must FAIL the same check. Plus: the retracement
distance is exactly zero at a level, and the scaler's clip cannot see the future (our pipeline has
no rolling MAD clip; the train-fitted standardise-and-clip plays that role, ADR 0014)."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2.core.protocol import load_protocol
from atu2.core.types import PriceFrame
from atu2.data.universe import build_price_frame
from atu2.datasets.scalers import Standardiser
from atu2.features.builder import build_features
from atu2.features.levels import level_distances, swing
from tests.synthetic.frames import market_bars
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
FP = replace(load_protocol(REPO / "configs" / "protocol.yaml").features, market_ticker="A00")
CUT = 520
Build = Callable[[PriceFrame], np.ndarray]


def _noisy_after(bars: dict[str, pd.DataFrame], cut: int, seed: int) -> dict[str, pd.DataFrame]:
    """Same bars up to row `cut` (inclusive); every later price and volume replaced by noise."""
    rng = np.random.default_rng(seed)
    out = {}
    for t, df in bars.items():
        d = df.copy()
        n = len(d) - cut - 1
        level = rng.lognormal(0.0, 0.5, n) * 50.0
        spread = rng.uniform(0.0, 0.05, n) * level
        d.iloc[cut + 1 :, d.columns.get_loc("open")] = level + rng.normal(0, 1, n) * spread
        d.iloc[cut + 1 :, d.columns.get_loc("close")] = level
        d.iloc[cut + 1 :, d.columns.get_loc("adj_close")] = level
        d.iloc[cut + 1 :, d.columns.get_loc("high")] = level + spread + 5.0
        d.iloc[cut + 1 :, d.columns.get_loc("low")] = np.maximum(level - spread - 5.0, 0.01)
        d.iloc[cut + 1 :, d.columns.get_loc("volume")] = rng.integers(1, 10**7, n).astype(float)
        out[t] = d
    return out


def passes_noise_recheck(build: Build, bars: dict[str, pd.DataFrame], cut: int = CUT, seeds=(1, 2)) -> bool:
    """True when features at or before `cut` are identical under any noise after it."""
    clean = build(build_price_frame(bars, 30))[: cut + 1]
    for s in seeds:
        noisy = build(build_price_frame(_noisy_after(bars, cut, s), 30))[: cut + 1]
        if not np.array_equal(clean, noisy, equal_nan=True):
            return False
    return True


@pytest.fixture(scope="module")
def bars() -> dict[str, pd.DataFrame]:
    return market_bars(planted_trend(n_assets=4, n_days=700, seed=11), seed=11)


@pytest.mark.parametrize(("name", "base"), [("A", None), ("B", None), ("C", None), ("F", "C"), ("P", "C")])
def test_features_at_or_before_the_cut_ignore_noise_after_it(bars, name, base):
    assert passes_noise_recheck(lambda p: build_features(p, FP, name, base).values, bars)


@pytest.mark.parametrize(
    "leak",
    [
        lambda p: p.adj_close.shift(-1) / p.adj_close - 1.0,  # tomorrow's return
        lambda p: p.adj_close.rolling(5, center=True, min_periods=1).mean(),  # centred window
        lambda p: p.adj_close.bfill().iloc[::-1].cummax().iloc[::-1],  # max of all future closes
    ],
)
def test_a_deliberately_leaky_feature_fails_the_recheck(bars, leak):
    def leaky(p: PriceFrame) -> np.ndarray:
        x = build_features(p, FP, "A").values
        extra = leak(p).to_numpy(dtype=float)[:, :, None]
        return np.concatenate([x, extra], axis=2)

    assert not passes_noise_recheck(leaky, bars)


def test_retracement_distance_is_zero_at_an_exact_level():
    idx = pd.date_range("2021-01-04", periods=6, freq="B")
    level = 0.382
    close = pd.DataFrame({"X": [150.0, 100.0, 150.0, 200.0, 180.0, 200.0 - level * 100.0]}, index=idx)
    sw = swing(close, close, close, 6)  # high 200 after low 100: an up swing
    assert sw["direction"].iloc[-1, 0] == 1.0
    lv = level_distances(sw, close, (0.236, 0.382, 0.5, 0.618))
    assert lv[f"level_{level:g}"].iloc[-1, 0] == pytest.approx(0.0, abs=1e-12)
    assert lv["level_nearest"].iloc[-1, 0] == pytest.approx(0.0, abs=1e-12)
    assert sw["position"].iloc[-1, 0] == pytest.approx(1 - level)


def test_scaler_clip_bounds_outliers_without_look_ahead():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, (400, 3, 2))
    fit = slice(0, 300)
    s = Standardiser.fit(x[fit], clip=5.0)
    spiked = x.copy()
    spiked[350, 0, 0] = 1e6  # after the fitting rows
    a, b = s.transform(x), Standardiser.fit(spiked[fit], clip=5.0).transform(spiked)
    np.testing.assert_array_equal(a[:350], b[:350])  # a later spike changes nothing earlier
    assert b[350, 0, 0] == 5.0  # and is clipped
    assert np.abs(a).max() <= 5.0
