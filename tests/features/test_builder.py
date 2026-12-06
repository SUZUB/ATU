"""FR-04, FR-06, ADR 0014: feature sets, causality (T-LEAK-1), ranks, the swing rule."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2.core.errors import ConfigError
from atu2.core.protocol import load_protocol
from atu2.data.universe import build_price_frame
from atu2.features.builder import build_features, set_groups
from atu2.features.levels import donchian_position, level_distances, swing
from atu2.features.ranks import cross_sectional_rank
from tests.synthetic.frames import market_bars
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
FP = replace(load_protocol(REPO / "configs" / "protocol.yaml").features, market_ticker="A00")


def _bars(n_days=700, n_assets=4, seed=0):
    return market_bars(planted_trend(n_assets=n_assets, n_days=n_days, seed=seed), seed=seed)


def _frame(bars, warm_up=30):
    return build_price_frame(bars, warm_up)


def test_sets_are_nested_and_levels_need_the_adopted_base():
    a, b, c = (set_groups(FP, s) for s in "ABC")
    assert a < b < c
    assert set_groups(FP, "F", "B")[: len(set_groups(FP, "B"))] == set_groups(FP, "B")
    assert "retracement_levels" in set_groups(FP, "F", "A") and "placebo_levels" in set_groups(FP, "P", "A")
    assert "retracement_levels" not in set_groups(FP, "P", "A")
    with pytest.raises(ConfigError):
        set_groups(FP, "F")
    with pytest.raises(ConfigError):
        set_groups(FP, "Z")


@pytest.mark.parametrize(("name", "base"), [("A", None), ("B", None), ("C", None), ("F", "C"), ("P", "C")])
def test_t_leak_1_truncating_the_future_leaves_features_unchanged(name, base):
    bars = _bars()
    full = build_features(_frame(bars), FP, name, base)
    cut = 500
    short = build_features(_frame({t: b.iloc[:cut] for t, b in bars.items()}), FP, name, base)
    np.testing.assert_array_equal(full.values[:cut], short.values)
    assert np.isfinite(full.values[-1]).all()  # every feature is defined once the lookbacks are covered
    assert full.max_lookback >= 252 and all(s.lookback_days > 0 for s in full.specs)


def test_feature_counts_and_names():
    f = build_features(_frame(_bars(400)), FP, "F", "A")
    p = build_features(_frame(_bars(400)), FP, "P", "A")
    assert f.names[:11] == p.names[:11]  # same base and swing features
    assert sum(n.startswith("fib_") for n in f.names) == len(FP.fibonacci_levels) + 1
    assert sum(n.startswith("placebo_") for n in p.names) == len(FP.placebo_levels) + 1
    assert len(build_features(_frame(_bars(400)), FP, "A").names) == 5 + 3 + 2


def test_ranks_span_minus_one_to_one_and_ignore_untradable_assets():
    idx = pd.date_range("2020-01-01", periods=3)
    score = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [5.0, 4.0, 1.0]], index=idx, columns=list("xyz"))
    tradable = pd.DataFrame(True, index=idx, columns=list("xyz"))
    tradable.iloc[2, 0] = False
    r = cross_sectional_rank(score, tradable)
    assert r.iloc[0].tolist() == [-1.0, 0.0, 1.0]
    assert r.iloc[1].sum() == 0.0
    assert np.isnan(r.iloc[2, 0]) and r.iloc[2].tolist()[1:] == [1.0, -1.0]  # x not tradable: ranks among y, z
    one = cross_sectional_rank(score.iloc[:1], tradable.iloc[:1].assign(y=False, z=False))
    assert one.iloc[0, 0] == 0.0


def test_swing_rule_by_hand():
    idx = pd.date_range("2020-01-01", periods=5)
    up_close = pd.DataFrame({"u": [10.0, 9.0, 12.0, 15.0, 14.0]}, index=idx)
    sw = swing(up_close + 0.5, up_close - 0.5, up_close, 5)
    h, low = 15.5, 8.5  # high came after the low: an up swing
    assert sw["direction"].iloc[-1, 0] == 1.0
    assert sw["position"].iloc[-1, 0] == pytest.approx((14.0 - low) / (h - low))
    lv = level_distances(sw, up_close, (0.5,))
    level_price = h - 0.5 * (h - low)
    assert lv["level_0.5"].iloc[-1, 0] == pytest.approx((14.0 - level_price) / (h - low))
    down = swing(
        up_close[::-1].set_axis(idx) + 0.5, up_close[::-1].set_axis(idx) - 0.5, up_close[::-1].set_axis(idx), 5
    )
    assert down["direction"].iloc[-1, 0] == -1.0
    d = donchian_position(up_close, 5)
    assert d.iloc[-1, 0] == pytest.approx(2 * (14 - 9) / (15 - 9) - 1)
