"""T-EXE-1: caps are never violated for random targets; kill switch file semantics (FR-20)."""

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from atu2.execution.caps import cap_weights, turnover
from atu2.execution.kill_switch import KillSwitch, drawdown

weights = st.dictionaries(
    st.sampled_from([f"A{i:02d}" for i in range(12)]),
    st.one_of(st.floats(-50, 50, allow_nan=False), st.just(math.nan), st.just(math.inf)),
    max_size=12,
)


@settings(max_examples=200, deadline=None)
@given(weights, st.floats(0.01, 1.0), st.floats(0.01, 2.0))
def test_t_exe_1_caps_hold_for_random_targets(w, max_position, max_gross):
    max_position = min(max_position, max_gross)
    out = cap_weights(w, max_position, max_gross)
    assert set(out) == set(w)
    assert all(abs(v) <= max_position + 1e-12 for v in out.values())
    assert sum(abs(v) for v in out.values()) <= max_gross + 1e-9
    for k, v in w.items():  # directions kept; undefined weights are flat
        if not math.isfinite(v):
            assert out[k] == 0.0
        elif v != 0:
            assert out[k] == 0 or math.copysign(1, out[k]) == math.copysign(1, v)


def test_turnover_counts_every_asset_once():
    assert turnover({"A": 0.5, "B": -0.25}, {"A": 0.25, "C": 0.1}) == 0.25 + 0.25 + 0.1


def test_kill_switch_keeps_its_first_reason_and_is_never_removed(tmp_path):
    k = KillSwitch(tmp_path / "paper" / "KILL")
    assert not k.engaged and k.reason() == ""
    k.engage("drawdown 25%")
    k.engage("second reason")
    assert k.engaged and k.reason().endswith("drawdown 25%")


def test_drawdown_from_peak():
    assert drawdown(80.0, 100.0) == pytest.approx(0.2) and drawdown(110.0, 100.0) == 0.0 and drawdown(1.0, 0.0) == 0.0
