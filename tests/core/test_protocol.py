"""configs/protocol.yaml (ADRs 0010-0016) is valid and frozen: content must match the recorded hash."""

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from atu2.core.calendars import is_trading_day, previous_trading_day
from atu2.core.config import load_gate
from atu2.core.errors import HashMismatchError, UnknownConfigKeyError
from atu2.core.protocol import load_protocol, protocol_hash

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "configs" / "protocol.yaml"
RECORD = REPO / "configs" / "protocol.sha256"


def test_protocol_loads_with_the_owners_decisions():
    p = load_protocol(PROTOCOL, RECORD)
    assert p.holdout.start == "2023-12-05" and p.holdout.unlock_file == "holdout_unlock.txt"
    assert (p.direction.main, p.direction.variants) == ("long_short", ("long_flat",))
    assert p.costs.gate_flat_bps == 2.0 and p.costs.tiered_sensitivity.tier_bps == (1.0, 2.0, 5.0)
    assert p.costs.tiered_sensitivity.calibration_window_sessions == 60
    assert (p.execution.signal_at, p.execution.trade_at, p.execution.returns) == (
        "close_t",
        "open_t_plus_1",
        "open_to_open",
    )
    f = p.features
    assert f.vol_norm_return_horizons_days == (1, 21, 63, 126, 252)
    assert f.macd_pairs_days == ((8, 24), (16, 48), (32, 96))
    assert f.fibonacci_levels == (0.236, 0.382, 0.5, 0.618) and f.placebo_levels == (0.30, 0.45, 0.70)
    assert f.sets["F"].extends == f.sets["P"].extends == "best_of_ABC"
    assert (f.adoption.n_folds, f.adoption.min_fold_wins, f.adoption.f_must_beat_p) == (3, 2, True)
    assert {"rsi", "bollinger_bands", "ichimoku"} <= set(f.excluded_indicators)
    assert "kronos_small" in p.models.candidates and p.models.ensemble.top_k_max == 3
    assert p.kronos.result_label == "possible pretraining contamination"


def test_holdout_boundary_is_the_first_trading_day_on_or_after_2023_12_05():
    start = pd.Timestamp(load_protocol(PROTOCOL).holdout.start)
    assert is_trading_day(start)
    assert previous_trading_day(start) == pd.Timestamp("2023-12-04")  # last development session


def test_gate_cost_agrees_with_frozen_gate():
    assert load_protocol(PROTOCOL).costs.gate_flat_bps == load_gate(REPO / "configs" / "gate.yaml").central_cost_bps


def test_edited_protocol_is_refused(tmp_path):
    copy = tmp_path / "protocol.yaml"
    shutil.copy(PROTOCOL, copy)
    copy.write_text(
        copy.read_text(encoding="utf-8").replace('start: "2023-12-05"', 'start: "2024-12-05"'), encoding="utf-8"
    )
    with pytest.raises(HashMismatchError):
        load_protocol(copy, RECORD)
    assert protocol_hash(copy) != protocol_hash(PROTOCOL)


def test_unknown_key_is_an_error(tmp_path):
    bad = tmp_path / "protocol.yaml"
    bad.write_text(PROTOCOL.read_text(encoding="utf-8") + "\nextra: 1\n", encoding="utf-8")
    with pytest.raises(UnknownConfigKeyError):
        load_protocol(bad)


def test_hash_script_confirms_the_record():
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "protocol_hash.py")], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0 and out.stdout.count("matches the recorded hash") == 3  # protocol, universe, plan
