"""T-LEAK-3: holdout dates are refused before the final flag; development loads stop before the holdout."""

from pathlib import Path

import pandas as pd
import pytest

from atu2.core.errors import DataError, HoldoutAccessError
from atu2.core.protocol import HoldoutProtocol, load_protocol
from atu2.data.cache import BarCache
from atu2.data.settings import ApprovedMove, ValidationSettings
from atu2.datasets.holdout_guard import HoldoutGuard
from atu2.datasets.loader import load_development
from tests.data.fakes import make_bars

REPO = Path(__file__).resolve().parents[2]
HOLDOUT = load_protocol(REPO / "configs" / "protocol.yaml").holdout
VALID = ValidationSettings(max_abs_daily_return=0.25, max_zero_volume_run=2, max_consecutive_missing_days=1)


def test_t_leak_3_holdout_dates_raise_before_the_final_flag():
    guard = HoldoutGuard.from_protocol(HOLDOUT)
    assert guard.development_end == pd.Timestamp("2023-12-05") and not guard.final
    guard.check_dates(pd.DatetimeIndex(["2023-12-01", "2023-12-04"]))  # development: fine
    with pytest.raises(HoldoutAccessError, match="evaluate --final"):
        guard.check_dates(pd.DatetimeIndex(["2023-12-04", "2023-12-05"]))
    with pytest.raises(HoldoutAccessError):
        guard.check_range("2020-01-01", "2026-01-01")
    with pytest.raises(ValueError):
        guard.check_range("2021-01-01", "2020-01-01")
    guard.check_dates([])


def test_final_flag_needs_the_owners_unlock_file(tmp_path):
    with pytest.raises(HoldoutAccessError, match="locked"):
        HoldoutGuard.open_for_final(HOLDOUT, tmp_path)
    (tmp_path / HOLDOUT.unlock_file).write_text("owner", encoding="utf-8")  # a temp folder, never the repo
    opened = HoldoutGuard.open_for_final(HOLDOUT, tmp_path)
    opened.check_dates(pd.DatetimeIndex(["2026-01-02"]))
    assert opened.final


def test_the_repository_holdout_is_locked():
    assert not (REPO / HOLDOUT.unlock_file).exists()
    with pytest.raises(HoldoutAccessError):
        HoldoutGuard.open_for_final(HOLDOUT, REPO)


def _cache(tmp_path: Path, bars: dict[str, pd.DataFrame]) -> BarCache:
    cache = BarCache(tmp_path / "raw" / "sip", "sip")
    for t, df in bars.items():
        cache.write(t, df, "sip")
    return cache


def test_development_load_never_reads_holdout_rows(tmp_path):
    cache = _cache(tmp_path, {"AAA": make_bars("2022-06-01", 500, seed=1), "BBB": make_bars("2022-06-01", 500, seed=2)})
    assert cache.read("AAA").index[-1] > pd.Timestamp("2024-01-01")  # the file does reach into the holdout
    dev = load_development(cache, ["AAA", "BBB"], HoldoutGuard.from_protocol(HOLDOUT), VALID, warm_up_days=20)
    assert dev.prices.dates[-1] == pd.Timestamp("2023-12-04")
    assert dev.prices.tickers == ["AAA", "BBB"]


def test_development_load_stops_on_validation_errors_unless_approved(tmp_path):
    bars = make_bars("2022-06-01", 300, seed=3)
    bars.iloc[100:, bars.columns.get_loc("adj_close")] *= 0.6  # a -40% day
    day = bars.index[100]
    cache = _cache(tmp_path, {"AAA": bars})
    guard = HoldoutGuard.from_protocol(HOLDOUT)
    with pytest.raises(DataError, match="failed validation"):
        load_development(cache, ["AAA"], guard, VALID, warm_up_days=20)
    approved = ValidationSettings(0.25, 2, 1, (ApprovedMove("AAA", str(day.date()), "test crash"),))
    assert load_development(cache, ["AAA"], guard, approved, warm_up_days=20).prices.tickers == ["AAA"]
    with pytest.raises(DataError, match="no cached development data"):
        load_development(cache, ["ZZZ"], guard, VALID, warm_up_days=20)


def test_holdout_protocol_start_date():
    assert HoldoutProtocol("x", "2023-12-05", "u.txt").start_date == pd.Timestamp("2023-12-05")
