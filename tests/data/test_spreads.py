"""Cost-tier calibration (ADR 0012): tiers by rule, half-spreads, sampling windows, recorded responses."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2.core.errors import DataSourceError, RateLimitError
from atu2.data.settings import load_data_config
from atu2.data.spreads import (
    AlpacaQuoteClient,
    assign_tiers,
    calibration_table,
    half_spread_bps,
    sample_windows,
    tier_summary,
)
from tests.data.fakes import CREDS, FakeResponse

REPO = Path(__file__).resolve().parents[2]
SETTINGS = load_data_config(REPO / "configs" / "data.yaml").spreads


def test_half_spread_in_bps_ignores_bad_quotes():
    hs = half_spread_bps(np.array([99.99, 100.0, 0.0, 101.0]), np.array([100.01, 100.0, 1.0, 100.0]))
    assert hs.tolist() == pytest.approx([1.0])  # 0.02 / 200 * 1e4; locked, zero-bid and crossed quotes dropped


def test_tiers_are_thirds_by_dollar_volume():
    dv = pd.Series({f"T{i:02d}": float(100 - i) for i in range(37)})
    tiers = assign_tiers(dv)
    assert tiers.value_counts().sort_index().tolist() == [13, 12, 12]
    assert tiers["T00"] == 1 and tiers["T36"] == 3
    assert assign_tiers(pd.Series({"A": 1.0, "B": 3.0, "C": 2.0})).to_dict() == {"A": 3, "B": 1, "C": 2}


def test_sample_windows_cover_every_nth_session_at_each_time():
    w = sample_windows(pd.Timestamp("2026-12-04"), 60, SETTINGS)
    assert len(w) == 20 * 3
    start, end = w[-1]
    assert end - start == pd.Timedelta(seconds=60)
    assert start == pd.Timestamp("2026-12-04 15:30").tz_localize("America/New_York").tz_convert("UTC")


class _Http:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, *, headers, params, timeout):
        self.calls.append((url, dict(params)))
        return self.responses.pop(0)


def test_client_reads_quotes_and_borrow_flags_and_retries_429():
    quotes = {"quotes": [{"bp": 99.99, "ap": 100.01}, {"bp": 99.98, "ap": 100.02}]}
    http = _Http(
        [
            FakeResponse(429, {}),
            FakeResponse(200, quotes),
            FakeResponse(200, {"quotes": []}),
            FakeResponse(200, {"shortable": True, "easy_to_borrow": False}),
        ]
    )
    sleeps = []
    c = AlpacaQuoteClient(credentials=CREDS, settings=SETTINGS, http=http, sleep=sleeps.append, pause_seconds=0.0)
    windows = sample_windows(pd.Timestamp("2026-12-04"), 6, SETTINGS)[:2]
    hs = c.half_spreads("SPY", windows)
    assert hs.tolist() == pytest.approx([1.0, 2.0]) and sleeps == [2.0]
    assert http.calls[1][0].endswith("/v2/stocks/SPY/quotes") and http.calls[1][1]["feed"] == "sip"
    assert c.borrow_flags("SPY") == {"shortable": True, "easy_to_borrow": False}
    assert c.requests_made == 4


def test_client_errors():
    c = AlpacaQuoteClient(credentials=CREDS, settings=SETTINGS, http=_Http([FakeResponse(403, {})]), pause_seconds=0.0)
    with pytest.raises(DataSourceError, match="HTTP 403"):
        c.borrow_flags("SPY")
    c = AlpacaQuoteClient(
        credentials=CREDS,
        settings=SETTINGS,
        http=_Http([FakeResponse(429, {})] * 3),
        sleep=lambda s: None,
        max_retries=2,
    )
    with pytest.raises(RateLimitError):
        c.borrow_flags("SPY")


def test_calibration_table_and_tier_summary():
    dv = pd.Series({"SPY": 3e10, "TLT": 2e9, "FXB": 1e6})
    spreads = {"SPY": np.array([0.1, 0.2, 0.3]), "TLT": np.array([0.5, 0.7]), "FXB": np.array([])}
    borrow = {"SPY": {"shortable": True, "easy_to_borrow": True}, "TLT": {"shortable": True, "easy_to_borrow": False}}
    table = calibration_table(dv, spreads, borrow, (1.0, 2.0, 5.0))
    assert table.loc["SPY", "tier"] == 1 and table.loc["FXB", "tier_bps"] == 5.0
    assert table.loc["SPY", "median_half_spread_bps"] == pytest.approx(0.2)
    assert bool(table.loc["TLT", "hard_to_borrow_flag"]) and not bool(table.loc["SPY", "hard_to_borrow_flag"])
    assert np.isnan(table.loc["FXB", "median_half_spread_bps"]) and table.loc["FXB", "quotes"] == 0
    summary = tier_summary(table)
    assert summary.loc[1, "tier_bps_covers_median"] and list(summary.index) == [1, 2, 3]
