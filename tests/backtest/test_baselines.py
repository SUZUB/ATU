"""FR-08 golden tests: baselines against independent hand calculations, plus causality (T-LEAK-1 style)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from atu2.backtest.baselines import (
    BaselineSettings,
    baseline_weights,
    cap_gross_exposure,
    ewm_volatility,
    gross_exposure,
    macd_signal,
    signal,
)
from atu2.core.types import PriceFrame
from atu2.data.universe import build_price_frame
from tests.synthetic.frames import market_frame
from tests.synthetic.generators import planted_trend

S = BaselineSettings(
    vol_target_annual=0.15,
    vol_ewm_span_days=20,
    max_vol_scale=10.0,
    max_gross_exposure=100.0,  # not binding here: the hand calculations check the uncapped formula
    tsmom_lookback_days=10,
    macd_pairs_days=((2, 6), (4, 12)),
    macd_price_std_days=10,
    macd_signal_std_days=20,
)


def _frame(n_assets=3, n_days=120, seed=0) -> PriceFrame:
    return market_frame(planted_trend(n_assets=n_assets, n_days=n_days, seed=seed), warm_up_days=30)


def test_tsmom_is_the_sign_of_the_lookback_return():
    pf = _frame()
    z = signal("tsmom", pf, S)
    p = pf.adj_close["A00"].to_numpy()
    t = 50
    assert z["A00"].iloc[t] == np.sign(p[t] / p[t - 10] - 1)
    assert z["A00"].iloc[:10].isna().all()


def test_vol_scaled_weights_match_hand_calculation():
    pf = _frame()
    w = baseline_weights("tsmom", pf, S, "long_short")
    t = 80
    r = pf.adj_close.pct_change()
    lam = 2 / (S.vol_ewm_span_days + 1)
    x = r["A01"].iloc[1 : t + 1].to_numpy()
    # pandas' adjusted EWM variance (bias-corrected), computed independently
    wts = (1 - lam) ** np.arange(len(x))[::-1]
    mean = np.sum(wts * x) / wts.sum()
    var = np.sum(wts * (x - mean) ** 2) / wts.sum() * (wts.sum() ** 2 / (wts.sum() ** 2 - np.sum(wts**2)))
    sigma = np.sqrt(var) * np.sqrt(252)
    z = np.sign(pf.adj_close["A01"].iloc[t] / pf.adj_close["A01"].iloc[t - 10] - 1)
    assert w["A01"].iloc[t] == pytest.approx(z * min(0.15 / sigma, 10.0) / 3)
    assert ewm_volatility(pf, 20)["A01"].iloc[t] == pytest.approx(sigma)


def test_long_only_is_equal_weight_and_long_flat_clips_shorts():
    pf = _frame()
    lo = baseline_weights("long_only", pf, S, "long_short")
    tradable_rows = pf.tradable.all(axis=1)
    np.testing.assert_allclose(lo[tradable_rows].to_numpy(), 1 / 3)
    assert lo[~pf.tradable].isna().all().all()  # nothing before the warm-up ends
    ls = baseline_weights("tsmom", pf, S, "long_short")
    lf = baseline_weights("tsmom", pf, S, "long_flat")
    np.testing.assert_allclose(lf.fillna(0).to_numpy(), ls.clip(lower=0).fillna(0).to_numpy())
    ev = baseline_weights("equal_vol", pf, S, "long_short")
    assert (ev.dropna() > 0).all().all()


def test_macd_matches_an_independent_implementation():
    pf = _frame(n_days=150)
    p = pf.adj_close["A02"]
    got = macd_signal(pf.adj_close, S.macd_pairs_days, S.macd_price_std_days, S.macd_signal_std_days)["A02"]
    total = 0
    for fast, slow in S.macd_pairs_days:
        hl = lambda n: np.log(0.5) / np.log(1 - 1 / n)  # noqa: E731
        m = p.ewm(halflife=hl(fast), min_periods=slow).mean() - p.ewm(halflife=hl(slow), min_periods=slow).mean()
        q = m / p.rolling(10).std()
        y = q / q.rolling(20).std()
        total = total + y * np.exp(-(y**2) / 4) / 0.89
    pd.testing.assert_series_equal(got, total / 2, check_names=False)
    assert got.dropna().abs().max() <= 1.0 / 0.89 * np.sqrt(2) * np.exp(-0.5) + 1e-12  # response is bounded


def test_unknown_baseline_raises_and_settings_are_checked():
    with pytest.raises(ValueError):
        signal("rsi", _frame(), S)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BaselineSettings(0.15, 20, 10.0, 2.0, 10, ((12, 6),), 10, 20).validate()
    with pytest.raises(ValueError):
        BaselineSettings(0.0, 20, 10.0, 2.0, 10, ((2, 6),), 10, 20).validate()
    with pytest.raises(ValueError):
        BaselineSettings(0.15, 20, 10.0, 0.0, 10, ((2, 6),), 10, 20).validate()


@pytest.mark.parametrize("name", ["tsmom", "macd", "long_only", "equal_vol"])
def test_weights_up_to_t_ignore_data_after_t(name):
    m = planted_trend(n_assets=3, n_days=200, seed=5)
    full = market_frame(m, warm_up_days=30)
    cut = 150
    bars = {
        t: pd.DataFrame({f: getattr(full, f)[t] for f in ("open", "high", "low", "close", "volume", "adj_close")})
        for t in full.tickers
    }
    short = build_price_frame({t: b.iloc[:cut] for t, b in bars.items()}, warm_up_days=30)
    w_full = baseline_weights(name, full, S, "long_short").iloc[:cut]
    w_short = baseline_weights(name, short, S, "long_short")
    pd.testing.assert_frame_equal(w_full, w_short)


@settings(max_examples=60, deadline=None)
@given(
    w=arrays(np.float64, (30, 5), elements=st.floats(-5, 5, allow_nan=False, allow_subnormal=False)),
    cap=st.floats(0.1, 10.0),
)
def test_gross_cap_is_never_exceeded_and_keeps_proportions(w, cap):
    frame = pd.DataFrame(w)
    capped = cap_gross_exposure(frame, cap)
    assert (gross_exposure(capped) <= cap * (1 + 1e-12)).all()
    under = gross_exposure(frame) <= cap
    pd.testing.assert_frame_equal(capped[under], frame[under])  # untouched when under the cap
    over = ~under & (gross_exposure(frame) > 0)
    ratio = capped[over] / frame[over].replace(0.0, np.nan)
    assert np.allclose(ratio.std(axis=1).fillna(0.0), 0.0)  # one factor per day


def test_capped_baseline_respects_the_main_run_cap():
    pf = _frame(n_assets=4, n_days=200)
    tight = replace(S, max_gross_exposure=0.5)
    capped = baseline_weights("equal_vol", pf, tight, "long_short")
    uncapped = baseline_weights("equal_vol", pf, tight, "long_short", capped=False)
    assert gross_exposure(capped).max() <= 0.5 + 1e-12
    assert gross_exposure(uncapped).max() > 0.5
    assert capped.isna().equals(uncapped.isna())
