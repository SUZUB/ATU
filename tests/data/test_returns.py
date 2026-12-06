"""Open-to-open forward returns on adjusted opens (ADR 0013), checked by hand and across a split."""

import numpy as np
import pandas as pd
import pytest

from atu2.data.returns import adjusted_open, daily_returns, forward_returns
from atu2.data.universe import build_price_frame
from tests.data.fakes import make_bars


def _frame(bars):
    return build_price_frame({"AAA": bars}, warm_up_days=0)


def test_hand_calculation_open_to_open_and_close_to_close():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"], name="date")
    bars = pd.DataFrame(
        {
            "open": [10.0, 11.0, 12.1, 12.0],
            "high": [11.0, 12.0, 13.0, 13.0],
            "low": [9.0, 10.0, 11.0, 11.0],
            "close": [10.5, 11.5, 12.5, 12.5],
            "volume": [1e6] * 4,
            "adj_close": [10.5, 11.5, 12.5, 12.5],
        },
        index=dates,
    )
    pf = _frame(bars)
    oo = forward_returns(pf, "open_to_open")["AAA"]
    # decided at close of day 0, bought at open of day 1 (11.0), sold at open of day 2 (12.1)
    assert oo.iloc[0] == pytest.approx(12.1 / 11.0 - 1)
    assert oo.iloc[1] == pytest.approx(12.0 / 12.1 - 1)
    assert oo.iloc[2:].isna().all()
    cc = forward_returns(pf, "close_to_close")["AAA"]
    assert cc.iloc[0] == pytest.approx(11.5 / 10.5 - 1) and np.isnan(cc.iloc[3])
    assert daily_returns(pf)["AAA"].iloc[1] == pytest.approx(11.5 / 10.5 - 1)
    with pytest.raises(ValueError):
        forward_returns(pf, "close_to_open")  # type: ignore[arg-type]


def test_adjusted_opens_show_no_jump_across_a_split():
    bars = make_bars("2023-01-03", 120, seed=4, split=("2023-03-01", 4.0))
    pf = _frame(bars)
    raw_oo = bars["open"].shift(-2) / bars["open"].shift(-1) - 1
    assert raw_oo.min() < -0.7  # the raw opens fall by 75% on the split
    oo = forward_returns(pf, "open_to_open")["AAA"]
    assert oo.abs().max() < 0.1
    factor = pf.adj_close / pf.close
    np.testing.assert_allclose(adjusted_open(pf), pf.open * factor)
