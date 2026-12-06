"""T-BT-1, T-BT-2 and FR-12's 5-day hand calculation; ReturnSeries contract."""

import numpy as np
import pandas as pd
import pytest

from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest, with_flat_cost
from atu2.core.errors import ContractError
from atu2.core.types import ReturnSeries

DATES = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=5), name="date")


def _frames(weights, returns, cols=("A",)):
    w = pd.DataFrame(weights, index=DATES, columns=list(cols), dtype=float)
    r = pd.DataFrame(returns, index=DATES, columns=list(cols), dtype=float)
    return w, r


def test_t_bt_1_constant_position_equity_equals_hand_calculation():
    w, r = _frames([0.5] * 5, [0.01, -0.02, 0.03, 0.0, 0.01])
    rs = run_backtest(w, r, CostModel.flat(0.0), "open_to_open")
    expected = 0.5 * np.array([0.01, -0.02, 0.03, 0.0, 0.01])
    np.testing.assert_allclose(rs.gross.to_numpy(), expected)
    equity = (1 + rs.net).cumprod().to_numpy()
    np.testing.assert_allclose(equity, np.cumprod(1 + expected))
    assert rs.turnover.iloc[0] == 0.5 and rs.turnover.iloc[1:].sum() == 0  # bought once from flat


def test_fr12_five_day_hand_calculation_with_costs():
    # two assets, 10 bps one-way; positions decided at t earn r_t
    w, r = _frames(
        [[1.0, 0.0], [1.0, -0.5], [0.0, -0.5], [-1.0, 0.5], [-1.0, 0.5]],
        [[0.01, 0.02], [0.02, -0.01], [0.03, 0.01], [-0.01, 0.02], [0.0, 0.0]],
        cols=("A", "B"),
    )
    rs = run_backtest(w, r, CostModel.flat(10.0), "open_to_open")
    gross = [0.01, 0.02 + 0.005, -0.005, 0.01 + 0.01, 0.0]
    turnover = [1.0, 0.5, 1.0, 2.0, 0.0]
    np.testing.assert_allclose(rs.gross.to_numpy(), gross)
    np.testing.assert_allclose(rs.turnover.to_numpy(), turnover)
    np.testing.assert_allclose(rs.cost.to_numpy(), np.array(turnover) * 0.001)
    np.testing.assert_allclose(rs.net.to_numpy(), np.array(gross) - np.array(turnover) * 0.001)
    assert (rs.gross - rs.cost).equals(rs.net)


def test_t_bt_2_zero_turnover_costs_nothing_and_doubling_bps_doubles_cost():
    w, r = _frames([0.0] * 5, [0.01] * 5)
    assert run_backtest(w, r, CostModel.flat(5.0), "open_to_open").cost.sum() == 0.0
    w, r = _frames([[0.3, -0.2], [0.1, 0.4], [0.5, 0.0], [-0.2, 0.2], [0.0, 0.0]], np.full((5, 2), 0.001), ("A", "B"))
    c2 = run_backtest(w, r, CostModel.flat(2.0), "open_to_open").trading_cost
    c4 = run_backtest(w, r, CostModel.flat(4.0), "open_to_open").trading_cost
    np.testing.assert_allclose(c4.to_numpy(), 2 * c2.to_numpy(), rtol=0, atol=1e-18)
    assert c2.sum() > 0


def test_per_asset_bps_and_borrow_cost():
    w, r = _frames([[1.0, -1.0]] * 5, np.zeros((5, 2)), ("A", "B"))
    costs = CostModel(default_bps=1.0, per_asset_bps={"B": 5.0}, borrow_bps_per_year=252.0)
    rs = run_backtest(w, r, costs, "open_to_open")
    assert rs.trading_cost.iloc[0] == pytest.approx(1.0 * 1e-4 + 1.0 * 5e-4)
    np.testing.assert_allclose(rs.borrow_cost.to_numpy(), 1e-4)  # 252 bps a year = 1 bp a day on 1.0 short
    assert costs.bps_for(["A", "B"]).tolist() == [1.0, 5.0]
    with pytest.raises(ValueError):
        CostModel.flat(-1.0)
    re = with_flat_cost(rs, 0.0)
    assert re.trading_cost.sum() == 0.0 and re.gross.equals(rs.gross)


def test_warm_up_rows_are_dropped_and_tail_without_returns_too():
    w, r = _frames([np.nan, np.nan, 0.5, 0.5, 0.5], [0.01, 0.01, 0.02, 0.03, np.nan])
    rs = run_backtest(w, r, CostModel.flat(0.0), "open_to_open")
    assert list(rs.gross.index) == list(DATES[2:4])
    with pytest.raises(ContractError):
        run_backtest(w.iloc[:3], r, CostModel.flat(0.0), "open_to_open")
    with pytest.raises(ContractError):
        run_backtest(w * np.nan, r, CostModel.flat(0.0), "open_to_open")


def test_return_series_contract_rejects_inconsistent_parts():
    w, r = _frames([0.5] * 5, [0.01] * 5)
    rs = run_backtest(w, r, CostModel.flat(2.0), "open_to_open")
    with pytest.raises(ContractError, match="net must equal"):
        ReturnSeries(
            rs.gross,
            rs.trading_cost,
            rs.borrow_cost,
            rs.cost,
            rs.net + 1e-9,
            rs.turnover,
            rs.weights,
            rs.asset_returns,
            "x",
        )
    with pytest.raises(ContractError, match="cost must equal"):
        ReturnSeries(
            rs.gross,
            rs.trading_cost,
            rs.borrow_cost,
            rs.cost * 2,
            rs.net,
            rs.turnover,
            rs.weights,
            rs.asset_returns,
            "x",
        )
    with pytest.raises(ContractError, match="index"):
        ReturnSeries(
            rs.gross,
            rs.trading_cost.iloc[1:],
            rs.borrow_cost,
            rs.cost,
            rs.net,
            rs.turnover,
            rs.weights,
            rs.asset_returns,
            "x",
        )
    with pytest.raises(ContractError, match="index"):
        ReturnSeries(
            rs.gross,
            rs.trading_cost,
            rs.borrow_cost,
            rs.cost,
            rs.net,
            rs.turnover,
            rs.weights.iloc[1:],
            rs.asset_returns,
            "x",
        )
