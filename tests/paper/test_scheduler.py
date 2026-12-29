"""Paper bot daily cycle against a fake broker (FR-19, FR-20, T-E2E): dry run by default, OPG orders with
idempotent ids, caps, turnover guard, kill switch, stale data, invalid output, shadow mode, fallback."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from atu2.core.calendars import next_trading_day
from atu2.execution.kill_switch import KillSwitch
from atu2.experiments.m5a import _truncated
from atu2.experiments.runner import load_experiment
from atu2.paper.broker_adapter import OfflineBroker
from atu2.paper.scheduler import DayInputs, opg_window_open, run_day
from atu2.paper.settings import load_paper_config
from atu2.paper.signals import FALLBACK_LABEL, TrendFallback, invalid_positions
from tests.paper.fakes import FakeBroker
from tests.synthetic.frames import market_frame
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
CFG = load_paper_config(REPO / "configs" / "paper.yaml")
WEIGHTING = load_experiment(REPO / "configs" / "backtest.yaml").baselines
PRICES = market_frame(planted_trend(n_assets=4, n_days=400, seed=3, start="2026-01-02"), warm_up_days=60, seed=3)


class Const:
    """A signal source with fixed positions."""

    def __init__(self, z: float | dict, name: str = "const", fail: bool = False) -> None:
        self.z, self._name, self.fail = z, name, fail

    @property
    def name(self) -> str:
        return self._name

    @property
    def label(self) -> str:
        return f"test signal {self._name}"

    def positions(self, prices):
        if self.fail:
            raise RuntimeError("model exploded")
        if isinstance(self.z, dict):
            return pd.Series(self.z)
        return pd.Series(self.z, index=prices.tickers, dtype=float)


def _evening(session: pd.Timestamp, hhmm: str = "21:00") -> pd.Timestamp:
    return pd.Timestamp(f"{session.date()} {hhmm}", tz="America/New_York").tz_convert("UTC")


def _day(tmp_path: Path, broker, *, prices=PRICES, signal=None, send=False, cfg=CFG, **kw) -> DayInputs:
    session = prices.dates[-1]
    return DayInputs(
        prices=prices,
        expected_session=kw.pop("expected", session),
        signal=signal or Const(1.0),
        shadows=kw.pop("shadows", ()),
        broker=broker,
        cfg=cfg,
        weighting=WEIGHTING,
        kill=KillSwitch(tmp_path / "KILL"),
        state_dir=tmp_path / "paper",
        now=kw.pop("now", _evening(session)),
        send=send,
        **kw,
    )


def test_dry_run_is_the_default_and_sends_nothing(tmp_path):
    rec = run_day(_day(tmp_path, OfflineBroker(100_000.0)))
    assert rec["mode"] == "trade" and rec["orders"] and not rec["send"]
    assert all(o["result"] == "dry run (not sent)" and o["time_in_force"] == "opg" for o in rec["orders"])
    s = rec["session"].replace("-", "")
    assert {o["client_order_id"] for o in rec["orders"]} == {f"atu2-{s}-{t}-buy" for t in PRICES.tickers}
    state = json.loads((tmp_path / "paper" / "state-dry-run.json").read_text(encoding="utf-8"))
    assert state["intended_qty"] == {k: float(v) for k, v in rec["target_qty"].items()}  # as if filled
    report = (tmp_path / "paper" / rec["session"] / "report-dry-run.md").read_text(encoding="utf-8")
    assert "DRY RUN: nothing was sent" in report


def test_paper_orders_are_idempotent_per_day_and_reconciled_with_slippage_next_day(tmp_path):
    fake = FakeBroker()
    day1 = _truncated(PRICES, PRICES.dates[-2])
    first = run_day(_day(tmp_path, fake, prices=day1, send=True))
    assert first["orders"] and all(o["result"] == "sent" for o in first["orders"])
    n = len(fake.submitted)
    again = run_day(_day(tmp_path, fake, prices=day1, send=True))  # same day, nothing filled yet
    assert len(fake.submitted) == n and all(o["result"].startswith("already sent") for o in again["orders"])
    fake.fill(PRICES.open.iloc[-1].to_dict(), slip_bps=5.0)
    second = run_day(_day(tmp_path, fake, send=True))
    assert second["reconciliation"] == []
    slips = [f["slippage_bps"] for f in second["fills"]]
    assert slips and all(s == pytest.approx(5.0) for s in slips)


def test_position_caps_and_the_whole_share_targets(tmp_path):
    cfg = replace(CFG, caps=replace(CFG.caps, max_position=0.05, max_gross=0.15))
    rec = run_day(_day(tmp_path, OfflineBroker(100_000.0), cfg=cfg))
    w = rec["target_weights"]
    assert max(abs(v) for v in w.values()) <= 0.05 + 1e-12 and sum(abs(v) for v in w.values()) <= 0.15 + 1e-9
    close = PRICES.close.iloc[-1]
    for k, q in rec["target_qty"].items():
        assert isinstance(q, int) and abs(q) * close[k] <= abs(w[k]) * 100_000.0 + 1e-6


def test_turnover_guard_refuses_every_order(tmp_path):
    cfg = replace(CFG, caps=replace(CFG.caps, max_daily_turnover=0.01))
    rec = run_day(_day(tmp_path, FakeBroker(), cfg=cfg, send=True))
    assert rec["mode"] == "refused" and rec["orders"] == [] and any("daily cap" in a for a in rec["alerts"])


def test_kill_file_flattens_only_and_drawdown_engages_it(tmp_path):
    fake = FakeBroker(cash_equity=70_000.0, holdings={"A00": 10.0, "A01": -5.0})
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "state-paper.json").write_text(
        json.dumps({"peak_equity": 100_000.0, "intended_qty": {"A00": 10.0, "A01": -5.0}}), encoding="utf-8"
    )
    rec = run_day(_day(tmp_path, fake, send=True))
    assert (tmp_path / "KILL").exists() and rec["mode"] == "flatten"
    assert {(o.symbol, o.side, o.qty) for o in fake.submitted} == {("A00", "sell", 10), ("A01", "buy", 5)}
    assert any("manual restart" in a for a in rec["alerts"])
    fake.fill(PRICES.open.iloc[-1].to_dict())
    later = run_day(_day(tmp_path, fake, send=True))  # still killed: nothing to flatten, nothing traded
    assert later["mode"] == "flatten" and later["orders"] == [] and (tmp_path / "KILL").exists()


def test_stale_data_keeps_positions_and_three_alert_runs_halt(tmp_path):
    expected = next_trading_day(PRICES.dates[-1])
    for _ in range(3):
        rec = run_day(_day(tmp_path, OfflineBroker(100_000.0), expected=expected))
        assert rec["mode"] == "skip" and rec["orders"] == []
    assert any("stale data" in a for a in rec["alerts"]) and any("HALT" in a for a in rec["alerts"])
    assert (tmp_path / "KILL").exists()


@pytest.mark.parametrize("signal", [Const(float("nan")), Const(3.0), Const(1.0, fail=True), Const({"A00": 1.0})])
def test_invalid_model_output_goes_flat_for_the_run(tmp_path, signal):
    fake = FakeBroker(holdings={"A00": 10.0})
    rec = run_day(_day(tmp_path, fake, signal=signal, send=True))
    assert any("invalid model output" in a for a in rec["alerts"])
    assert rec["target_qty"] == {} and [(o.symbol, o.side) for o in fake.submitted] == [("A00", "sell")]


def test_shadow_sources_are_logged_and_never_traded(tmp_path):
    fake = FakeBroker()
    rec = run_day(
        _day(
            tmp_path,
            fake,
            signal=Const(0.0),
            shadows=[Const(-1.0, "kronos"), Const(1.0, "broken", fail=True)],
            send=True,
        )
    )
    assert fake.submitted == [] and rec["orders"] == []
    assert rec["shadow"][0]["label"].startswith("SHADOW, never traded") and set(
        rec["shadow"][0]["positions"].values()
    ) == {-1.0}
    assert "error" in rec["shadow"][1]


def test_outside_the_opg_window_nothing_is_sent(tmp_path):
    fake = FakeBroker()
    rec = run_day(_day(tmp_path, fake, send=True, now=_evening(PRICES.dates[-1], "18:30")))
    assert fake.submitted == [] and any("order window" in a for a in rec["alerts"])


def test_a_rejected_order_is_retried_once(tmp_path):
    fake = FakeBroker(reject={"A00"})
    rec = run_day(_day(tmp_path, fake, send=True))
    assert [o.symbol for o in fake.submitted].count("A00") == 2
    assert any("rejected twice" in a for a in rec["alerts"])


def test_fallback_signal_is_long_flat_and_labelled(tmp_path):
    rec = run_day(_day(tmp_path, OfflineBroker(100_000.0), signal=TrendFallback(CFG.fallback.lookback_days)))
    assert rec["signal"]["label"] == FALLBACK_LABEL and "FALLBACK" in FALLBACK_LABEL
    assert all(v >= 0 for v in rec["target_weights"].values())
    report = (tmp_path / "paper" / rec["session"] / "report-dry-run.md").read_text(encoding="utf-8")
    assert "FALLBACK" in report


def test_opg_window():
    friday = pd.Timestamp("2027-01-08")
    ny = "America/New_York"
    assert opg_window_open(pd.Timestamp("2027-01-08 19:00", tz=ny), friday, CFG.order_window)
    assert not opg_window_open(pd.Timestamp("2027-01-08 18:59", tz=ny), friday, CFG.order_window)
    assert opg_window_open(pd.Timestamp("2027-01-11 09:27", tz=ny), friday, CFG.order_window)  # Monday morning
    assert not opg_window_open(pd.Timestamp("2027-01-11 09:28", tz=ny), friday, CFG.order_window)


def test_invalid_positions():
    t = ["A", "B"]
    assert invalid_positions(pd.Series({"A": 1.0, "B": -0.5}), t, 1.0) == ""
    assert "no position" in invalid_positions(pd.Series({"A": 1.0}), t, 1.0)
    assert "NaN" in invalid_positions(pd.Series({"A": 1.0, "B": float("nan")}), t, 1.0)
    assert "outside" in invalid_positions(pd.Series({"A": 1.5, "B": 0.0}), t, 1.0)
