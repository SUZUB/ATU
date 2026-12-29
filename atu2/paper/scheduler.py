"""The paper bot's daily cycle (FR-19, FR-20; docs/BUILD_PLAN.md "Operations: paper-trading runbook").

One run after the close of session t (New York time), on validated bars up to t:
1. Start-of-day reconciliation: broker positions against the quantities the previous run intended,
   and the previous run's fills against the open they were meant to fill at (slippage).
2. Drawdown from the peak equity beyond the limit engages the kill switch.
3. Kill switch engaged: the only orders are the ones that flatten every position.
   Stale data (the last bar is not the expected session): no order, positions kept.
4. Positions z from the signal source; invalid output (NaN, out of range) becomes flat for the run.
   Weights exactly as the backtest (vol target, 1/N, 2x gross cap), then the paper caps.
5. More turnover than the daily cap: no order (alert). Otherwise whole-share market-on-open orders
   for session t+1 with idempotent client order ids; an order crossing zero is split into a
   closing and an opening leg.
6. Orders are sent only with `send` (and only inside Alpaca's OPG window); a rejected order is
   retried once. Shadow sources (Kronos) only log their positions.
7. State, a journal line and the daily report are written; every alert is listed. Consecutive runs
   with alerts beyond the halt limit engage the kill switch.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from atu2.backtest.baselines import BaselineSettings, positions_to_weights
from atu2.core.calendars import next_trading_day
from atu2.core.types import PriceFrame
from atu2.execution.caps import cap_weights, turnover
from atu2.execution.kill_switch import KillSwitch, drawdown
from atu2.paper.broker_adapter import Broker, BrokerError, Order, Side, client_order_id
from atu2.paper.reconcile import Gap, fills_report, reconcile
from atu2.paper.settings import OrderWindow, PaperConfig
from atu2.paper.signals import SignalSource, invalid_positions

NY_TZ = "America/New_York"


@dataclass(frozen=True)
class DayInputs:
    """Everything one run needs. `now` is timezone-aware; `expected_session` is the last complete session."""

    prices: PriceFrame
    expected_session: pd.Timestamp
    signal: SignalSource
    shadows: Sequence[SignalSource]
    broker: Broker
    cfg: PaperConfig
    weighting: BaselineSettings
    kill: KillSwitch
    state_dir: Path
    now: pd.Timestamp
    send: bool = False
    expected_turnover: float | None = None  # backtest mean daily turnover (fraction of equity), if known


def opg_window_open(now: pd.Timestamp, session: pd.Timestamp, window: OrderWindow) -> bool:
    """True from `opens` on the evening of `session` until `closes` before the next session opens."""
    ny = now.tz_convert(NY_TZ).tz_localize(None)
    opens = pd.Timestamp(f"{session.date()} {window.opens}")
    closes = pd.Timestamp(f"{next_trading_day(session).date()} {window.closes}")
    return opens <= ny < closes


def _state_path(d: DayInputs) -> Path:
    return d.state_dir / ("state-paper.json" if d.send else "state-dry-run.json")


def load_state(path: Path) -> dict[str, Any]:
    """The previous run's state ({} before the first run)."""
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _target_weights(d: DayInputs, z: pd.Series) -> dict[str, float]:
    p = d.prices
    frame = pd.DataFrame(np.nan, index=p.dates, columns=p.tickers)
    frame.iloc[-1] = z.reindex(p.tickers).to_numpy(dtype=float)
    w = positions_to_weights(frame, p, d.weighting, capped=True).iloc[-1].fillna(0.0)
    return cap_weights({str(k): float(v) for k, v in w.items()}, d.cfg.caps.max_position, d.cfg.caps.max_gross)


def _orders(
    session: str, current: dict[str, float], target: dict[str, int], *, close: pd.Series, min_usd: float, flatten: bool
) -> list[Order]:
    """Whole-share orders from current to target quantities (a zero crossing is split in two legs)."""
    out: list[Order] = []
    for sym in sorted(set(current) | set(target)):
        have, want = round(current.get(sym, 0.0)), target.get(sym, 0)
        delta = want - have
        if delta == 0 or (not flatten and abs(delta) * float(close.get(sym, np.nan)) < min_usd):
            continue
        side: Side = "buy" if delta > 0 else "sell"
        if have != 0 and want != 0 and (have > 0) != (want > 0):  # crosses zero: close, then open
            out.append(Order(sym, abs(have), side, client_order_id(session, sym, side) + "-1"))
            out.append(Order(sym, abs(want), side, client_order_id(session, sym, side) + "-2"))
        else:
            out.append(Order(sym, abs(delta), side, client_order_id(session, sym, side)))
    return out


def _start_of_day(
    d: DayInputs, state: dict[str, Any], held: dict[str, float], equity: float, alerts: list[str]
) -> tuple[list[Gap], list[dict[str, Any]], float, float]:
    """Reconciliation, fills of the previous orders, peak equity and drawdown (may engage the kill switch)."""
    p = d.prices
    gaps = reconcile(state.get("intended_qty", {}), held) if state else []
    if gaps:
        alerts.append(f"position drift: {len(gaps)} symbol(s) differ from the intended quantities")
    fills: list[dict[str, Any]] = []
    if state.get("sent") and state.get("orders"):
        statuses = {o["client_order_id"]: d.broker.order_status(o["client_order_id"]) for o in state["orders"]}
        fills = fills_report(state["orders"], statuses, {str(k): float(v) for k, v in p.open.iloc[-1].dropna().items()})
        rejected = [f["symbol"] for f in fills if f["status"] in ("rejected", "canceled", "expired")]
        if rejected:
            alerts.append(f"previous orders not filled: {', '.join(rejected)}")
    peak = max(float(state.get("peak_equity", equity)), equity)
    dd = drawdown(equity, peak)
    limit = d.cfg.kill_switch.max_drawdown
    if dd > limit:
        d.kill.engage(f"drawdown {dd:.1%} from the peak equity {peak:,.0f} (limit {limit:.0%})")
        alerts.append(f"KILL SWITCH: drawdown {dd:.1%}")
    return gaps, fills, peak, dd


def _decide(
    d: DayInputs, held: dict[str, float], equity: float, alerts: list[str]
) -> tuple[str, str, dict[str, float], dict[str, int]]:
    """(mode, invalid-output reason, target weights, target whole-share quantities)."""
    p, cfg = d.prices, d.cfg
    session = pd.Timestamp(p.dates[-1])
    close = p.close.iloc[-1]
    target: dict[str, int] = {k: round(v) for k, v in held.items()}
    if d.kill.engaged:
        alerts.append(f"kill switch engaged ({d.kill.reason()}): flatten only; manual restart needed")
        return "flatten", "", {}, {}
    if session != d.expected_session:
        alerts.append(
            f"stale data: last bar {session.date()}, expected {d.expected_session.date()}: no orders, positions kept"
        )
        return "skip", "", {}, target
    tradable = [t for t in p.tickers if bool(p.tradable[t].iloc[-1])]
    try:
        z = d.signal.positions(p)
        why = invalid_positions(z, tradable, cfg.max_abs_position)
    except Exception as e:  # invalid model output is a runbook incident, not a crash
        z, why = pd.Series(dtype=float), f"signal failed: {e!r}"
    if why:
        alerts.append(f"invalid model output ({why}): flat positions for this run")
        z = pd.Series(0.0, index=p.tickers)
    weights = _target_weights(d, z.reindex(p.tickers).where(p.tradable.iloc[-1], 0.0))
    current_w = {k: q * float(close.get(k, 0.0)) / equity for k, q in held.items()}
    to = turnover(weights, current_w)
    if d.expected_turnover and to > cfg.halt.max_turnover_vs_backtest * d.expected_turnover:
        alerts.append(f"turnover {to:.2f} is above {cfg.halt.max_turnover_vs_backtest:g}x the backtest's mean")
    if to > cfg.caps.max_daily_turnover:
        alerts.append(f"turnover {to:.2f} above the daily cap {cfg.caps.max_daily_turnover:g}: no orders")
        return "refused", why, weights, target
    target = {k: math.trunc(w * equity / float(close[k])) for k, w in weights.items() if w and close[k] > 0}
    return "trade", why, weights, target


def _shadow(d: DayInputs) -> list[dict[str, Any]]:
    """Positions of every shadow source, logged only (an error is logged and never stops the run)."""
    out: list[dict[str, Any]] = []
    for src in d.shadows:
        try:
            zs = src.positions(d.prices)
            out.append({"name": src.name, "label": f"SHADOW, never traded: {src.label}", "positions": zs.to_dict()})
        except Exception as e:
            out.append({"name": src.name, "label": f"SHADOW: {src.label}", "error": repr(e)})
    return out


def run_day(d: DayInputs) -> dict[str, Any]:
    """One daily cycle (see module docstring); returns the run's record (also written to the state dir)."""
    p, cfg = d.prices, d.cfg
    session = pd.Timestamp(p.dates[-1])
    s = str(session.date())
    alerts: list[str] = []
    state = load_state(_state_path(d))
    held = {k: float(v) for k, v in d.broker.positions().items()}
    equity = float(d.broker.equity())
    gaps, fills, peak, dd = _start_of_day(d, state, held, equity, alerts)
    mode, z_info, weights, target = _decide(d, held, equity, alerts)
    orders = (
        _orders(s, held, target, close=p.close.iloc[-1], min_usd=cfg.caps.min_order_usd, flatten=mode == "flatten")
        if mode in ("trade", "flatten")
        else []
    )
    results = _submit(d, session, orders, alerts)
    shadows = _shadow(d)
    streak = int(state.get("alert_streak", 0)) + 1 if alerts else 0
    if streak >= cfg.halt.max_alert_days and not d.kill.engaged:
        d.kill.engage(f"{streak} consecutive runs with alerts (halt rule)")
        alerts.append(f"HALT: {streak} consecutive runs with alerts; kill switch engaged")
    sent = any(r["result"] == "sent" or r["result"].startswith("already sent") for r in results)
    record = {
        "session": s,
        "next_session": str(next_trading_day(session).date()),
        "run_at": d.now.isoformat(),
        "mode": mode,
        "send": d.send,
        "broker": d.broker.name,
        "signal": {"name": d.signal.name, "label": d.signal.label, "invalid": z_info},
        "equity": equity,
        "peak_equity": peak,
        "drawdown": dd,
        "target_weights": weights,
        "target_qty": target,
        "held_qty": held,
        "orders": results,
        "reconciliation": [asdict(g) | {"difference": g.difference} for g in gaps],
        "fills": fills,
        "shadow": shadows,
        "alerts": alerts,
    }
    _write(d, record, sent, streak, orders)
    return record


def _submit(d: DayInputs, session: pd.Timestamp, orders: list[Order], alerts: list[str]) -> list[dict[str, Any]]:
    if not orders:
        return []
    if not d.send:
        return [asdict(o) | {"result": "dry run (not sent)"} for o in orders]
    if not opg_window_open(d.now, session, d.cfg.order_window):
        alerts.append("outside the market-on-open order window: nothing sent")
        return [asdict(o) | {"result": "not sent (outside the OPG window)"} for o in orders]
    out = []
    for o in orders:
        if d.broker.order_status(o.client_order_id) is not None:
            out.append(asdict(o) | {"result": "already sent (same client order id)"})
            continue
        result = "sent"
        for attempt in (1, 2):
            try:
                d.broker.submit(o)
                break
            except BrokerError as e:
                result = f"rejected: {e}"
                if attempt == 2:
                    alerts.append(f"order rejected twice: {o.client_order_id}")
        out.append(asdict(o) | {"result": result})
    return out


def _write(d: DayInputs, record: dict[str, Any], sent: bool, streak: int, orders: list[Order]) -> None:
    d.state_dir.mkdir(parents=True, exist_ok=True)
    day = d.state_dir / record["session"]
    day.mkdir(exist_ok=True)
    (day / ("run-paper.json" if d.send else "run-dry-run.json")).write_text(
        json.dumps(record, indent=1, default=str), encoding="utf-8"
    )
    (day / ("report-paper.md" if d.send else "report-dry-run.md")).write_text(render_day(record), encoding="utf-8")
    with (d.state_dir / "journal.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps({k: record[k] for k in ("session", "run_at", "mode", "send", "equity", "drawdown", "alerts")})
            + "\n"
        )
    if record["mode"] in ("trade", "flatten") and (sent or not d.send):
        intended = {k: float(v) for k, v in record["target_qty"].items()}  # dry run: as if filled
    else:
        intended = record["held_qty"]
    new_state = {
        "session": record["session"],
        "peak_equity": record["peak_equity"],
        "intended_qty": intended,
        "orders": [asdict(o) for o in orders] if sent else [],
        "sent": sent,
        "alert_streak": streak,
    }
    _state_path(d).write_text(json.dumps(new_state, indent=1), encoding="utf-8")


def render_day(r: dict[str, Any]) -> str:
    """The daily report (Markdown)."""
    md = [
        f"# Paper bot, session {r['session']} (orders for {r['next_session']} open)",
        "",
        f"- {'PAPER orders' if r['send'] else 'DRY RUN: nothing was sent'}; broker {r['broker']}; mode {r['mode']}",
        f"- signal: {r['signal']['label']}",
        f"- equity {r['equity']:,.2f}; peak {r['peak_equity']:,.2f}; drawdown {r['drawdown']:.2%}",
        "",
        "## Alerts",
        *([f"- {a}" for a in r["alerts"]] or ["- none"]),
        "",
        "## Orders",
        "| client order id | side | qty | result |",
        "|---|---|---|---|",
        *[f"| {o['client_order_id']} | {o['side']} | {o['qty']} | {o['result']} |" for o in r["orders"]],
        "",
        "## Target weights (fraction of equity)",
        *[f"- {k}: {v:+.3f}" for k, v in sorted(r["target_weights"].items()) if v],
        "",
        "## Start-of-day reconciliation",
        *(
            [f"- {g['symbol']}: intended {g['intended']:g}, broker {g['broker']:g}" for g in r["reconciliation"]]
            or ["- no gaps"]
        ),
        *[
            f"- fill {f['client_order_id']}: {f['status']}, slippage {f['slippage_bps']:.1f} bps"
            for f in r["fills"]
            if "slippage_bps" in f
        ],
        "",
        "## Shadow signals (never traded)",
        *(
            [f"- {sh['label']}: {'error ' + sh['error'] if 'error' in sh else 'logged'}" for sh in r["shadow"]]
            or ["- none"]
        ),
        "",
    ]
    return "\n".join(md) + "\n"
