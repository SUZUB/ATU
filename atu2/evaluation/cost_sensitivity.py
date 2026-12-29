"""Tiered cost sensitivity report (ADR 0012): flat costs (the gate's 2 bps and the reported levels) next to
the approved per-asset tiers, turnover per tier, and short exposure on hard-to-borrow funds.

A sensitivity only: Gate B stays at the flat 2 bps. Turnover share is the fraction of sum |dw| traded in
each tier; flagged short exposure is the mean over days of sum_i max(-w_i, 0) over flagged assets.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from atu2.backtest.cost_tiers import CostTiers
from atu2.core.types import ReturnSeries
from atu2.evaluation.cost_sweep import cost_sweep, tiered_summary


def sensitivity(
    series: Mapping[str, ReturnSeries], tiers: CostTiers, levels_bps: Sequence[float], central_bps: float
) -> dict[str, Any]:
    """Per series: Sharpe at every flat level, Sharpe with tiers, turnover by tier, flagged short exposure."""
    out: dict[str, Any] = {"source": tiers.source, "hard_to_borrow": tiers.hard_to_borrow, "series": {}}
    for key, rs in series.items():
        tickers = [str(c) for c in rs.weights.columns]
        model = tiers.cost_model(tickers)
        flat = cost_sweep(rs, levels_bps, tiers.borrow_bps_per_year)
        sharpe = {float(str(k)): float(v) for k, v in flat["sharpe"].items()}
        tiered = tiered_summary(rs, model.per_asset_bps, tiers.borrow_bps_per_year)
        dw = rs.weights.diff().fillna(rs.weights).abs().sum()
        total = float(dw.sum()) or 1.0
        by_tier = {
            f"tier_{n}": float(sum(dw[t] for t in tickers if tiers.assets[t].tier == n)) / total for n in (1, 2, 3)
        }
        flagged = [t for t in tickers if tiers.assets[t].hard_to_borrow]
        short = float(rs.weights[flagged].clip(upper=0.0).abs().sum(axis=1).mean()) if flagged else 0.0
        out["series"][key] = {
            "flat_sharpe": {f"{b:g}": sharpe[float(b)] for b in levels_bps},
            "tiered_sharpe": float(tiered["sharpe"]),
            "tiered_minus_central": float(tiered["sharpe"]) - sharpe[float(central_bps)],
            "turnover_share": by_tier,
            "flagged_short_exposure": short,
        }
    return out


def render_sensitivity(r: dict[str, Any], central_bps: float) -> str:
    """Markdown of `sensitivity`."""
    c = f"{central_bps:g}"
    levels = next(iter(r["series"].values()))["flat_sharpe"] if r["series"] else {}
    md = [
        "# Tiered cost sensitivity (not the gate: Gate B stays at a flat 2 bps)",
        "",
        f"Tier table: {r['source']}. Hard-to-borrow flags: {', '.join(r['hard_to_borrow']) or 'none'}.",
        "",
        "| series | " + " | ".join(f"flat {b}" for b in levels) + f" | tiered | tiered - flat {c} | turnover t1/t2/t3 "
        "| flagged short |",
        "|---|" + "---|" * (len(levels) + 4),
    ]
    for k, s in r["series"].items():
        ts = s["turnover_share"]
        md.append(
            f"| {k} | "
            + " | ".join(f"{v:.2f}" for v in s["flat_sharpe"].values())
            + f" | {s['tiered_sharpe']:.2f} | {s['tiered_minus_central']:+.2f} | "
            f"{ts['tier_1']:.0%}/{ts['tier_2']:.0%}/{ts['tier_3']:.0%} | {s['flagged_short_exposure']:.3f} |"
        )
    return "\n".join(md) + "\n"
