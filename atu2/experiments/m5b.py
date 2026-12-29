"""M5b: the single holdout evaluation (FR-18, ADR 0022; docs/experiment_plan.md, configs/gate.yaml).

Runs only with a guard opened by the owner's unlock file (`atu2 evaluate --final`). Nothing is trained.

- Members: the frozen phase-3 ensemble (runs/m5a/phase3.json, chosen by the plan's rule).
- Holdout positions (ADR 0022 proposal): each member's fold-V3 checkpoints (the last fold, fitted on
  the latest development dates) predict the holdout sessions; seeds are averaged (the phase-3 seeds),
  then members get equal weight. Before that, every job predicts its own V3 validation dates on the
  full data and must reproduce the saved validation positions: the extra holdout rows change nothing
  before them (a failure raises LeakageError).
- Gate B exactly as configs/gate.yaml on the main direction: net Sharpe at the central cost, deflated
  Sharpe with the registry's trial count, break-even cost multiple, placebo p-value ABOVE the
  threshold (the gate's wording: the random-direction placebo must show no skill), neighbour
  retention. The long/flat variant is reported with its own checks.
- Neighbours (ADR 0022 proposal): each member in turn replaced by an adjacent fixed setting of its
  model in the plan's order (s <-> m <-> l), averaged over the seeds whose V3 checkpoints exist.
- An ensemble with a Kronos member is also reported on the slice from the first session on or after
  plan.m5b.kronos_post_cutoff_slice_start to the holdout end.

It runs once: an existing result is never overwritten. The run is logged in the registry under the
ensemble's existing trial identity, so the trial count does not change.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from atu2.backtest.baselines import positions_to_weights
from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest, with_flat_cost
from atu2.core.config import GateConfig
from atu2.core.errors import ATUError, ConfigError, HoldoutAccessError
from atu2.core.metrics import annualised_return, annualised_volatility, sharpe_ratio
from atu2.core.types import ReturnSeries
from atu2.data.returns import forward_returns
from atu2.evaluation.cost_sweep import cost_sweep
from atu2.evaluation.gate import evaluate_gate
from atu2.evaluation.placebo import placebo_pvalue, random_direction_pvalue
from atu2.evaluation.report import markdown_page
from atu2.experiments import m5a
from atu2.experiments.m5a import Candidate, Context
from atu2.experiments.runner import EvaluationSettings

PLACEBO_NOTE = (
    "Placebo as configs/gate.yaml words it: the median p-value of random-direction placebo signals must be "
    "ABOVE the threshold (the placebo shows no skill). This checks the harness, not the strategy; the "
    "strategy-against-random-directions p-value is shown as a diagnostic and is not gated."
)


class AlreadyEvaluatedError(ATUError):
    """The holdout was already evaluated; the result is never overwritten."""


def _out_dir(ctx: Context) -> Path:
    return ctx.out.parent / "m5b"


def holdout_dates(ctx: Context) -> pd.DatetimeIndex:
    """Holdout sessions with a known open-to-open forward return (the last session has none)."""
    if not ctx.guard.final:
        raise HoldoutAccessError("the holdout is read only by `atu2 evaluate --final` with the unlock file")
    dates = ctx.prices.dates[ctx.prices.dates >= ctx.guard.start]
    fwd = forward_returns(ctx.prices, "open_to_open").loc[dates]
    out = dates[fwd.notna().any(axis=1).to_numpy()]
    if len(out) == 0:
        raise ConfigError("no holdout sessions in the loaded data")
    return out


def frozen_members(ctx: Context) -> list[Candidate]:
    """The phase-3 members (runs/m5a/phase3.json), as candidates."""
    p3 = ctx.out / "phase3.json"
    p2 = ctx.out / "phase2.json"
    if not p3.exists() or not p2.exists():
        raise ConfigError("M5b needs the finished phase 3 (runs/m5a/phase3.json)")
    keys = json.loads(p3.read_text(encoding="utf-8"))["members"]
    res = json.loads(p2.read_text(encoding="utf-8"))["results"]
    return [Candidate(**{k: res[key]["candidate"][k] for k in ("model", "setting", "feature_set")}) for key in keys]


def neighbour_settings(ctx: Context, cand: Candidate) -> list[str]:
    """Adjacent fixed settings of the candidate's model in the plan's order."""
    names = list(ctx.plan.models[cand.model])
    i = names.index(cand.setting)
    return [names[j] for j in (i - 1, i + 1) if 0 <= j < len(names)]


def neighbour_sets(ctx: Context, members: Sequence[Candidate]) -> list[tuple[str, list[Candidate]]]:
    """(label, members) with one member replaced by an adjacent setting, for every member and neighbour."""
    out = []
    for i, m in enumerate(members):
        for st in neighbour_settings(ctx, m):
            alt = replace(m, setting=st)
            out.append((f"{m.key} -> {alt.key}", [*members[:i], alt, *members[i + 1 :]]))
    return out


def _checkpoint(ctx: Context, cand: Candidate, seed: int, fold: str) -> Path:
    return ctx.out / "candidates" / cand.key / f"seed_{seed}" / f"{fold}.pt"


def _all_seeds(ctx: Context) -> list[int]:
    ph = ctx.plan.phases
    return sorted(set(ph.phase1.seeds) | set(ph.phase2.seeds) | set(ph.phase3.seeds))


class _Positions:
    """Holdout positions per (candidate, seed) from V3 checkpoints, computed once each."""

    def __init__(self, ctx: Context, dates: pd.DatetimeIndex) -> None:
        self.ctx, self.dates = ctx, dates
        self.fold = m5a.folds_for(ctx)[-1]
        self.lev, self.ret, self.bench = m5a.market_arrays(ctx)
        self.raw: dict[str, Any] = {}
        self.cache: dict[tuple[str, int], pd.DataFrame] = {}
        self.reproduced: list[str] = []

    def seed(self, cand: Candidate, seed: int) -> pd.DataFrame:
        key = (cand.key, seed)
        if key in self.cache:
            return self.cache[key]
        ctx = self.ctx
        if cand.key not in self.raw:
            self.raw[cand.key] = m5a.raw_inputs(ctx, cand)

        def job(fold: Any) -> m5a.Job:
            return m5a.Job(
                cand,
                seed,
                fold,
                self.raw[cand.key],
                self.lev,
                self.ret,
                self.bench,
                ctx.prices.tradable.to_numpy(),
                ctx.plan,
                ctx.prices.dates,
                _checkpoint(ctx, cand, seed, self.fold.name),
                False,
            )

        saved = m5a.positions_path(ctx, cand, seed)
        if saved.exists():
            again = m5a.run_job(job(self.fold))["positions"]
            before = pd.read_parquet(saved).loc[self.fold.validation].to_numpy()
            if not np.allclose(again, before, atol=1e-6, equal_nan=True):
                raise m5a.LeakageError(
                    f"{cand.key} seed {seed}: the full data does not reproduce the saved {self.fold.name} "
                    "validation positions"
                )
            self.reproduced.append(f"{cand.key}/seed_{seed}")
        z = m5a.run_job(job(replace(self.fold, validation=self.dates)))["positions"]
        self.cache[key] = pd.DataFrame(z, index=self.dates, columns=ctx.prices.tickers)
        return self.cache[key]

    def member(self, cand: Candidate, seeds: Sequence[int]) -> pd.DataFrame:
        return m5a.mean_frames([self.seed(cand, s) for s in seeds])


def holdout_backtest(ctx: Context, z: pd.DataFrame, direction: str) -> ReturnSeries:
    """Backtest of holdout positions z at the central cost, exactly as the validation backtest."""
    full = pd.DataFrame(np.nan, index=ctx.prices.dates, columns=ctx.prices.tickers)
    full.loc[z.index] = z.to_numpy()
    if direction == "long_flat":
        full = full.clip(lower=0.0)
    w = positions_to_weights(full, ctx.prices, ctx.baselines, capped=True)
    a, b = z.index[0], z.index[-1]
    fwd = forward_returns(ctx.prices, "open_to_open")
    costs = CostModel.flat(ctx.central_bps, ctx.plan.loss.borrow_bps_per_year)
    return run_backtest(w.loc[a:b], fwd.loc[a:b], costs, "open_to_open")


def holdout_metrics(ctx: Context, rs: ReturnSeries) -> dict[str, Any]:
    """Sharpe at every reported cost level; return, volatility, gross, drawdown, turnover, break-even."""
    sweep = cost_sweep(rs, ctx.cost_levels, ctx.plan.loss.borrow_bps_per_year)
    cols = [str(c) for c in sweep.columns]
    table = {
        float(b): dict(zip(cols, map(float, sweep.to_numpy(dtype=float)[i]), strict=True))
        for i, b in enumerate(sweep.index)
    }
    central = table[float(ctx.central_bps)]
    net = with_flat_cost(rs, ctx.central_bps, ctx.plan.loss.borrow_bps_per_year).net.to_numpy(dtype=float)
    return {
        "sharpe": {f"{b:g}": table[float(b)]["sharpe"] for b in ctx.cost_levels},
        "ann_return": annualised_return(net),
        "ann_vol": annualised_volatility(net),
        "gross": float(rs.weights.abs().sum(axis=1).mean()),
        "max_drawdown": float(central["max_drawdown"]),
        "turnover": float(central["turnover"]),
        "breakeven_bps": float(central["breakeven_bps"]),
        "sessions": len(net),
        "first": str(rs.net.index[0].date()),
        "last": str(rs.net.index[-1].date()),
    }


def gate_block(
    ctx: Context,
    rs: ReturnSeries,
    *,
    neighbours: Sequence[ReturnSeries],
    gate: GateConfig,
    gate_hash: str,
    n_trials: int,
    ev: EvaluationSettings,
    seed: int,
) -> dict[str, Any]:
    """Gate B for one series (configs/gate.yaml), with the diagnostic direction-skill p-value."""
    borrow = ctx.plan.loss.borrow_bps_per_year
    placebo = placebo_pvalue(
        rs.weights,
        rs.asset_returns,
        n_placebo=ev.placebo_runs,
        block_days=ev.sign_block_days,
        n_boot=ev.placebo_bootstrap_samples,
        seed=seed,
    )
    skill = random_direction_pvalue(
        (rs.weights * rs.asset_returns.fillna(0.0)).to_numpy(),
        n_random=ev.skill_random_draws,
        block_days=ev.sign_block_days,
        seed=seed,
    )
    nb = [sharpe_ratio(with_flat_cost(n, gate.central_cost_bps, borrow).net.to_numpy(dtype=float)) for n in neighbours]
    result = evaluate_gate(
        rs, gate, gate_hash, n_trials=n_trials, placebo_p=placebo, neighbour_net_sharpes=nb, borrow_bps_per_year=borrow
    )
    return {
        "verdict": result.verdict,
        "checks": [asdict(c) for c in result.checks],
        "direction_skill_pvalue_diagnostic": skill,
        "neighbour_net_sharpes": nb,
    }


def _slice_start(ctx: Context, dates: pd.DatetimeIndex) -> pd.Timestamp | None:
    start = pd.Timestamp(ctx.plan.m5b.kronos_post_cutoff_slice_start)
    after = dates[dates >= start]
    return pd.Timestamp(after[0]) if len(after) else None


def evaluate_holdout(
    ctx: Context, gate: GateConfig, gate_hash: str, ev: EvaluationSettings, seed: int
) -> dict[str, Any]:
    """The M5b result (see module docstring); writes runs/m5b/holdout.json, report.md and report.html."""
    if not ctx.guard.final:
        raise HoldoutAccessError("the holdout is read only by `atu2 evaluate --final` with the unlock file")
    out = _out_dir(ctx)
    if (out / "holdout.json").exists():
        raise AlreadyEvaluatedError(f"the holdout was already evaluated: {out / 'holdout.json'} (never overwritten)")
    members = frozen_members(ctx)
    p3_seeds = list(ctx.plan.phases.phase3.seeds)
    fold = m5a.folds_for(ctx)[-1].name
    missing = [
        f"{c.key}/seed_{s}/{fold}" for c in members for s in p3_seeds if not _checkpoint(ctx, c, s, fold).exists()
    ]
    if missing:
        raise m5a.MissingJobsError(f"{len(missing)} fold-{fold} checkpoints are missing: {', '.join(missing[:9])}")
    name = "ensemble:" + "+".join(c.key for c in members)
    n_trials = max(1, ctx.registry.trial_count())
    try:
        result = _evaluate(
            ctx,
            members=members,
            p3_seeds=p3_seeds,
            fold=fold,
            name=name,
            gate=gate,
            gate_hash=gate_hash,
            n_trials=n_trials,
            ev=ev,
            seed=seed,
        )
    except Exception as e:
        for d in m5a.DIRECTIONS:
            _log(ctx, name, d, status="failed", metrics_={}, details={"error": repr(e)})
        raise
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    md = render_holdout(result)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.html").write_text(markdown_page(md, "ATU 2 M5b holdout report"), encoding="utf-8")
    for d in m5a.DIRECTIONS:
        _log(
            ctx,
            name,
            d,
            status="holdout",
            metrics_={"holdout_net_sharpe_central": result[d]["metrics"]["sharpe"][f"{ctx.central_bps:g}"]},
            details={"verdict": result[d]["gate"]["verdict"]},
        )
    return result


def _evaluate(
    ctx: Context,
    *,
    members: list[Candidate],
    p3_seeds: list[int],
    fold: str,
    name: str,
    gate: GateConfig,
    gate_hash: str,
    n_trials: int,
    ev: EvaluationSettings,
    seed: int,
) -> dict[str, Any]:
    dates = holdout_dates(ctx)
    pos = _Positions(ctx, dates)
    ens = m5a.mean_frames([pos.member(c, p3_seeds) for c in members])
    neighbours: list[tuple[str, pd.DataFrame]] = []
    skipped: list[str] = []
    for label, cands in neighbour_sets(ctx, members):
        frames = []
        for c in cands:
            seeds = p3_seeds if c in members else [s for s in _all_seeds(ctx) if _checkpoint(ctx, c, s, fold).exists()]
            if not seeds:
                break
            frames.append(pos.member(c, seeds))
        if len(frames) == len(cands):
            neighbours.append((label, m5a.mean_frames(frames)))
        else:
            skipped.append(f"{label} (no fold-{fold} checkpoint)")
    kronos = any(c.model == "kronos_small" for c in members)
    start = _slice_start(ctx, dates) if kronos else None
    result: dict[str, Any] = {
        "members": [c.key for c in members],
        "name": name,
        "main_direction": ctx.protocol.direction.main,
        "holdout_start": str(ctx.guard.start.date()),
        "sessions": len(dates),
        "first": str(dates[0].date()),
        "last": str(dates[-1].date()),
        "positions_from": f"fold {fold} checkpoints, seeds {p3_seeds} averaged (ADR 0022)",
        "reproduced_validation_positions": pos.reproduced,
        "trial_count": n_trials,
        "gate_hash": gate_hash,
        "central_cost_bps": ctx.central_bps,
        "neighbours": [label for label, _ in neighbours],
        "neighbours_missing": skipped,
        "placebo_note": PLACEBO_NOTE,
        "data_hash": ctx.prices.data_hash,
    }
    for d in m5a.DIRECTIONS:
        rs = holdout_backtest(ctx, ens, d)
        nbs = [holdout_backtest(ctx, z, d) for _, z in neighbours]
        result[d] = {
            "metrics": holdout_metrics(ctx, rs),
            "gate": gate_block(
                ctx, rs, neighbours=nbs, gate=gate, gate_hash=gate_hash, n_trials=n_trials, ev=ev, seed=seed
            ),
        }
        if start is not None:
            sl = ens.loc[start:]
            rs_s = holdout_backtest(ctx, sl, d)
            nbs_s = [holdout_backtest(ctx, z.loc[start:], d) for _, z in neighbours]
            result[d]["kronos_post_cutoff"] = {
                "start": str(start.date()),
                "metrics": holdout_metrics(ctx, rs_s),
                "gate": gate_block(
                    ctx, rs_s, neighbours=nbs_s, gate=gate, gate_hash=gate_hash, n_trials=n_trials, ev=ev, seed=seed
                ),
            }
    result["verdict"] = result[ctx.protocol.direction.main]["gate"]["verdict"]
    return result


def _log(
    ctx: Context, name: str, direction: str, *, status: str, metrics_: dict[str, Any], details: dict[str, Any]
) -> None:
    ctx.registry.record(
        run_id=f"m5b-{name}-{direction}",
        config_hash=m5a._config_hash(ctx, name, direction),
        data_hash=ctx.prices.data_hash,
        seed=0,
        status=status,
        metrics=metrics_,
        details={"experiment": "m5b", "key": name, "direction": direction, "plan": ctx.plan_hash, **details},
    )


def render_holdout(r: dict[str, Any]) -> str:
    """Plain-language Markdown of the M5b result."""
    c = f"{r['central_cost_bps']:g}"
    md = [
        "# M5b holdout evaluation (run once)",
        "",
        f"Verdict on the main direction ({r['main_direction']}): **{r['verdict']}**.",
        "",
        f"Ensemble: {', '.join(r['members'])}. Positions from {r['positions_from']}.",
        f"Holdout {r['first']} to {r['last']} ({r['sessions']} sessions); gate hash `{r['gate_hash'][:16]}`; "
        f"deflated Sharpe with {r['trial_count']} trials.",
        "",
        PLACEBO_NOTE,
        "",
    ]
    for d in m5a.DIRECTIONS:
        blocks = [("full holdout", r[d])]
        if "kronos_post_cutoff" in r[d]:
            blocks.append(
                (f"Kronos post-cutoff slice from {r[d]['kronos_post_cutoff']['start']}", r[d]["kronos_post_cutoff"])
            )
        for label, b in blocks:
            m, g = b["metrics"], b["gate"]
            md += [
                f"## {d}, {label}: {g['verdict']}",
                "",
                "| cost (bps) | " + " | ".join(m["sharpe"]) + " |",
                "|---|" + "---|" * len(m["sharpe"]),
                "| net Sharpe | " + " | ".join(f"{v:.2f}" for v in m["sharpe"].values()) + " |",
                "",
                f"- at {c} bps: return {m['ann_return']:.2%} a year, volatility {m['ann_vol']:.2%}, "
                f"mean gross {m['gross']:.2f}, max drawdown {m['max_drawdown']:.2%}, "
                f"break-even {m['breakeven_bps']:.2f} bps",
                *[f"- {'ok' if ch['passed'] else 'FAIL'}: {ch['reason']}" for ch in g["checks"]],
                f"- diagnostic (not gated): direction-skill p-value {g['direction_skill_pvalue_diagnostic']:.3f}",
                "",
            ]
    md += [
        "## Neighbours",
        "",
        *[f"- {n}" for n in r["neighbours"]],
        *[f"- missing: {n}" for n in r["neighbours_missing"]],
        *([] if r["neighbours"] or r["neighbours_missing"] else ["- none: every member's model has a single setting"]),
        "",
    ]
    return "\n".join(md) + "\n"
