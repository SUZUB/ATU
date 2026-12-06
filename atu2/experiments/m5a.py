"""M5a experiments on the validation folds only (docs/experiment_plan.md, ADRs 0014-0019).

Phase 1  feature sets A, B, C, then F and P on the adopted base (LSTM, setting m, 3 seeds)
Phase 2  every model and fixed setting on the adopted set (3 seeds); Kronos uses its own inputs
Phase 3  equal-weight ensemble of the top candidates, each averaged over seeds 1 to 5

Every (configuration, seed, fold) trains on the fold's fitting dates, stops early on the
fold's early-stopping dates and predicts the fold's validation dates. Validation positions are
stitched (the folds are contiguous) and evaluated with the backtest engine exactly as the
baselines are: w = z min(15 % / vol, 10) / N_t, 2x gross cap, open-to-open, flat costs 0-5 bps
plus 50 bps a year short borrow. Long/flat clips the same positions at 0.

Trials: one per (model, setting, feature set, direction), seeds excluded. A configuration is not
started if its new trials would take the registry above the plan's cap. Stop rules: any
validation net Sharpe at 2 bps above the plan's limit (per seed and fold, stitched, or the
ensemble) raises ImplausibleResultError; holdout dates are refused by the guard.
"""

import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from atu2.backtest.baselines import BASELINES, BaselineSettings, baseline_weights, ewm_volatility, positions_to_weights
from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest, with_flat_cost
from atu2.core.errors import ATUError, ConfigError
from atu2.core.hashing import hash_config
from atu2.core.metrics import TRADING_DAYS_PER_YEAR, sharpe_ratio
from atu2.core.plan import ExperimentPlan, ModelName
from atu2.core.protocol import Protocol
from atu2.core.types import PriceFrame, ReturnSeries
from atu2.data.returns import forward_returns
from atu2.datasets.holdout_guard import HoldoutGuard
from atu2.datasets.scalers import Standardiser
from atu2.datasets.splits import Fold, make_folds
from atu2.evaluation.cost_sweep import cost_sweep
from atu2.experiments.registry import Registry
from atu2.features.builder import build_features
from atu2.models.kronos import CONTAMINATION_LABEL, KronosOutputs
from atu2.models.losses import LossWeights
from atu2.models.registry import build_model
from atu2.training.checkpoints import save_checkpoint
from atu2.training.trainer import TrainData, predict, train

DIRECTIONS = ("long_short", "long_flat")
F32 = npt.NDArray[np.float32]


class ImplausibleResultError(ATUError):
    """A validation net Sharpe at the central cost above the plan's limit (treated as a bug)."""


class TrialCapError(ATUError):
    """Starting a configuration would take the registry above the plan's trial cap."""


@dataclass(frozen=True)
class Candidate:
    """One configuration: model, fixed setting and input set ("kronos" for Kronos' own inputs)."""

    model: ModelName
    setting: str
    feature_set: str

    @property
    def key(self) -> str:
        """Folder and table key, e.g. lstm-m-B."""
        return f"{self.model}-{self.setting}-{self.feature_set}"


@dataclass(frozen=True)
class Context:
    """Everything a phase needs: frozen configs, prices, folds and where to write."""

    plan: ExperimentPlan
    plan_hash: str
    protocol: Protocol
    prices: PriceFrame
    baselines: BaselineSettings
    central_bps: float
    cost_levels: tuple[float, ...]
    guard: HoldoutGuard
    out: Path
    registry: Registry
    kronos_path: Path | None
    workers: int
    say: Callable[[str], None]


# ----------------------------------------------------------------------------- data
def market_arrays(ctx: Context) -> tuple[F32, F32, F32]:
    """(lev, forward return, long-only benchmark) on the development dates."""
    s, p = ctx.plan.loss, ctx.prices
    vol = ewm_volatility(p, s.vol_ewm_span_days)
    lev = (s.vol_target_annual / vol).clip(upper=s.max_vol_scale).where(p.tradable)
    ret = forward_returns(p, "open_to_open").where(p.tradable)
    bench = ret.mean(axis=1)
    return lev.to_numpy(np.float32), ret.to_numpy(np.float32), bench.to_numpy(np.float32)


def raw_inputs(ctx: Context, cand: Candidate) -> F32:
    """Unstandardised model inputs (dates, assets, features) for a candidate."""
    if cand.model != "kronos_small":
        panel = build_features(
            ctx.prices, ctx.protocol.features, cand.feature_set, _adopted_base(cand.feature_set, ctx)
        )
        return panel.values.astype(np.float32)
    if ctx.kronos_path is None or not ctx.kronos_path.exists():
        raise ConfigError("Kronos candidates need the cache: run `atu2 kronos-cache` first")
    k = KronosOutputs.load(ctx.kronos_path)
    if not k.dates.equals(ctx.prices.dates) or k.tickers != list(ctx.prices.tickers):
        raise ConfigError("the Kronos cache does not match the development prices; rebuild it")
    mode = ctx.plan.models["kronos_small"][cand.setting].mode
    if mode == "features":
        return k.embedding.astype(np.float32)
    daily = (ewm_volatility(ctx.prices, ctx.plan.loss.vol_ewm_span_days) / np.sqrt(TRADING_DAYS_PER_YEAR)).to_numpy()
    out: F32 = (k.forecast / daily).astype(np.float32)[:, :, None]
    return out


def _adopted_base(feature_set: str, ctx: Context) -> str | None:
    if feature_set not in ("F", "P"):
        return None
    phase1 = (
        json.loads((ctx.out / "phase1.json").read_text(encoding="utf-8")) if (ctx.out / "phase1.json").exists() else {}
    )
    base = phase1.get("adopted_base")
    if base is None:
        raise ConfigError("F and P need the adopted base from phase 1")
    return str(base)


def folds_for(ctx: Context) -> list[Fold]:
    """The frozen folds; training rows start where the largest base set (C) is defined for every asset."""
    panel = build_features(ctx.prices, ctx.protocol.features, "C")
    lev, _, _ = market_arrays(ctx)
    complete = np.all(np.isfinite(panel.values), axis=(1, 2)) & np.all(np.isfinite(lev), axis=1)
    first = ctx.prices.dates[int(np.argmax(complete))]
    return make_folds(ctx.prices.dates, ctx.plan.folds, ctx.guard, first_usable=first)


# ----------------------------------------------------------------------------- training jobs
@dataclass(frozen=True)
class Job:
    """One (candidate, seed, fold) training job; arrays travel with it to the worker."""

    cand: Candidate
    seed: int
    fold: Fold
    raw: F32
    lev: F32
    ret: F32
    bench: F32
    tradable: npt.NDArray[np.bool_]
    plan: ExperimentPlan
    dates: pd.DatetimeIndex
    checkpoint: Path


def run_job(job: Job) -> dict[str, Any]:
    """Trains one job and returns its validation positions and training summary."""
    dates = job.dates
    fit = dates.get_indexer(job.fold.fit).astype(np.int64)
    es = dates.get_indexer(job.fold.early_stop).astype(np.int64)
    val = dates.get_indexer(job.fold.validation).astype(np.int64)
    usable = job.tradable & np.isfinite(job.raw).all(axis=2) & np.isfinite(job.lev)
    scaler = Standardiser.fit(job.raw[fit][usable[fit]].astype(np.float64), job.plan.training.feature_clip)
    x = scaler.transform(job.raw.astype(np.float64)).astype(np.float32)
    data = TrainData(x, usable, job.lev, job.ret, job.bench)
    lp = job.plan.loss
    lw = LossWeights(
        lp.cost_bps / 1e4, lp.borrow_bps_per_year / 1e4, lp.turnover_penalty, lp.corr_penalty, lp.max_gross_exposure
    )
    setting = job.plan.models[job.cand.model][job.cand.setting]
    window = job.plan.training.window_days
    n_features = job.raw.shape[2]
    result = train(
        lambda: build_model(job.cand.model, setting, n_features, window),
        data,
        fit,
        es,
        job.plan.training,
        lw=lw,
        seed=job.seed,
    )
    save_checkpoint(job.checkpoint, result.model, {"best_epoch": result.best_epoch, "es_sharpe": result.best_es_sharpe})
    z = predict(result.model, data, val)
    return {
        "fold": job.fold.name,
        "seed": job.seed,
        "positions": z,
        "best_epoch": result.best_epoch,
        "es_sharpe": result.best_es_sharpe,
        "epochs": len(result.history),
    }


def positions_path(ctx: Context, cand: Candidate, seed: int) -> Path:
    """Stitched validation positions of one seed (Parquet, dates x assets)."""
    return ctx.out / "candidates" / cand.key / f"seed_{seed}" / "positions.parquet"


def train_candidate(ctx: Context, cand: Candidate, seeds: Sequence[int], folds: list[Fold]) -> dict[int, pd.DataFrame]:
    """Validation positions per seed, training what is missing (resumable); logs every run."""
    out: dict[int, pd.DataFrame] = {}
    todo = [s for s in seeds if not positions_path(ctx, cand, s).exists()]
    for s in seeds:
        if s not in todo:
            out[s] = pd.read_parquet(positions_path(ctx, cand, s))
    if todo:
        _check_cap(ctx, cand)
        raw = raw_inputs(ctx, cand)
        lev, ret, bench = market_arrays(ctx)
        jobs = [
            Job(
                cand,
                s,
                f,
                raw,
                lev,
                ret,
                bench,
                ctx.prices.tradable.to_numpy(),
                ctx.plan,
                ctx.prices.dates,
                ctx.out / "candidates" / cand.key / f"seed_{s}" / f"{f.name}.pt",
            )
            for s in todo
            for f in folds
        ]
        ctx.say(f"  training {cand.key}: seeds {todo} x {len(folds)} folds ({len(jobs)} jobs, {ctx.workers} workers)")
        try:
            if ctx.workers > 1:
                with ProcessPoolExecutor(max_workers=ctx.workers) as pool:
                    results = list(pool.map(run_job, jobs))
            else:
                results = [run_job(j) for j in jobs]
        except Exception as e:
            for s in todo:
                _record(
                    ctx, cand, direction="long_short", seed=s, status="failed", metrics_={}, details={"error": repr(e)}
                )
            raise
        for s in todo:
            parts = [r for r in results if r["seed"] == s]
            frames = [
                pd.DataFrame(r["positions"], index=f.validation, columns=ctx.prices.tickers)
                for f in folds
                for r in parts
                if r["fold"] == f.name
            ]
            z = pd.concat(frames)
            path = positions_path(ctx, cand, s)
            path.parent.mkdir(parents=True, exist_ok=True)
            z.to_parquet(path)
            (path.parent / "training.json").write_text(
                json.dumps([{k: v for k, v in r.items() if k != "positions"} for r in parts], indent=1),
                encoding="utf-8",
            )
            out[s] = z
    return out


# ----------------------------------------------------------------------------- evaluation
def backtest_positions(ctx: Context, z: pd.DataFrame, direction: str) -> ReturnSeries:
    """Validation backtest of positions z (validation dates x assets) at the central cost."""
    full = pd.DataFrame(np.nan, index=ctx.prices.dates, columns=ctx.prices.tickers)
    full.loc[z.index] = z.to_numpy()
    if direction == "long_flat":
        full = full.clip(lower=0.0)
    w = positions_to_weights(full, ctx.prices, ctx.baselines, capped=True)
    return _validation_backtest(ctx, w)


def _validation_backtest(ctx: Context, w: pd.DataFrame) -> ReturnSeries:
    a = pd.Timestamp(ctx.plan.folds.validation[0].start)
    b = pd.Timestamp(ctx.plan.folds.validation[-1].end)
    fwd = forward_returns(ctx.prices, "open_to_open")
    costs = CostModel.flat(ctx.central_bps, ctx.plan.loss.borrow_bps_per_year)
    return run_backtest(w.loc[a:b], fwd.loc[a:b], costs, "open_to_open")


def metrics(ctx: Context, rs: ReturnSeries) -> dict[str, Any]:
    """Cost sweep, Calmar, turnover, break-even and per-fold net Sharpe at the central cost."""
    sweep = cost_sweep(rs, ctx.cost_levels, ctx.plan.loss.borrow_bps_per_year)
    cols = [str(c) for c in sweep.columns]
    rows = sweep.to_numpy(dtype=float)
    table = {float(b): dict(zip(cols, map(float, rows[i]), strict=True)) for i, b in enumerate(sweep.index)}
    central = table[float(ctx.central_bps)]
    net = with_flat_cost(rs, ctx.central_bps, ctx.plan.loss.borrow_bps_per_year).net
    folds = {
        v.name: sharpe_ratio(net.loc[pd.Timestamp(v.start) : pd.Timestamp(v.end)].to_numpy())
        for v in ctx.plan.folds.validation
    }
    dd = float(central["max_drawdown"])
    return {
        "sharpe": {f"{b:g}": table[float(b)]["sharpe"] for b in ctx.cost_levels},
        "ann_return": float(central["ann_return"]),
        "max_drawdown": dd,
        "calmar": float(central["ann_return"]) / dd if dd > 0 else float("nan"),
        "turnover": float(central["turnover"]),
        "breakeven_bps": float(central["breakeven_bps"]),
        "fold_sharpe": folds,
        "first": str(rs.net.index[0].date()),
        "last": str(rs.net.index[-1].date()),
    }


def _median(values: list[float]) -> float:
    return float(np.median(values))


def summarise(per_seed: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Median over seeds (and min/max spread) of every reported metric."""
    first = next(iter(per_seed.values()))
    out: dict[str, Any] = {"seeds": sorted(per_seed)}
    for k in ("ann_return", "max_drawdown", "calmar", "turnover", "breakeven_bps"):
        vals = [m[k] for m in per_seed.values()]
        out[k] = _median(vals)
    out["sharpe"] = {b: _median([m["sharpe"][b] for m in per_seed.values()]) for b in first["sharpe"]}
    out["sharpe_spread"] = {
        b: [min(m["sharpe"][b] for m in per_seed.values()), max(m["sharpe"][b] for m in per_seed.values())]
        for b in first["sharpe"]
    }
    out["fold_sharpe"] = {f: _median([m["fold_sharpe"][f] for m in per_seed.values()]) for f in first["fold_sharpe"]}
    out["first"], out["last"] = first["first"], first["last"]
    return out


def _check_plausible(ctx: Context, key: str, m: dict[str, Any]) -> None:
    limit = ctx.plan.stop_rules.max_plausible_net_sharpe
    central = m["sharpe"][f"{ctx.central_bps:g}"]
    worst = max([central, *m["fold_sharpe"].values()])
    if worst > limit:
        raise ImplausibleResultError(
            f"{key}: validation net Sharpe at {ctx.central_bps:g} bps reaches {worst:.2f} (> {limit:g}); "
            "stopping as agreed (treated as a bug)"
        )


def evaluate_candidate(ctx: Context, cand: Candidate, z_by_seed: dict[int, pd.DataFrame]) -> dict[str, Any]:
    """Per direction: per-seed metrics (each checked against the stop rule), summary, registry entries."""
    result: dict[str, Any] = {"candidate": asdict(cand), "key": cand.key}
    if cand.model == "kronos_small":
        result["label"] = CONTAMINATION_LABEL
    for d in DIRECTIONS:
        per_seed = {}
        for s, z in sorted(z_by_seed.items()):
            m = metrics(ctx, backtest_positions(ctx, z, d))
            per_seed[s] = m
            _record(
                ctx,
                cand,
                direction=d,
                seed=s,
                status="ok",
                metrics_={"net_sharpe_central": m["sharpe"][f"{ctx.central_bps:g}"]},
                details={"fold_sharpe": m["fold_sharpe"]},
            )
            _check_plausible(ctx, f"{cand.key}/{d}/seed {s}", m)  # after logging: the run still counts
        result[d] = summarise(per_seed)
    return result


def _config_hash(ctx: Context, cand: Candidate | str, direction: str) -> str:
    ident = asdict(cand) if isinstance(cand, Candidate) else {"ensemble": cand}
    return hash_config(
        {"plan": ctx.plan_hash, "candidate": ident, "direction": direction, "tickers": list(ctx.prices.tickers)}
    )


def _record(
    ctx: Context,
    cand: Candidate | str,
    *,
    direction: str,
    seed: int,
    status: str,
    metrics_: dict[str, Any],
    details: dict[str, Any],
) -> None:
    key = cand.key if isinstance(cand, Candidate) else cand
    ctx.registry.record(
        run_id=f"m5a-{key}-{direction}-seed{seed}",
        config_hash=_config_hash(ctx, cand, direction),
        data_hash=ctx.prices.data_hash,
        seed=seed,
        status=status,
        metrics=metrics_,
        details={"experiment": "m5a", "key": key, "direction": direction, **details},
    )


def _check_cap(ctx: Context, cand: Candidate | str) -> None:
    known = {e["config_hash"] for e in ctx.registry.entries()}
    new = [h for h in (_config_hash(ctx, cand, d) for d in DIRECTIONS) if h not in known]
    total = len(known) + len(new)
    if total > ctx.plan.trials.cap:
        raise TrialCapError(f"starting {cand} would take the trial count to {total} (> cap {ctx.plan.trials.cap})")


def baseline_table(ctx: Context) -> dict[str, Any]:
    """The baselines on the same validation dates and costs (already counted as trials in M2)."""
    out = {}
    for name in BASELINES:
        for d in DIRECTIONS:
            w = baseline_weights(name, ctx.prices, ctx.baselines, d)  # type: ignore[arg-type]
            out[f"{name}/{d}"] = metrics(ctx, _validation_backtest(ctx, w))
    return out


# ----------------------------------------------------------------------------- phases
def wins(a: dict[str, float], b: dict[str, float]) -> int:
    """Folds in which a's validation net Sharpe is strictly higher than b's."""
    return sum(1 for f in a if a[f] > b[f])


def _save(ctx: Context, name: str, obj: dict[str, Any]) -> None:
    ctx.out.mkdir(parents=True, exist_ok=True)
    (ctx.out / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")


def phase1(ctx: Context) -> dict[str, Any]:
    """Feature-set ablation: nested adoption A -> B -> C, then F against the base and P."""
    p1 = ctx.plan.phases.phase1
    folds = folds_for(ctx)
    need = ctx.protocol.features.adoption.min_fold_wins
    results: dict[str, Any] = {}

    def run(fs: str) -> dict[str, Any]:
        cand = Candidate(p1.model, p1.setting, fs)
        r = evaluate_candidate(ctx, cand, train_candidate(ctx, cand, p1.seeds, folds))
        results[fs] = r
        ls = r["long_short"]
        ctx.say(
            f"  set {fs}: validation net Sharpe @2 bps {ls['sharpe'][f'{ctx.central_bps:g}']:.2f}, folds "
            + ", ".join(f"{k} {v:.2f}" for k, v in ls["fold_sharpe"].items())
        )
        return r

    adopted = p1.base_sets[0]
    run(adopted)
    decisions = []
    for fs in p1.base_sets[1:]:
        run(fs)
        w = wins(results[fs]["long_short"]["fold_sharpe"], results[adopted]["long_short"]["fold_sharpe"])
        decisions.append({"challenger": fs, "incumbent": adopted, "fold_wins": w, "adopted": w >= need})
        if w >= need:
            adopted = fs
    base = adopted
    _save(ctx, "phase1", {"adopted_base": base, "partial": True, "results": results, "decisions": decisions})
    for fs in p1.level_sets:
        run(fs)
    f_set, p_set = p1.level_sets
    f_vs_base = wins(results[f_set]["long_short"]["fold_sharpe"], results[base]["long_short"]["fold_sharpe"])
    f_vs_p = wins(results[f_set]["long_short"]["fold_sharpe"], results[p_set]["long_short"]["fold_sharpe"])
    f_adopted = f_vs_base >= need and f_vs_p >= need
    decisions.append(
        {
            "challenger": f_set,
            "incumbent": base,
            "fold_wins": f_vs_base,
            "vs_placebo_fold_wins": f_vs_p,
            "adopted": f_adopted,
        }
    )
    final = f_set if f_adopted else base
    out = {
        "adopted_base": base,
        "adopted": final,
        "results": results,
        "decisions": decisions,
        "folds": _fold_info(folds),
    }
    _save(ctx, "phase1", out)
    return out


def _fold_info(folds: list[Fold]) -> list[dict[str, Any]]:
    return [
        {
            "name": f.name,
            "fit": [str(f.fit[0].date()), str(f.fit[-1].date()), len(f.fit)],
            "early_stop": [str(f.early_stop[0].date()), str(f.early_stop[-1].date()), len(f.early_stop)],
            "validation": [str(f.validation[0].date()), str(f.validation[-1].date()), len(f.validation)],
        }
        for f in folds
    ]


def _load(ctx: Context, name: str) -> dict[str, Any]:
    path = ctx.out / f"{name}.json"
    if not path.exists():
        raise ConfigError(f"{name} has not been run yet ({path})")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def phase2(ctx: Context) -> dict[str, Any]:
    """Every model and fixed setting on the adopted set; best setting per model by stitched Sharpe."""
    p2 = ctx.plan.phases.phase2
    adopted = _load(ctx, "phase1")["adopted"]
    folds = folds_for(ctx)
    c = f"{ctx.central_bps:g}"
    results: dict[str, Any] = {}
    best: dict[str, str] = {}
    for model, settings in p2.candidates.items():
        for st in settings:
            cand = Candidate(model, st, "kronos" if model == "kronos_small" else adopted)
            r = evaluate_candidate(ctx, cand, train_candidate(ctx, cand, p2.seeds, folds))
            results[cand.key] = r
            ctx.say(f"  {cand.key}: validation net Sharpe @2 bps {r['long_short']['sharpe'][c]:.2f}")
        keys = [k for k in results if results[k]["candidate"]["model"] == model]
        best[model] = max(keys, key=lambda k: results[k]["long_short"]["sharpe"][c])
        _save(ctx, "phase2", {"adopted": adopted, "results": results, "best_setting": best, "partial": True})
    out = {"adopted": adopted, "results": results, "best_setting": best}
    _save(ctx, "phase2", out)
    return out


def choose_members(ctx: Context, phase2_out: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(members, reasons): top 2 by stitched Sharpe, a 3rd if positive; Kronos only if it beats all in every fold."""
    p3 = ctx.plan.phases.phase3
    c = f"{ctx.central_bps:g}"
    res = phase2_out["results"]
    best = list(phase2_out["best_setting"].values())
    reasons = []
    eligible = []
    for k in best:
        if res[k]["candidate"]["model"] == "kronos_small":
            others = [o for o in best if o != k]
            beats = all(
                res[k]["long_short"]["fold_sharpe"][f] > res[o]["long_short"]["fold_sharpe"][f]
                for o in others
                for f in res[k]["long_short"]["fold_sharpe"]
            )
            verdict = "beats" if beats else "does not beat"
            reasons.append(f"{k}: {verdict} every other candidate in every fold ({CONTAMINATION_LABEL})")
            if not beats:
                continue
        eligible.append(k)
    ranked = sorted(eligible, key=lambda k: res[k]["long_short"]["sharpe"][c], reverse=True)
    members = ranked[: p3.top_k_min]
    if len(ranked) > p3.top_k_min and p3.top_k_max > p3.top_k_min:
        third = ranked[p3.top_k_min]
        joins = res[third]["long_short"]["sharpe"][c] > 0
        value = res[third]["long_short"]["sharpe"][c]
        reasons.append(
            f"third candidate {third}: stitched net Sharpe {value:.2f} -> {'joins' if joins else 'does not join'}"
        )
        if joins:
            members.append(third)
    return members, reasons


def mean_frames(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Element-wise mean of frames with identical index and columns (NaN if any input is NaN)."""
    first = frames[0]
    if any(not (f.index.equals(first.index) and f.columns.equals(first.columns)) for f in frames):
        raise ConfigError("positions to average do not share dates and assets")
    return pd.DataFrame(np.mean([f.to_numpy() for f in frames], axis=0), index=first.index, columns=first.columns)


def phase3(ctx: Context) -> dict[str, Any]:
    """Ensemble: members averaged over seeds 1-5, then equal weight across members."""
    p3 = ctx.plan.phases.phase3
    p2 = _load(ctx, "phase2")
    members, reasons = choose_members(ctx, p2)
    folds = folds_for(ctx)
    averaged = []
    for k in members:
        cd = p2["results"][k]["candidate"]
        cand = Candidate(cd["model"], cd["setting"], cd["feature_set"])
        z = train_candidate(ctx, cand, p3.seeds, folds)
        averaged.append(mean_frames([z[s] for s in p3.seeds]))
    name = "ensemble:" + "+".join(members)
    _check_cap(ctx, name)
    ens = mean_frames(averaged)
    result: dict[str, Any] = {"members": members, "reasons": reasons}
    for d in DIRECTIONS:
        m = metrics(ctx, backtest_positions(ctx, ens, d))
        _record(
            ctx,
            name,
            direction=d,
            seed=0,
            status="ok",
            metrics_={"net_sharpe_central": m["sharpe"][f"{ctx.central_bps:g}"]},
            details={"members": members},
        )
        _check_plausible(ctx, f"{name}/{d}", m)
        result[d] = m
    path = ctx.out / "ensemble_positions.parquet"
    ens.to_parquet(path)
    result["baselines"] = baseline_table(ctx)
    result["trial_count"] = ctx.registry.trial_count()
    _save(ctx, "phase3", result)
    return result


# ----------------------------------------------------------------------------- report
def _row(name: str, m: dict[str, Any], levels: Sequence[str], spread: bool = False) -> str:
    cells = [f"{m['sharpe'][b]:.2f}" for b in levels]
    if spread and "sharpe_spread" in m:
        lo, hi = m["sharpe_spread"]["2"]
        cells[levels.index("2")] += f" [{lo:.2f}, {hi:.2f}]"
    folds = " / ".join(f"{v:.2f}" for v in m["fold_sharpe"].values())
    return (
        f"| {name} | " + " | ".join(cells) + f" | {folds} | {m['max_drawdown']:.1%} | {m['calmar']:.2f} | "
        f"{m['turnover']:.3f} | {m['breakeven_bps']:.1f} |"
    )


def render_report(ctx: Context) -> str:
    """Markdown summary of the phases run so far (validation folds only)."""
    levels = [f"{b:g}" for b in ctx.cost_levels]
    head = (
        "| configuration | "
        + " | ".join(f"{b} bps" for b in levels)
        + " | V1 / V2 / V3 @2 | max DD | Calmar | turnover/day | break-even bps |"
    )
    sep = "|" + "---|" * (len(levels) + 6)
    md = [
        "# M5a validation report (development data only; the holdout is closed)",
        "",
        f"Plan hash `{ctx.plan_hash[:16]}`; validation 2020-01-02 to 2023-11-30 (stitched folds V1-V3); "
        f"net of flat one-way costs plus {ctx.plan.loss.borrow_bps_per_year:g} bps/yr short borrow; "
        "2x gross cap; open-to-open. Models: median over seeds, [min, max] at 2 bps.",
    ]
    out = ctx.out
    if (out / "phase1.json").exists():
        p1 = _load(ctx, "phase1")
        md += ["", "## Phase 1: feature sets (LSTM m, long/short)", head, sep]
        md += [_row(f"set {k}", r["long_short"], levels, True) for k, r in p1["results"].items()]
        md += ["", "Adoption (2 of 3 folds; ties to the simpler set):"]
        for d in p1["decisions"]:
            extra = f", vs P {d['vs_placebo_fold_wins']}/3" if "vs_placebo_fold_wins" in d else ""
            md.append(
                f"- {d['challenger']} vs {d['incumbent']}: wins {d['fold_wins']}/3{extra} -> "
                f"{'adopted' if d['adopted'] else 'not adopted'}"
            )
        md.append(f"- adopted set: **{p1.get('adopted', p1['adopted_base'])}**")
    if (out / "phase2.json").exists():
        p2 = _load(ctx, "phase2")
        for d in DIRECTIONS:
            md += ["", f"## Phase 2: models ({d})", head, sep]
            for k, r in p2["results"].items():
                label = f" ({r['label']})" if "label" in r else ""
                md.append(_row(k + label, r[d], levels, True))
        md += ["", "Best setting per model: " + ", ".join(f"{m}: {k}" for m, k in p2["best_setting"].items())]
    if (out / "phase3.json").exists():
        p3 = _load(ctx, "phase3")
        md += ["", "## Phase 3: proposed ensemble", f"Members: {', '.join(p3['members'])}"]
        md += [f"- {r}" for r in p3["reasons"]]
        md += ["", head, sep]
        md += [_row(f"ensemble ({d})", p3[d], levels) for d in DIRECTIONS]
        md += ["", "## Baselines on the same validation dates", head, sep]
        md += [_row(k, m, levels) for k, m in p3["baselines"].items()]
        md += ["", f"Trials in registry: {p3['trial_count']} (cap {ctx.plan.trials.cap})."]
    return "\n".join(md) + "\n"
