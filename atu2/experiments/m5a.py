"""M5a experiments on the validation folds only (docs/experiment_plan.md, ADRs 0014-0019).

Phase 1  feature sets A, B, C, then F and P on the adopted base (LSTM, setting m, 3 seeds)
Phase 2  every model and fixed setting on the adopted set (3 seeds); Kronos uses its own inputs
Phase 3  equal-weight ensemble of the top candidates, each averaged over seeds 1 to 5

Every (configuration, seed, fold) trains on the fold's fitting dates, stops early on the
fold's early-stopping dates and predicts the fold's validation dates. Validation positions are
stitched (the folds are contiguous) and evaluated with the backtest engine exactly as the
baselines are: w = z min(15 % / vol, 10) / N_t, 2x gross cap, open-to-open, flat costs 0-5 bps
plus 50 bps a year short borrow. Long/flat clips the same positions at 0.

Trials: one per (model, setting, feature set, direction), seeds excluded; the identity is fixed by
the plan version that defined the configurations (ADR 0020). A phase does not start if the full
plan projects above the cap, and a configuration is not started if its new trials would exceed it.
Stop rules (ADR 0020): the median across seeds of the validation net Sharpe at 2 bps, per fold or
stitched (the ensemble: its own series), above the limit raises ImplausibleResultError; a single
seed or the seed-averaged positions above it is a flag that triggers a leakage re-check (a failed
re-check raises LeakageError). Holdout dates are refused by the guard.
"""

import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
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
from atu2.core.metrics import TRADING_DAYS_PER_YEAR, annualised_return, annualised_volatility, sharpe_ratio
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
from atu2.models.kronos import CONTAMINATION_LABEL, KronosOutputs, compute_kronos_outputs, load_kronos
from atu2.models.losses import LossWeights
from atu2.models.registry import build_model
from atu2.training.checkpoints import load_checkpoint, save_checkpoint
from atu2.training.seeds import seed_everything
from atu2.training.trainer import TrainData, predict, train

DIRECTIONS = ("long_short", "long_flat")
F32 = npt.NDArray[np.float32]


class ImplausibleResultError(ATUError):
    """A validation net Sharpe at the central cost above the plan's limit (treated as a bug)."""


class TrialCapError(ATUError):
    """Starting a configuration would take the registry above the plan's trial cap."""


class MissingJobsError(ATUError):
    """A no-training run needs jobs that have neither positions nor a checkpoint."""


class LeakageError(ATUError):
    """A leakage re-check of a flagged candidate found inputs that change when future data is removed."""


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
    kronos_code: Path = Path("data/external/kronos")
    kronos_weights: Path = Path("data/external/hf")
    allow_training: bool = True  # False: only saved positions and checkpoints are used (no training)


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
    allow_training: bool = True


def _resume(job: Job, data: TrainData, val: npt.NDArray[np.int64], n_features: int) -> dict[str, Any] | None:
    """
    Validation positions from the job's saved best weights, or None if there is no usable
    checkpoint. Training is deterministic (T-DET-1), so this equals training the job again.
    """
    if not job.checkpoint.exists():
        return None
    setting = job.plan.models[job.cand.model][job.cand.setting]
    model = build_model(job.cand.model, setting, n_features, job.plan.training.window_days)
    try:
        meta = load_checkpoint(job.checkpoint, model)
    except (RuntimeError, OSError, KeyError, EOFError):
        return None  # unreadable: train again
    seed_everything(job.seed, job.plan.training.torch_threads)
    return {
        "fold": job.fold.name,
        "seed": job.seed,
        "positions": predict(model, data, val),
        "best_epoch": meta["best_epoch"],
        "es_sharpe": meta["es_sharpe"],
        "epochs": meta.get("epochs"),
        "resumed_from_checkpoint": True,
    }


def run_job(job: Job) -> dict[str, Any]:
    """
    Trains one job (or resumes it from its checkpoint) and returns its validation positions and
    training summary.
    """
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
        lp.cost_bps / 1e4,
        lp.borrow_bps_per_year / 1e4,
        lp.turnover_penalty,
        lp.corr_penalty,
        lp.max_gross_exposure,
        cost_scale=lp.train_cost_scale,
        softmin_weight=lp.softmin_window_weight,
    )
    setting = job.plan.models[job.cand.model][job.cand.setting]
    window = job.plan.training.window_days
    n_features = job.raw.shape[2]
    resumed = _resume(job, data, val, n_features)
    if resumed is not None:
        return resumed
    if not job.allow_training:
        raise MissingJobsError(
            f"{job.cand.key} seed {job.seed} {job.fold.name}: no usable checkpoint (training is off)"
        )
    result = train(
        lambda: build_model(job.cand.model, setting, n_features, window),
        data,
        fit,
        es,
        job.plan.training,
        lw=lw,
        seed=job.seed,
    )
    save_checkpoint(
        job.checkpoint,
        result.model,
        {"best_epoch": result.best_epoch, "es_sharpe": result.best_es_sharpe, "epochs": len(result.history)},
    )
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
    if todo and not ctx.allow_training:
        missing = [
            f"{cand.key}/seed_{s}/{f.name}"
            for s in todo
            for f in folds
            if not (ctx.out / "candidates" / cand.key / f"seed_{s}" / f"{f.name}.pt").exists()
        ]
        if missing:
            raise MissingJobsError(f"{len(missing)} jobs are missing and training is off: {', '.join(missing[:9])}")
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
                ctx.allow_training,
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


def _block(net: pd.Series, gross: pd.Series) -> dict[str, float]:
    x = net.to_numpy(dtype=float)
    return {
        "sharpe": sharpe_ratio(x),
        "ann_return": annualised_return(x),
        "ann_vol": annualised_volatility(x),
        "gross": float(gross.mean()),
    }


def metrics(ctx: Context, rs: ReturnSeries) -> dict[str, Any]:
    """
    At the central cost: Sharpe at every cost level; annualised return and volatility and mean gross
    exposure next to the Sharpe, stitched and per fold; drawdown, Calmar, turnover and break-even.
    """
    sweep = cost_sweep(rs, ctx.cost_levels, ctx.plan.loss.borrow_bps_per_year)
    cols = [str(c) for c in sweep.columns]
    rows = sweep.to_numpy(dtype=float)
    table = {float(b): dict(zip(cols, map(float, rows[i]), strict=True)) for i, b in enumerate(sweep.index)}
    central = table[float(ctx.central_bps)]
    net = with_flat_cost(rs, ctx.central_bps, ctx.plan.loss.borrow_bps_per_year).net
    gross = rs.weights.abs().sum(axis=1)
    folds = {
        v.name: _block(
            net.loc[pd.Timestamp(v.start) : pd.Timestamp(v.end)], gross.loc[pd.Timestamp(v.start) : pd.Timestamp(v.end)]
        )
        for v in ctx.plan.folds.validation
    }
    dd = float(central["max_drawdown"])
    return {
        "sharpe": {f"{b:g}": table[float(b)]["sharpe"] for b in ctx.cost_levels},
        **{k: v for k, v in _block(net, gross).items() if k != "sharpe"},
        "max_drawdown": dd,
        "calmar": float(central["ann_return"]) / dd if dd > 0 else float("nan"),
        "turnover": float(central["turnover"]),
        "breakeven_bps": float(central["breakeven_bps"]),
        "folds": folds,
        "fold_sharpe": {k: v["sharpe"] for k, v in folds.items()},
        "first": str(rs.net.index[0].date()),
        "last": str(rs.net.index[-1].date()),
    }


def _aggregate(items: list[Any], fn: Callable[[list[float]], float]) -> Any:
    """Applies fn across seeds to every number of identically shaped metric dicts."""
    first = items[0]
    if isinstance(first, dict):
        return {k: _aggregate([i[k] for i in items], fn) for k in first}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return fn([float(i) for i in items])
    return first


def summarise(per_seed: dict[int, dict[str, Any]], averaged: dict[str, Any]) -> dict[str, Any]:
    """
    Median and mean over seeds of every metric, the metrics of the seed-averaged positions, and the
    seed range of the central Sharpe. Top-level "sharpe" and "fold_sharpe" are the medians: the
    pre-registered decision metric.
    """
    items = [per_seed[s] for s in sorted(per_seed)]
    median = _aggregate(items, lambda v: float(np.median(v)))
    mean = _aggregate(items, lambda v: float(np.mean(v)))
    return {
        **median,
        "seeds": sorted(per_seed),
        "median": median,
        "mean": mean,
        "seed_averaged": averaged,
        "sharpe_spread": {
            b: [min(m["sharpe"][b] for m in items), max(m["sharpe"][b] for m in items)] for b in items[0]["sharpe"]
        },
    }


def _above(ctx: Context, m: dict[str, Any]) -> list[str]:
    """Where a metric dict exceeds the limit: 'stitched' and/or fold names."""
    limit = ctx.plan.stop_rules.max_plausible_net_sharpe
    out = ["stitched"] if m["sharpe"][f"{ctx.central_bps:g}"] > limit else []
    return out + [f for f, v in m["fold_sharpe"].items() if v > limit]


def _check_plausible(ctx: Context, key: str, m: dict[str, Any]) -> None:
    """Stop rule (ADR 0020) on a summary's medians (or the ensemble's own series)."""
    where = _above(ctx, m)
    if where:
        limit = ctx.plan.stop_rules.max_plausible_net_sharpe
        raise ImplausibleResultError(
            f"{key}: median validation net Sharpe at {ctx.central_bps:g} bps above {limit:g} in {', '.join(where)}; "
            "stopping as agreed (treated as a bug)"
        )


def _truncated(prices: PriceFrame, cut: pd.Timestamp) -> PriceFrame:
    sl = {f: getattr(prices, f).loc[:cut] for f in ("open", "high", "low", "close", "volume", "adj_close", "tradable")}
    return PriceFrame(**sl, adjusted=prices.adjusted, data_hash=f"{prices.data_hash}<= {cut.date()}")


def leakage_recheck(ctx: Context, cand: Candidate, where: list[str]) -> dict[str, Any]:
    """
    Re-check for look-ahead in a flagged candidate's inputs: rebuild them from prices truncated at
    three dates inside each flagged fold and compare with the full build up to each cut (T-LEAK-1 on
    the real data), plus the volatility scaling. Kronos inputs are recomputed with the frozen model.
    """
    names = (
        [v.name for v in ctx.plan.folds.validation] if "stitched" in where else [w for w in where if w != "stitched"]
    )
    windows_ = {v.name: v for v in ctx.plan.folds.validation}
    full = raw_inputs(ctx, cand)
    lev_full, _, _ = market_arrays(ctx)
    checks = []
    for name in names:
        v = windows_[name]
        dates = ctx.prices.dates
        span = dates[(dates >= pd.Timestamp(v.start)) & (dates <= pd.Timestamp(v.end))]
        for q in (0.25, 0.5, 0.75):
            cut = span[int(q * (len(span) - 1))]
            n = int(dates.searchsorted(cut)) + 1
            sub_ctx = replace(ctx, prices=_truncated(ctx.prices, cut))
            if cand.model == "kronos_small":
                part = _kronos_inputs_at(sub_ctx, cand, n - 1)
                same = bool(np.array_equal(np.nan_to_num(part, nan=-9e9), np.nan_to_num(full[n - 1], nan=-9e9)))
            else:
                part = raw_inputs(sub_ctx, cand)
                same = bool(np.array_equal(np.nan_to_num(part, nan=-9e9), np.nan_to_num(full[:n], nan=-9e9)))
            lev_part, _, _ = market_arrays(sub_ctx)
            same_lev = bool(np.array_equal(np.nan_to_num(lev_part, nan=-9e9), np.nan_to_num(lev_full[:n], nan=-9e9)))
            checks.append(
                {"fold": name, "cut": str(cut.date()), "inputs_identical": same, "vol_scaling_identical": same_lev}
            )
    passed = all(c["inputs_identical"] and c["vol_scaling_identical"] for c in checks)
    return {"passed": passed, "checks": checks}


def _kronos_inputs_at(ctx: Context, cand: Candidate, i: int) -> F32:
    """Kronos inputs at date index i recomputed with the frozen model on (truncated) prices."""
    tok, model = _kronos_model(ctx)
    k = ctx.plan.kronos
    out = compute_kronos_outputs(ctx.prices, tok, model, context_days=k.context_days, clip=k.clip, only_index=[i])
    mode = ctx.plan.models["kronos_small"][cand.setting].mode
    if mode == "features":
        emb: F32 = out.embedding[i].astype(np.float32)
        return emb
    daily = (ewm_volatility(ctx.prices, ctx.plan.loss.vol_ewm_span_days) / np.sqrt(TRADING_DAYS_PER_YEAR)).to_numpy()
    res: F32 = (out.forecast[i] / daily[i]).astype(np.float32)[:, None]
    return res


_KRONOS: dict[str, Any] = {}


def _kronos_model(ctx: Context) -> tuple[Any, Any]:
    if "model" not in _KRONOS:
        _KRONOS["model"] = load_kronos(
            ctx.kronos_code, ctx.kronos_weights / "Kronos-Tokenizer-base", ctx.kronos_weights / "Kronos-small"
        )
    tok, model = _KRONOS["model"]
    return tok, model


def evaluate_candidate(ctx: Context, cand: Candidate, z_by_seed: dict[int, pd.DataFrame]) -> dict[str, Any]:
    """
    Per direction: per-seed metrics (each logged), the seed-averaged positions, the summary; a seed
    above the limit is flagged and re-checked for leakage (a failed re-check stops); the stop rule
    applies to the per-fold and stitched medians (ADR 0020).
    """
    result: dict[str, Any] = {"candidate": asdict(cand), "key": cand.key, "flags": []}
    if cand.model == "kronos_small":
        result["label"] = CONTAMINATION_LABEL
    recheck: dict[str, Any] | None = None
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
        averaged = metrics(ctx, backtest_positions(ctx, mean_frames([z_by_seed[s] for s in sorted(z_by_seed)]), d))
        flagged = {str(s): _above(ctx, m) for s, m in per_seed.items() if _above(ctx, m)}
        if _above(ctx, averaged):
            flagged["seed_averaged"] = _above(ctx, averaged)
        if flagged:
            where = sorted({w for ws in flagged.values() for w in ws})
            if recheck is None:
                ctx.say(f"  FLAG {cand.key}/{d}: seeds above the limit {flagged}; leakage re-check ...")
                recheck = leakage_recheck(ctx, cand, where)
            result["flags"].append({"direction": d, "where": flagged, "recheck": recheck})
            ctx.say(
                f"  leakage re-check {'passed' if recheck['passed'] else 'FAILED'} ({len(recheck['checks'])} checks)"
            )
            if not recheck["passed"]:
                raise LeakageError(f"{cand.key}: leakage re-check failed: {recheck['checks']}")
        result[d] = summarise(per_seed, averaged)
        _check_plausible(ctx, f"{cand.key}/{d}", result[d])
    return result


def _config_hash(ctx: Context, cand: Candidate | str, direction: str) -> str:
    """Trial identity (ADR 0020): fixed by the plan version that defined the configurations, not by seeds."""
    ident = asdict(cand) if isinstance(cand, Candidate) else {"ensemble": cand}
    return hash_config(
        {
            "plan": ctx.plan.trials.identity_plan_hash,
            "candidate": ident,
            "direction": direction,
            "tickers": list(ctx.prices.tickers),
        }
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
        details={"experiment": "m5a", "key": key, "direction": direction, "plan": ctx.plan_hash, **details},
    )


def _check_cap(ctx: Context, cand: Candidate | str) -> None:
    known = {e["config_hash"] for e in ctx.registry.entries()}
    new = [h for h in (_config_hash(ctx, cand, d) for d in DIRECTIONS) if h not in known]
    total = len(known) + len(new)
    if total > ctx.plan.trials.cap:
        raise TrialCapError(f"starting {cand} would take the trial count to {total} (> cap {ctx.plan.trials.cap})")


def projected_trials(ctx: Context) -> dict[str, int]:
    """
    Projected registry total for the full plan, directions counted separately: trials outside M5a
    (the baselines) plus the plan's worst case (every M5a configuration logged so far is part of it).
    """
    entries = ctx.registry.entries()
    other = {e["config_hash"] for e in entries if e.get("details", {}).get("experiment") != "m5a"}
    m5a_done = {e["config_hash"] for e in entries if e.get("details", {}).get("experiment") == "m5a"}
    projected = len(other) + max(ctx.plan.trials.worst_case_new, len(m5a_done))
    return {
        "outside_m5a": len(other),
        "m5a_logged": len(m5a_done),
        "m5a_planned": ctx.plan.trials.worst_case_new,
        "projected_total": projected,
        "cap": ctx.plan.trials.cap,
    }


def check_projection(ctx: Context) -> dict[str, int]:
    """Prints the projection and refuses to start when it exceeds the cap."""
    p = projected_trials(ctx)
    ctx.say(
        f"projected trials for the full plan (directions separately): {p['outside_m5a']} outside M5a + "
        f"{p['m5a_planned']} planned M5a = {p['projected_total']} (cap {p['cap']}; M5a logged so far {p['m5a_logged']})"
    )
    if p["projected_total"] > p["cap"]:
        raise TrialCapError(f"the full plan projects {p['projected_total']} trials (> cap {p['cap']})")
    return p


def baseline_table(ctx: Context) -> dict[str, Any]:
    """The baselines on the same validation dates and costs (already counted as trials in M2)."""
    out = {}
    for name in BASELINES:
        for d in DIRECTIONS:
            w = baseline_weights(name, ctx.prices, ctx.baselines, d)  # type: ignore[arg-type]
            out[f"{name}/{d}"] = metrics(ctx, _validation_backtest(ctx, w))
    return out


# ----------------------------------------------------------------------------- inventory
def planned_candidates(ctx: Context) -> dict[str, Candidate]:
    """Every pre-registered configuration (phase 1 sets; phase 2 on the adopted set once phase 1 ran) by key."""
    p1, p2 = ctx.plan.phases.phase1, ctx.plan.phases.phase2
    out = {c.key: c for c in (Candidate(p1.model, p1.setting, fs) for fs in (*p1.base_sets, *p1.level_sets))}
    phase1 = ctx.out / "phase1.json"
    if phase1.exists():
        adopted = json.loads(phase1.read_text(encoding="utf-8"))["adopted"]
        for model, settings in p2.candidates.items():
            for st in settings:
                c = Candidate(model, st, "kronos" if model == "kronos_small" else adopted)
                out[c.key] = c
    return out


def job_inventory(ctx: Context) -> list[dict[str, Any]]:
    """
    Per planned configuration: jobs expected (plan seeds x folds), jobs with a checkpoint, seeds with
    stitched positions, and the missing jobs (neither positions for the seed nor a checkpoint). Once
    phase 2 is complete, the phase-3 members (frozen rule) also expect the phase-3 seeds. Read-only.
    """
    folds = [v.name for v in ctx.plan.folds.validation]
    common = set(ctx.plan.phases.phase1.seeds) | set(ctx.plan.phases.phase2.seeds)
    members: list[str] = []
    phase2 = ctx.out / "phase2.json"
    if phase2.exists():
        p2 = json.loads(phase2.read_text(encoding="utf-8"))
        if not p2.get("partial"):
            members = choose_members(ctx, p2)[0]
    rows = []
    for key in planned_candidates(ctx):
        seeds = sorted(common | set(ctx.plan.phases.phase3.seeds)) if key in members else sorted(common)
        base = ctx.out / "candidates" / key
        done = [(s, f) for s in seeds for f in folds if (base / f"seed_{s}" / f"{f}.pt").exists()]
        positions = [s for s in seeds if (base / f"seed_{s}" / "positions.parquet").exists()]
        missing = [f"seed_{s}/{f}" for s in seeds for f in folds if s not in positions and (s, f) not in done]
        rows.append(
            {
                "key": key,
                "expected": len(seeds) * len(folds),
                "checkpointed": len(done),
                "seeds_with_positions": len(positions),
                "seeds": len(seeds),
                "missing": missing,
            }
        )
    return rows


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
    c = f"{ctx.central_bps:g}"
    results: dict[str, Any] = {}

    def run(fs: str) -> dict[str, Any]:
        cand = Candidate(p1.model, p1.setting, fs)
        r = evaluate_candidate(ctx, cand, train_candidate(ctx, cand, p1.seeds, folds))
        results[fs] = r
        ls = r["long_short"]
        ctx.say(
            f"  set {fs}: stitched net Sharpe @2 bps median {ls['median']['sharpe'][c]:.2f}, mean "
            f"{ls['mean']['sharpe'][c]:.2f}, seed-averaged {ls['seed_averaged']['sharpe'][c]:.2f}"
        )
        ctx.say(
            f"  set {fs}: median per fold "
            + ", ".join(f"{k} {v:.2f}" for k, v in ls["fold_sharpe"].items())
            + f"; gross {ls['gross']:.2f}, ann vol {ls['ann_vol']:.1%}; seeds {len(ls['seeds'])}"
        )
        return r

    baselines = baseline_table(ctx)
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
    _save(
        ctx,
        "phase1",
        {"adopted_base": base, "partial": True, "results": results, "decisions": decisions, "baselines": baselines},
    )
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
        "baselines": baselines,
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
    baselines = baseline_table(ctx)
    for model, settings in p2.candidates.items():
        for st in settings:
            cand = Candidate(model, st, "kronos" if model == "kronos_small" else adopted)
            r = evaluate_candidate(ctx, cand, train_candidate(ctx, cand, p2.seeds, folds))
            results[cand.key] = r
            ls = r["long_short"]
            ctx.say(
                f"  {cand.key}: stitched net Sharpe @2 bps median {ls['median']['sharpe'][c]:.2f}, mean "
                f"{ls['mean']['sharpe'][c]:.2f}, seed-averaged {ls['seed_averaged']['sharpe'][c]:.2f}; folds "
                + ", ".join(f"{k} {v:.2f}" for k, v in ls["fold_sharpe"].items())
            )
        keys = [k for k in results if results[k]["candidate"]["model"] == model]
        best[model] = max(keys, key=lambda k: results[k]["long_short"]["sharpe"][c])
        _save(
            ctx,
            "phase2",
            {"adopted": adopted, "results": results, "best_setting": best, "partial": True, "baselines": baselines},
        )
    out = {"adopted": adopted, "results": results, "best_setting": best, "baselines": baselines}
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
    """Ensemble: each member averaged over the phase-3 seeds, then equal weight across members."""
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
def _cell(b: dict[str, float]) -> str:
    """Sharpe with annualised return, annualised volatility and mean gross exposure (ADR 0020)."""
    return f"{b['sharpe']:.2f} ({b['ann_return']:+.1%} / {b['ann_vol']:.1%} / {b['gross']:.2f})"


def _stitched(m: dict[str, Any], c: str) -> dict[str, float]:
    return {"sharpe": m["sharpe"][c], "ann_return": m["ann_return"], "ann_vol": m["ann_vol"], "gross": m["gross"]}


def _summary_rows(name: str, m: dict[str, Any], levels: Sequence[str], c: str) -> list[str]:
    """One row per statistic: the seed median, mean and the seed-averaged positions (or the series itself)."""
    stats = (
        [("median", m["median"]), ("mean", m["mean"]), ("seed-avg", m["seed_averaged"])] if "median" in m else [("", m)]
    )
    rows = []
    for label, x in stats:
        cells = [f"{x['sharpe'][b]:.2f}" for b in levels]
        rows.append(
            f"| {name} | {label} | "
            + " | ".join(cells)
            + f" | {x['ann_return']:+.1%} | {x['ann_vol']:.1%} | {x['gross']:.2f} | {x['max_drawdown']:.1%} | "
            f"{x['calmar']:.2f} | {x['turnover']:.3f} | {x['breakeven_bps']:.1f} |"
        )
    if "sharpe_spread" in m:
        lo, hi = m["sharpe_spread"][c]
        rows[0] = rows[0].replace(f"| {name} | median |", f"| {name} | median [{lo:.2f}, {hi:.2f}] |", 1)
    return rows


def _summary_table(levels: Sequence[str]) -> list[str]:
    head = (
        "| configuration | statistic | "
        + " | ".join(f"Sharpe {b} bps" for b in levels)
        + " | ann return | ann vol | gross | max DD | Calmar | turnover/day | break-even bps |"
    )
    return [head, "|" + "---|" * (len(levels) + 9)]


def _fold_rows(name: str, m: dict[str, Any], c: str, folds: Sequence[str]) -> list[str]:
    """Per fold and stitched at the central cost: Sharpe (ann return / ann vol / gross)."""
    stats = (
        [("median", m["median"]), ("mean", m["mean"]), ("seed-avg", m["seed_averaged"])] if "median" in m else [("", m)]
    )
    return [
        f"| {name} | {label} | " + " | ".join(_cell(x["folds"][f]) for f in folds) + f" | {_cell(_stitched(x, c))} |"
        for label, x in stats
    ]


def _fold_table(folds: Sequence[str]) -> list[str]:
    return [
        "| configuration | statistic | " + " | ".join(folds) + " | stitched |",
        "|" + "---|" * (len(folds) + 3),
    ]


def _baseline_section(base: dict[str, Any], levels: Sequence[str], c: str, folds: Sequence[str]) -> list[str]:
    md = ["", "### Baselines on the same validation dates and costs", *_summary_table(levels)]
    for k, m in base.items():
        md += _summary_rows(k, m, levels, c)
    md += ["", f"### Baselines per fold, net at {c} bps: Sharpe (ann return / ann vol / gross)", *_fold_table(folds)]
    for k, m in base.items():
        md += _fold_rows(k, m, c, folds)
    return md


def _flag_lines(results: dict[str, Any]) -> list[str]:
    out = []
    for k, r in results.items():
        for f in r.get("flags", []):
            rc = f["recheck"]
            out.append(
                f"- {k}/{f['direction']}: above the limit {f['where']}; leakage re-check "
                f"{'passed' if rc['passed'] else 'FAILED'} ({len(rc['checks'])} checks)"
            )
    return out


def render_report(ctx: Context) -> str:
    """Markdown summary of the phases run so far (validation folds only; ADR 0020 reporting)."""
    levels = [f"{b:g}" for b in ctx.cost_levels]
    c = f"{ctx.central_bps:g}"
    folds = [v.name for v in ctx.plan.folds.validation]
    md = [
        "# M5a validation report (development data only; the holdout is closed)",
        "",
        f"Plan hash `{ctx.plan_hash[:16]}`; validation {ctx.plan.folds.validation[0].start} to 2023-11-30 "
        f"(stitched folds {', '.join(folds)}); net of flat one-way costs plus "
        f"{ctx.plan.loss.borrow_bps_per_year:g} bps/yr short borrow; {ctx.plan.loss.max_gross_exposure:g}x gross cap; "
        "open-to-open. Models: median over seeds [min, max at "
        f"{c} bps], mean over seeds, and the seed-averaged positions. Every Sharpe comes with annualised "
        "return, annualised volatility and mean gross exposure. Decisions use the seed medians.",
    ]
    out = ctx.out
    base: dict[str, Any] | None = None
    if (out / "phase1.json").exists():
        p1 = _load(ctx, "phase1")
        base = p1.get("baselines", base)
        md += ["", "## Phase 1: feature sets (LSTM m, long/short)", *_summary_table(levels)]
        for k, r in p1["results"].items():
            md += _summary_rows(f"set {k}", r["long_short"], levels, c)
        md += ["", f"Per fold, net at {c} bps: Sharpe (ann return / ann vol / gross)", *_fold_table(folds)]
        for k, r in p1["results"].items():
            md += _fold_rows(f"set {k}", r["long_short"], c, folds)
        md += ["", "Adoption (2 of 3 folds on the seed medians; ties to the simpler set):"]
        for d in p1["decisions"]:
            extra = f", vs P {d['vs_placebo_fold_wins']}/3" if "vs_placebo_fold_wins" in d else ""
            md.append(
                f"- {d['challenger']} vs {d['incumbent']}: wins {d['fold_wins']}/3{extra} -> "
                f"{'adopted' if d['adopted'] else 'not adopted'}"
            )
        md.append(f"- adopted set: **{p1.get('adopted', p1['adopted_base'])}**")
        md += _flag_lines(p1["results"])
    if (out / "phase2.json").exists():
        p2 = _load(ctx, "phase2")
        base = p2.get("baselines", base)
        for d in DIRECTIONS:
            md += ["", f"## Phase 2: models ({d})", *_summary_table(levels)]
            for k, r in p2["results"].items():
                label = f" ({r['label']})" if "label" in r else ""
                md += _summary_rows(k + label, r[d], levels, c)
            md += ["", f"Per fold, net at {c} bps: Sharpe (ann return / ann vol / gross)", *_fold_table(folds)]
            for k, r in p2["results"].items():
                md += _fold_rows(k, r[d], c, folds)
        md += ["", "Best setting per model: " + ", ".join(f"{m}: {k}" for m, k in p2["best_setting"].items())]
        md += _flag_lines(p2["results"])
    if (out / "phase3.json").exists():
        p3 = _load(ctx, "phase3")
        base = p3.get("baselines", base)
        md += ["", "## Phase 3: proposed ensemble", f"Members: {', '.join(p3['members'])}"]
        md += [f"- {r}" for r in p3["reasons"]]
        md += ["", *_summary_table(levels)]
        for d in DIRECTIONS:
            md += _summary_rows(f"ensemble ({d})", p3[d], levels, c)
        md += ["", *_fold_table(folds)]
        for d in DIRECTIONS:
            md += _fold_rows(f"ensemble ({d})", p3[d], c, folds)
        md += ["", f"Trials in registry: {p3['trial_count']} (cap {ctx.plan.trials.cap})."]
    if base is not None:
        md += _baseline_section(base, levels, c, folds)
    md += _inventory_section(ctx)
    return "\n".join(md) + "\n"


def _inventory_section(ctx: Context) -> list[str]:
    """Phases not run yet and every planned configuration's jobs, with the missing ones listed."""
    md = ["", "## Status: phases and jobs"]
    for n in (1, 2, 3):
        path = ctx.out / f"phase{n}.json"
        if not path.exists():
            md.append(f"- phase {n}: not run yet")
        elif json.loads(path.read_text(encoding="utf-8")).get("partial"):
            md.append(f"- phase {n}: partial (stopped or still running)")
    md += ["", "| configuration | jobs checkpointed | seeds with positions | missing jobs |", "|---|---|---|---|"]
    total = 0
    for r in job_inventory(ctx):
        miss = r["missing"]
        total += len(miss)
        shown = (", ".join(miss[:6]) + (f" ... (+{len(miss) - 6})" if len(miss) > 6 else "")) if miss else "none"
        md.append(
            f"| {r['key']} | {r['checkpointed']}/{r['expected']} | {r['seeds_with_positions']}/{r['seeds']} | {shown} |"
        )
    md += ["", f"Missing jobs in total: {total}."]
    return md
