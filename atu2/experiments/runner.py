"""Baseline experiment runner (FR-08, FR-15, FR-17; walk-forward model runs arrive in M5).

`run_baselines` backtests every strategy x direction x timing in the config, plus the
neighbouring settings (lookbacks scaled by `neighbour_scales`) used by the gate, on one
PriceFrame. `save_run` writes runs/<run_id>/ (config, results.json, one Parquet per series)
and logs every evaluated configuration in the registry. `evaluate_run` adds the placebo and
the gate for the main configurations and writes gate.json.

Keys: "<strategy>/<direction>/<timing>" for the main settings, with "@<scale>" appended
for neighbours (e.g. "tsmom/long_short/open_to_open@0.75").
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from atu2.backtest.baselines import BaselineName, BaselineSettings, Direction, baseline_weights, gross_exposure
from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest, with_flat_cost
from atu2.core.config import GateConfig, load_config
from atu2.core.hashing import hash_config
from atu2.core.metrics import sharpe_ratio
from atu2.core.types import GateResult, PriceFrame, ReturnSeries
from atu2.data.returns import Timing, forward_returns
from atu2.evaluation.bootstrap import block_bootstrap_ci
from atu2.evaluation.cost_sweep import cost_sweep
from atu2.evaluation.gate import evaluate_gate
from atu2.evaluation.placebo import placebo_pvalue, random_direction_pvalue
from atu2.experiments.registry import Registry, git_sha


@dataclass(frozen=True)
class EvaluationSettings:
    """Statistics settings: bootstrap block length (days) and sample counts; placebo shift in days."""

    bootstrap_block_days: int
    bootstrap_samples: int
    skill_random_draws: int
    sign_block_days: int
    placebo_runs: int
    placebo_bootstrap_samples: int


@dataclass(frozen=True)
class ExperimentConfig:
    """configs/backtest.yaml (one experiment; unknown keys are errors)."""

    name: str
    seed: int
    feed: str
    warm_up_days: int
    strategies: tuple[BaselineName, ...]
    directions: tuple[Direction, ...]
    timings: tuple[Timing, ...]
    main_timing: Timing
    neighbour_scales: tuple[float, ...]
    borrow_bps_per_year: float
    max_plausible_net_sharpe: float
    baselines: BaselineSettings
    evaluation: EvaluationSettings

    def validate(self) -> None:
        """The main timing must be one of the run timings."""
        if self.main_timing not in self.timings:
            raise ValueError("main_timing must be listed in timings")


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Loads and validates an experiment config."""
    return load_config(path, ExperimentConfig)


def series_key(strategy: str, direction: str, timing: str, scale: float = 1.0, *, uncapped: bool = False) -> str:
    """Key of one evaluated configuration ("/uncapped": without the portfolio gross cap)."""
    base = f"{strategy}/{direction}/{timing}" + ("/uncapped" if uncapped else "")
    return base if scale == 1.0 else f"{base}@{scale:g}"


def config_hash_for(cfg: ExperimentConfig, key: str, tickers: list[str]) -> str:
    """Trial identity: the experiment config, the configuration key and the asset list."""
    return hash_config({"experiment": asdict(cfg), "key": key, "tickers": tickers})


def run_baselines(cfg: ExperimentConfig, prices: PriceFrame, gate: GateConfig) -> dict[str, ReturnSeries]:
    """
    All configurations at the gate's central flat cost (other levels via the cost sweep), on
    identical dates: every series starts on the first date on which every configuration has a
    weight and ends on the last date with a known forward return under every timing.
    """
    costs = CostModel.flat(gate.central_cost_bps, cfg.borrow_bps_per_year)
    fwd = {t: forward_returns(prices, t) for t in cfg.timings}
    weights: dict[str, tuple[pd.DataFrame, Timing]] = {}
    for timing in cfg.timings:
        for strategy in cfg.strategies:
            for direction in cfg.directions:
                scales = (1.0, *cfg.neighbour_scales) if timing == cfg.main_timing else (1.0,)
                for scale in scales:
                    w = baseline_weights(strategy, prices, cfg.baselines, direction, scale)
                    weights[series_key(strategy, direction, timing, scale)] = (w, timing)
                if timing == cfg.main_timing:  # reported variant: no portfolio gross cap
                    w = baseline_weights(strategy, prices, cfg.baselines, direction, capped=False)
                    weights[series_key(strategy, direction, timing, uncapped=True)] = (w, timing)
    starts = [w.index[w.notna().any(axis=1).to_numpy()][0] for w, _ in weights.values() if w.notna().any().any()]
    ends = [f.index[f.notna().any(axis=1).to_numpy()][-1] for f in fwd.values()]
    if len(starts) < len(weights) or not ends:
        raise ValueError("run_baselines: some configuration never has a weight (history too short)")
    start, end = max(starts), min(ends)
    return {
        key: run_backtest(w.loc[start:end], fwd[timing].loc[start:end], costs, timing)
        for key, (w, timing) in weights.items()
    }


def _stats(cfg: ExperimentConfig, rs: ReturnSeries, gate: GateConfig) -> dict[str, Any]:
    e = cfg.evaluation
    central = with_flat_cost(rs, gate.central_cost_bps, cfg.borrow_bps_per_year)
    lo, hi, p_le0 = block_bootstrap_ci(
        central.net.to_numpy(), kind="sharpe", block=e.bootstrap_block_days, n_boot=e.bootstrap_samples, seed=cfg.seed
    )
    skill = random_direction_pvalue(
        (rs.weights * rs.asset_returns.fillna(0.0)).to_numpy(),
        n_random=e.skill_random_draws,
        block_days=e.sign_block_days,
        seed=cfg.seed,
    )
    sweep = cost_sweep(rs, gate.reported_cost_levels_bps, cfg.borrow_bps_per_year)
    no_borrow = with_flat_cost(rs, gate.central_cost_bps, 0.0)
    gross = gross_exposure(rs.weights)
    return {
        "sweep": {f"{k:g}": v for k, v in sweep.to_dict(orient="index").items()},
        "net_sharpe_at_central_without_borrow": sharpe_ratio(no_borrow.net.to_numpy()),
        "borrow_cost_per_year": float(rs.borrow_cost.mean() * 252) if cfg.borrow_bps_per_year else 0.0,
        "gross_exposure": {
            "mean": float(gross.mean()),
            "p95": float(gross.quantile(0.95)),
            "max": float(gross.max()),
        },
        "bootstrap_sharpe_ci_at_central": [lo, hi],
        "bootstrap_share_sharpe_le_0": p_le0,
        "direction_skill_p_value": skill,
        "first_date": str(rs.gross.index[0].date()),
        "last_date": str(rs.gross.index[-1].date()),
    }


def save_run(
    cfg: ExperimentConfig,
    prices: PriceFrame,
    series: dict[str, ReturnSeries],
    gate: GateConfig,
    *,
    run_id: str,
    runs_dir: Path,
    registry: Registry,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Writes runs/<run_id>/ and logs every configuration in the registry; returns the folder."""
    folder = runs_dir / run_id
    folder.mkdir(parents=True, exist_ok=True)
    plain = json.loads(json.dumps(asdict(cfg)))  # tuples -> lists for YAML
    (folder / "config.yaml").write_text(yaml.safe_dump(plain, sort_keys=False), encoding="utf-8")
    tickers = prices.tickers
    sha = git_sha()
    results: dict[str, Any] = {}
    for key, rs in series.items():
        stats = _stats(cfg, rs, gate)
        results[key] = stats
        name = key.replace("/", "__").replace("@", "_at_")
        pd.DataFrame(
            {"gross": rs.gross, "trading_cost": rs.trading_cost, "borrow_cost": rs.borrow_cost, "turnover": rs.turnover}
        ).to_parquet(folder / f"{name}.series.parquet")
        rs.weights.to_parquet(folder / f"{name}.weights.parquet")
        rs.asset_returns.to_parquet(folder / f"{name}.returns.parquet")
        registry.record(
            run_id=run_id,
            config_hash=config_hash_for(cfg, key, tickers),
            data_hash=prices.data_hash,
            seed=cfg.seed,
            status="ok",
            metrics={"net_sharpe_at_central": stats["sweep"][f"{gate.central_cost_bps:g}"]["sharpe"]},
            details={"key": key, "experiment": cfg.name},
            sha=sha,
        )
    payload = {
        "run_id": run_id,
        "experiment": cfg.name,
        "data_hash": prices.data_hash,
        "tickers": tickers,
        "first_price_date": str(prices.dates[0].date()),
        "last_price_date": str(prices.dates[-1].date()),
        "central_cost_bps": gate.central_cost_bps,
        "cost_levels_bps": list(gate.reported_cost_levels_bps),
        "trial_count": registry.trial_count(),
        "results": results,
        **(extra or {}),
    }
    (folder / "results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return folder


def load_series(folder: Path, key: str, timing: str) -> ReturnSeries:
    """Rebuilds a saved ReturnSeries."""
    name = key.replace("/", "__").replace("@", "_at_")
    s = pd.read_parquet(folder / f"{name}.series.parquet")
    w = pd.read_parquet(folder / f"{name}.weights.parquet")
    r = pd.read_parquet(folder / f"{name}.returns.parquet")
    cost = s["trading_cost"] + s["borrow_cost"]
    return ReturnSeries(
        s["gross"], s["trading_cost"], s["borrow_cost"], cost, s["gross"] - cost, s["turnover"], w, r, timing
    )


def main_keys(cfg: ExperimentConfig) -> list[str]:
    """Configurations judged by the gate: every strategy and direction at the main timing, scale 1."""
    return [series_key(s, d, cfg.main_timing) for s in cfg.strategies for d in cfg.directions]


def gate_for_series(
    cfg: ExperimentConfig,
    rs: ReturnSeries,
    neighbours: list[ReturnSeries],
    gate: GateConfig,
    *,
    gate_hash: str,
    n_trials: int,
) -> GateResult:
    """Placebo, neighbour Sharpes and the gate verdict for one configuration."""
    e = cfg.evaluation
    placebo = placebo_pvalue(
        rs.weights,
        rs.asset_returns,
        n_placebo=e.placebo_runs,
        block_days=e.sign_block_days,
        n_boot=e.placebo_bootstrap_samples,
        seed=cfg.seed,
    )
    nb_sharpes = [
        sharpe_ratio(with_flat_cost(nb, gate.central_cost_bps, cfg.borrow_bps_per_year).net.to_numpy())
        for nb in neighbours
    ]
    return evaluate_gate(
        rs,
        gate,
        gate_hash,
        n_trials=n_trials,
        placebo_p=placebo,
        neighbour_net_sharpes=nb_sharpes,
        borrow_bps_per_year=cfg.borrow_bps_per_year,
    )


def evaluate_run(
    folder: Path, cfg: ExperimentConfig, gate: GateConfig, gate_hash: str, registry: Registry
) -> dict[str, Any]:
    """Placebo and gate for every main configuration; writes and returns gate.json content."""
    n_trials = max(1, registry.trial_count())
    out: dict[str, Any] = {"gate_hash": gate_hash, "trial_count": n_trials, "gates": {}}
    for key in main_keys(cfg):
        rs = load_series(folder, key, cfg.main_timing)
        neighbours = [load_series(folder, f"{key}@{scale:g}", cfg.main_timing) for scale in cfg.neighbour_scales]
        result = gate_for_series(cfg, rs, neighbours, gate, gate_hash=gate_hash, n_trials=n_trials)
        out["gates"][key] = {
            "verdict": result.verdict,
            "checks": [asdict(c) for c in result.checks],
            "reasons": result.reasons,
        }
    (folder / "gate.json").write_text(json.dumps(out, indent=2, default=_json_float), encoding="utf-8")
    return out


def _json_float(x: Any) -> Any:
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)
