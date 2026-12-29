"""Command line entry point (FR-22). Commands arrive milestone by milestone; M1 adds `data`.

    atu2 data download        download/update the cache, validate, cross-check (needs keys)
    atu2 data validate        validate every cached ticker (no network)
    atu2 data report          paste-back summary: counts, date ranges, hashes, findings (no network)
    atu2 data universe-check  apply the universe rule; uses cached data when present (no network)
    atu2 data spreads         cost-tier calibration table: quoted half-spreads, tiers, borrow flags (needs keys)
    atu2 backtest             baselines on development data (bars before the holdout), cost sweep, registry
    atu2 evaluate --run ID    placebo and gate PASS/FAIL for a saved run
    atu2 report --run ID      one-page report (Markdown + HTML); --compare ID checks two runs are identical
    atu2 kronos-cache         frozen Kronos-small embeddings and forecasts on development data (ADR 0019)
    atu2 train --phase N      pre-registered M5a phase N on the validation folds (docs/experiment_plan.md)
    atu2 export-dev-bundle    development-only data, Kronos cache, frozen configs and code for cloud runs (ADR 0021)
    atu2 export-completed-jobs  finished M5a jobs, so cloud runs skip them
    atu2 cloud-train          train the missing jobs of some configurations within a time budget (no registry)
    atu2 merge-cloud-results  verify cloud outputs (hashes, duplicates, trial cap); --apply merges them
    atu2 cloud-drift          one job retrained elsewhere against the local result
    atu2 cost-sensitivity --run ID  tiered costs (only once the owner approves configs/cost_tiers.yaml)
    atu2 evaluate --final     M5b: the one holdout evaluation (needs the owner's holdout_unlock.txt)
    atu2 paper run            one paper-bot cycle after the close (dry run unless --send; paper endpoint only)
    atu2 paper kill           engage the kill switch (the next run flattens; only the owner restarts)
    atu2 final-report         the M8 final report from whatever results exist

Keys are read from the environment only (APCA_API_KEY_ID / APCA_API_SECRET_KEY, or the
aliases ALPACA_API_KEY / ALPACA_API_SECRET). Nothing printed or logged contains a key.
Exit codes: 0 ok, 1 data problems found, 2 setup error (config, keys, empty cache),
3 implausible net Sharpe (treated as a bug), 4 trial cap reached, 5 paper run finished with alerts.
"""

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from atu2.backtest.cost_tiers import CostTiersNotApprovedError, draft_from_table, load_cost_tiers, write_draft
from atu2.backtest.engine import with_flat_cost
from atu2.core import paths
from atu2.core.calendars import trading_days
from atu2.core.config import GateConfig, gate_hash, load_gate
from atu2.core.credentials import AlpacaCredentials, alpaca_credentials
from atu2.core.errors import (
    ATUError,
    ConfigError,
    ConflictingCredentialError,
    DataError,
    MissingSecretError,
    SourceUnavailableError,
)
from atu2.core.logging import configure_logging, get_logger, new_run_id
from atu2.core.plan import load_plan, plan_hash
from atu2.core.protocol import Protocol, load_protocol, protocol_hash
from atu2.core.types import PriceFrame
from atu2.data.alpaca_client import AlpacaDailyClient, last_complete_session
from atu2.data.cache import BarCache, update_ticker
from atu2.data.cross_check import DailyPriceSource, StooqSource, cross_check
from atu2.data.settings import DataConfig, load_data_config, load_universe
from atu2.data.spreads import AlpacaQuoteClient, calibration_table, sample_windows, tier_summary
from atu2.data.universe import apply_rule, build_price_frame, missing_asset_classes
from atu2.data.validators import findings
from atu2.datasets.holdout_guard import HoldoutGuard
from atu2.datasets.loader import load_development, load_final
from atu2.evaluation.cost_sensitivity import render_sensitivity, sensitivity
from atu2.evaluation.report import markdown_page, render
from atu2.execution.kill_switch import KillSwitch
from atu2.experiments import cloud, m5a, m5b
from atu2.experiments.final_report import render_final
from atu2.experiments.inference import FrozenEnsembleSource, frozen_members, kronos_shadow_sources
from atu2.experiments.registry import Registry, git_sha
from atu2.experiments.runner import (
    ExperimentConfig,
    evaluate_run,
    load_experiment,
    load_series,
    main_keys,
    run_baselines,
    save_run,
    series_key,
)
from atu2.models.kronos import CONTAMINATION_LABEL, compute_kronos_outputs, load_kronos
from atu2.paper.broker_adapter import AlpacaPaperBroker, Broker, OfflineBroker, requests_http
from atu2.paper.scheduler import DayInputs, load_state, run_day
from atu2.paper.settings import load_paper_config
from atu2.paper.signals import SignalSource, TrendFallback

DEFAULT_DATA_CONFIG = "configs/data.yaml"
DEFAULT_UNIVERSE = "configs/universe.yaml"
PROBE_TICKER = "SPY"
SOURCE_UNAVAILABLE = "source unavailable"
DEFAULT_EXPERIMENT = "configs/backtest.yaml"
DEFAULT_GATE = "configs/gate.yaml"
DEFAULT_GATE_RECORD = "configs/gate.sha256"
DEFAULT_PROTOCOL = "configs/protocol.yaml"
DEFAULT_PROTOCOL_RECORD = "configs/protocol.sha256"
DEFAULT_PLAN = "configs/experiment_plan.yaml"
DEFAULT_PLAN_RECORD = "configs/experiment_plan.sha256"
EXIT_IMPLAUSIBLE = 3
EXIT_TRIAL_CAP = 4
EXIT_PAPER_ALERTS = 5

log = get_logger("cli")


# ----------------------------------------------------------------- factories (replaced in tests)
def make_client(cfg: DataConfig, creds: AlpacaCredentials) -> AlpacaDailyClient:
    """Alpaca client built from configs/data.yaml."""
    d = cfg.download
    return AlpacaDailyClient(
        credentials=creds,
        feed=d.feed,
        allow_iex_fallback=d.allow_iex_fallback,
        chunk_years=d.chunk_years,
        pause_seconds=d.pause_seconds,
        max_retries=d.max_retries,
        settle_time=d.settle_time,
    )


def make_second_source(cfg: DataConfig) -> DailyPriceSource:
    """Second price source named in configs/data.yaml."""
    return StooqSource()


def make_quote_client(cfg: DataConfig, creds: AlpacaCredentials) -> AlpacaQuoteClient:
    """Quote and asset-flag client for the cost-tier calibration."""
    d = cfg.download
    return AlpacaQuoteClient(
        credentials=creds, settings=cfg.spreads, feed=d.feed, pause_seconds=d.pause_seconds, max_retries=d.max_retries
    )


# ----------------------------------------------------------------- helpers
def with_env_paths(cfg: DataConfig) -> DataConfig:
    """The data config with ATU2_DATA_DIR (when set) as the cache root (atu2.core.paths)."""
    root = paths.data_dir(cfg.download.data_dir)
    if root == cfg.download.data_dir:
        return cfg
    return dataclasses.replace(cfg, download=dataclasses.replace(cfg.download, data_dir=root))


def _out(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def _write_report(cfg: DataConfig, name: str, payload: dict[str, Any]) -> Path:
    folder = Path(cfg.download.data_dir) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _cache_for(cfg: DataConfig, feed: str | None) -> BarCache:
    f = feed or cfg.download.feed
    return BarCache(Path(cfg.download.data_dir) / "raw" / f, f)


def _validate_cache(cfg: DataConfig, cache: BarCache, tickers: Sequence[str]) -> tuple[list[dict[str, str]], int]:
    rows: list[dict[str, str]] = []
    n_err = 0
    for t in tickers:
        bars = cache.read(t)
        if bars is None:
            rows.append({"ticker": t, "check": "cache", "severity": "error", "message": "not in cache"})
            n_err += 1
            continue
        for f in findings(t, bars, cfg.validation):
            rows.append(f.as_dict())
            n_err += f.severity == "error"
    return rows, n_err


def _cross_check_row(
    row: dict[str, Any], bars: pd.DataFrame, source: DailyPriceSource | None, cfg: DataConfig, source_down: str | None
) -> str | None:
    """
    Fills row["cross_check_status"] (ok / FAIL / source unavailable / skipped) and returns the
    reason the source is down, if it is. A down source is asked once, not once per ticker (ADR 0009).
    """
    t = row["ticker"]
    if source is None:
        row["cross_check_status"] = "skipped"
    elif source_down is not None:
        row["cross_check_status"] = f"{SOURCE_UNAVAILABLE} (not asked again)"
    else:
        try:
            row["cross_check"] = cross_check(t, bars, source, cfg.cross_check).as_dict()
            row["cross_check_status"] = "ok"
        except SourceUnavailableError as e:
            row["cross_check_status"] = f"{SOURCE_UNAVAILABLE}: {e}"
            return str(e)
        except DataError as e:
            row["cross_check_status"] = f"FAIL: {e}"
    return source_down


# ----------------------------------------------------------------- commands
def cmd_download(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Downloads or updates every ticker, then validates and cross-checks it."""
    universe = load_universe(args.universe)
    tickers = args.tickers or universe.tickers
    try:
        creds = alpaca_credentials()
    except (MissingSecretError, ConflictingCredentialError) as e:
        _out(f"ERROR: {e}")
        return 2
    client = make_client(cfg, creds)
    # resolve the feed with one small request, so the cache folder matches the feed actually served
    now = client.clock()
    end = last_complete_session(now, cfg.download.settle_time)
    client.fetch(PROBE_TICKER, end - pd.Timedelta(days=14), end)
    if client.feed != cfg.download.feed:
        _out(f"NOTE: feed '{cfg.download.feed}' is not available on this account; using '{client.feed}'.")
    cache = _cache_for(cfg, client.feed)
    source = make_second_source(cfg) if cfg.cross_check.enabled and not args.no_cross_check else None

    source_down: str | None = None  # first "source unavailable" reason; the source is not asked again
    results: list[dict[str, Any]] = []
    _out(f"{'ticker':<7}{'action':<12}{'rows':>6}{'new':>6}  {'first':<11}{'last':<11}{'validation':<11}cross-check")
    for t in tickers:
        row: dict[str, Any] = {"ticker": t}
        try:
            r = update_ticker(
                client,
                cache,
                t,
                start=cfg.download.start,
                overlap_days=cfg.download.overlap_days,
                tolerance=cfg.download.rewrite_tolerance,
                now=now,
            )
            row.update(r.__dict__)
            bars = cache.read(t)
            assert bars is not None
            found = findings(t, bars, cfg.validation)
            errs = [f.message for f in found if f.severity == "error"]
            row["validation"] = "FAIL" if errs else "ok"
            row["findings"] = [f.as_dict() for f in found]
            source_down = _cross_check_row(row, bars, source, cfg, source_down)
        except ATUError as e:
            row.update({"action": "error", "validation": "FAIL", "error": str(e), "cross_check_status": "-"})
        results.append(row)
        _out(
            f"{t:<7}{row.get('action', ''):<12}{row.get('rows', 0):>6}{row.get('new_rows', 0):>6}  "
            f"{row.get('first') or '-':<11}{row.get('last') or '-':<11}{row['validation']:<11}"
            f"{str(row['cross_check_status'])[:60]}"
        )
        if "error" in row:
            _out(f"       {row['error'][:200]}")
    failed = [
        r["ticker"] for r in results if r["validation"] != "ok" or str(r["cross_check_status"]).startswith("FAIL")
    ]
    # an unreachable second source says nothing about the data: reported, not counted as a failure
    unavailable = [r["ticker"] for r in results if str(r["cross_check_status"]).startswith(SOURCE_UNAVAILABLE)]
    report = _write_report(
        cfg,
        f"download_{new_run_id()}",
        {
            "feed": client.feed,
            "requests": client.requests_made,
            "tickers": results,
            "failed": failed,
            "cross_check_unavailable": unavailable,
        },
    )
    _out(
        f"\nfeed {client.feed}, {client.requests_made} requests, {len(tickers) - len(failed)}/{len(tickers)} ok; "
        f"report: {report}"
    )
    if unavailable and source is not None:
        _out(
            f"NOTE: cross-check {SOURCE_UNAVAILABLE} ({source.name}: {source_down}); "
            f"{len(unavailable)} ticker(s) not cross-checked, not counted as failures (ADR 0009)"
        )
    if failed:
        _out(f"PROBLEMS: {', '.join(failed)} (run 'atu2 data validate' for details)")
    return 1 if failed else 0


def cmd_validate(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Validates every cached ticker without any network access."""
    cache = _cache_for(cfg, args.feed)
    tickers = args.tickers or cache.tickers()
    if not tickers:
        _out(f"ERROR: cache {cache.root} is empty; run 'atu2 data download' first")
        return 2
    rows, n_err = _validate_cache(cfg, cache, tickers)
    for r in rows:
        _out(f"{r['severity'].upper():<8}{r['ticker']:<7}{r['check']:<15}{r['message']}")
    path = _write_report(cfg, "validation", {"feed": cache.feed, "findings": rows, "errors": n_err})
    _out(f"\n{len(tickers)} tickers, {n_err} error(s), {len(rows) - n_err} warning(s); report: {path}")
    return 1 if n_err else 0


def cmd_report(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Prints the summary to paste back: counts, date ranges, hashes, findings. Never keys."""
    universe = load_universe(args.universe)
    cache = _cache_for(cfg, args.feed)
    manifest = cache.manifest()
    if not manifest:
        _out(f"ERROR: cache {cache.root} is empty; run 'atu2 data download' first")
        return 2
    rows, n_err = _validate_cache(cfg, cache, sorted(manifest))
    bars = {t: b for t in sorted(manifest) if (b := cache.read(t)) is not None}
    frame = build_price_frame(bars, universe.rule.warm_up_days)
    _out("=== ATU 2 data report (paste this back; it contains no keys) ===")
    _out(
        f"feed: {cache.feed}   tickers cached: {len(manifest)}/{len(universe.tickers)}   "
        f"calendar days: {len(frame.dates)} ({frame.dates[0].date()} -> {frame.dates[-1].date()})"
    )
    _out(f"price frame data_hash: {frame.data_hash[:16]}")
    _out(f"{'ticker':<7}{'rows':>6}  {'first':<11}{'last':<11}{'data_hash':<18}")
    for t in sorted(manifest):
        m = manifest[t]
        _out(f"{t:<7}{m['rows']:>6}  {m['first']:<11}{m['last']:<11}{m['data_hash'][:16]:<18}")
    missing = sorted(set(universe.tickers) - set(manifest))
    _out(f"not cached: {', '.join(missing) if missing else 'none'}")
    _out(f"validation: {n_err} error(s), {len(rows) - n_err} warning(s)")
    for r in rows:
        _out(f"  {r['severity']:<8}{r['ticker']:<7}{r['check']:<15}{r['message'][:150]}")
    return 1 if n_err else 0


def cmd_universe_check(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Applies the written universe rule and proposes the final list."""
    universe = load_universe(args.universe)
    cache = _cache_for(cfg, args.feed)
    cached = {t: b for t in cache.tickers() if (b := cache.read(t)) is not None} or None
    results = apply_rule(universe, cached)
    rule = universe.rule
    _out(
        f"universe status: {universe.status}; rule as of {rule.as_of}: fund history >= {rule.min_history_years:.0f}y, "
        f"median dollar volume >= ${rule.min_median_dollar_volume / 1e6:.0f}M"
        + ("" if cached else "  (no cached data: volume not checked yet)")
    )
    _out(f"{'ticker':<7}{'class':<13}{'fund_y':>7}{'data_y':>8}{'med$vol':>10}  result")
    for r in results:
        dy = f"{r.data_history_years:.1f}" if r.data_history_years is not None else "-"
        mv = f"{r.median_dollar_volume / 1e6:.0f}M" if r.median_dollar_volume is not None else "-"
        _out(
            f"{r.ticker:<7}{r.asset_class:<13}{r.fund_history_years:>7.1f}{dy:>8}{mv:>10}  "
            f"{'eligible' if r.eligible else 'EXCLUDED: ' + '; '.join(r.reasons)}"
        )
    eligible = [r.ticker for r in results if r.eligible]
    gaps = missing_asset_classes(universe, results)
    _out(f"\nproposed universe ({len(eligible)}): {' '.join(eligible)}")
    if gaps:
        _out(f"WARNING: no eligible asset left in required classes: {', '.join(gaps)}")
    if universe.status != "confirmed":
        _out("Status is 'proposed': confirm the list before any backtest (ADR 0005).")
    return 1 if gaps else 0


def cmd_spreads(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Cost-tier calibration table (ADR 0012). Prints and saves it; applies nothing."""
    protocol = load_protocol(args.protocol, args.protocol_record)
    tiers = protocol.costs.tiered_sensitivity
    tickers = args.tickers or load_universe(args.universe).tickers
    try:
        creds = alpaca_credentials()
    except (MissingSecretError, ConflictingCredentialError) as e:
        _out(f"ERROR: {e}")
        return 2
    client = make_quote_client(cfg, creds)
    cache = _cache_for(cfg, args.feed)
    last = last_complete_session(None, cfg.download.settle_time)
    days = trading_days(last - pd.Timedelta(days=int(tiers.calibration_window_sessions * 1.6) + 10), last)
    window = days[-tiers.calibration_window_sessions :]
    since = pd.Timestamp(window[0])
    dollar_volume = {}
    for t in tickers:
        dv = cache.read_dollar_volume(t, since)
        if dv is None or len(dv) == 0:
            _out(f"ERROR: {t}: no cached bars since {since.date()}; run 'atu2 data download' first")
            return 2
        dollar_volume[t] = float(dv.median())
    windows = sample_windows(last, tiers.calibration_window_sessions, cfg.spreads)
    _out(
        f"calibration window: {since.date()} -> {last.date()} ({len(window)} sessions); "
        f"{len(windows)} quote windows per ticker; {len(tickers)} tickers"
    )
    spreads, borrow = {}, {}
    for i, t in enumerate(tickers, 1):
        spreads[t] = client.half_spreads(t, windows)
        borrow[t] = client.borrow_flags(t)
        _out(f"  [{i}/{len(tickers)}] {t}: {len(spreads[t])} quotes")
    table = calibration_table(pd.Series(dollar_volume), spreads, borrow, tiers.tier_bps)
    summary = tier_summary(table)
    _out("\n=== ATU 2 cost-tier calibration (paste this back; it contains no keys) ===")
    _out(f"{'ticker':<7}{'med$vol':>10}{'tier':>5}{'bps':>5}{'med_hs':>8}{'p90_hs':>8}{'quotes':>8}  borrow")
    for t, r in table.iterrows():
        flag = "HARD TO BORROW?" if r["hard_to_borrow_flag"] else "ok"
        _out(
            f"{t!s:<7}{r['median_dollar_volume'] / 1e6:>9.0f}M{r['tier']:>5}{r['tier_bps']:>5g}"
            f"{r['median_half_spread_bps']:>8.2f}{r['p90_half_spread_bps']:>8.2f}{r['quotes']:>8}  "
            f"{flag} (shortable={r['shortable']}, easy_to_borrow={r['easy_to_borrow']})"
        )
    _out("\ntier  members  tier_bps  median_hs  max_hs  bps>=median")
    for tier, r in summary.iterrows():
        _out(
            f"{tier!s:<6}{r['members']:>7}{r['tier_bps']:>10g}{r['median_half_spread_bps']:>11.2f}"
            f"{r['max_half_spread_bps']:>8.2f}  {bool(r['tier_bps_covers_median'])}"
        )
    rid = new_run_id()
    report = _write_report(
        cfg,
        f"spreads_{rid}",
        {
            "window": [str(since.date()), str(last.date())],
            "requests": client.requests_made,
            "table": table.reset_index().to_dict(orient="records"),
            "tiers": summary.reset_index().to_dict(orient="records"),
        },
    )
    _out(f"\nreport: {report}")
    borrow_bps = load_experiment(DEFAULT_EXPERIMENT).borrow_bps_per_year
    draft = write_draft(
        Path(cfg.download.data_dir) / "reports" / f"cost_tiers_draft_{rid}.yaml",
        draft_from_table(table, tiers.tier_bps, borrow_bps, str(report)),
    )
    _out(f"draft tier table (approved: false): {draft}")
    _out(f"NOT APPLIED: tiered costs are used only after the owner approves this table into {tiers.approval_file}.")
    return 0


def cmd_cost_sensitivity(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Tiered cost sensitivity of a saved run (ADR 0012); refuses until configs/cost_tiers.yaml is approved."""
    gate, _, protocol = _frozen(args)
    t = protocol.costs.tiered_sensitivity
    try:
        tiers = load_cost_tiers(args.tiers or t.approval_file, t.tier_bps)
    except CostTiersNotApprovedError as e:
        _out(f"STOP: {e}")
        return 1
    folder = Path(args.runs_dir) / args.run
    exp = load_experiment(folder / "config.yaml")
    series = {k: load_series(folder, k, exp.main_timing) for k in main_keys(exp)}
    r = sensitivity(series, tiers, gate.reported_cost_levels_bps, gate.central_cost_bps)
    md = render_sensitivity(r, gate.central_cost_bps)
    (folder / "cost_sensitivity.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "cost_sensitivity.md").write_text(md, encoding="utf-8")
    _out(md)
    _out(
        f"written: {folder / 'cost_sensitivity.md'} "
        f"(a sensitivity: the gate stays at a flat {gate.central_cost_bps:g} bps)"
    )
    return 0


def _frozen(args: argparse.Namespace) -> tuple[GateConfig, str, Protocol]:
    gate = load_gate(args.gate, args.gate_record)
    protocol = load_protocol(args.protocol, args.protocol_record)
    if protocol.costs.gate_flat_bps != gate.central_cost_bps:
        raise ConfigError("protocol.costs.gate_flat_bps differs from gate.central_cost_bps")
    return gate, gate_hash(args.gate), protocol


def _sweep_line(key: str, sweep: dict[str, dict[str, float]], levels: Sequence[float], central_bps: float) -> str:
    cells = "".join(f"{sweep[f'{b:g}']['sharpe']:>8.2f}" for b in levels)
    central = sweep[f"{central_bps:g}"]
    return f"{key:<42}{cells}{central['turnover']:>9.3f}{central['breakeven_bps']:>10.1f}"


def _print_tables(exp: ExperimentConfig, results: dict[str, Any], gate: GateConfig) -> None:
    """Cost sweep (main, uncapped variant, other timings) with borrow and exposure columns."""
    levels = list(gate.reported_cost_levels_bps)
    c = gate.central_cost_bps
    ck = f"{c:g}"
    head = f"{'net Sharpe by one-way cost (bps)':<42}" + "".join(f"{b:>8g}" for b in levels)
    _out(f"{head}{'turn/day':>9}{'BE bps':>10}{'noBorrow':>9}  gross mean/p95/max")

    def line(key: str) -> str:
        r = results[key]
        g = r["gross_exposure"]
        return (
            _sweep_line(key, r["sweep"], levels, c)
            + f"{r['net_sharpe_at_central_without_borrow']:>9.2f}"
            + f"  {g['mean']:.2f}/{g['p95']:.2f}/{g['max']:.2f}"
        )

    for key in main_keys(exp):
        _out(line(key))
    cap = exp.baselines.max_gross_exposure
    _out(f"-- without the {cap:g}x gross cap (variant; shift = capped minus uncapped at {ck} bps)")
    for st in exp.strategies:
        for d in exp.directions:
            k, m = series_key(st, d, exp.main_timing, uncapped=True), series_key(st, d, exp.main_timing)
            _out(line(k) + f"   shift {results[m]['sweep'][ck]['sharpe'] - results[k]['sweep'][ck]['sharpe']:+.2f}")
    for timing in (t for t in exp.timings if t != exp.main_timing):
        _out(f"-- {timing} (reference only; shift = main minus this, at {ck} bps)")
        for st in exp.strategies:
            for d in exp.directions:
                k, m = series_key(st, d, timing), series_key(st, d, exp.main_timing)
                _out(line(k) + f"   shift {results[m]['sweep'][ck]['sharpe'] - results[k]['sweep'][ck]['sharpe']:+.2f}")
    _out(
        f"(flat one-way bps; short borrow {exp.borrow_bps_per_year:g} bps/yr on short notional; "
        "noBorrow = net Sharpe at the central cost without borrow)"
    )


def cmd_backtest(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Baselines on development data, cost sweep, run folder and registry entries."""
    exp = load_experiment(args.config)
    gate, ghash, protocol = _frozen(args)
    if exp.main_timing != protocol.execution.returns or protocol.direction.main not in exp.directions:
        raise ConfigError("experiment config disagrees with configs/protocol.yaml (timing or main direction)")
    guard = HoldoutGuard.from_protocol(protocol.holdout)
    cache = BarCache(Path(args.data_dir or cfg.download.data_dir) / "raw" / exp.feed, exp.feed)
    tickers = args.tickers or (cache.tickers() if args.all_cached else None)
    if not tickers:
        universe = load_universe(args.universe, args.universe_record)
        if universe.status != "confirmed":
            _out("ERROR: the universe is not confirmed: pass --tickers or --all-cached")
            return 2
        tickers = list(universe.confirmed)
    try:
        dev = load_development(cache, tickers, guard, cfg.validation, exp.warm_up_days)
    except DataError as e:
        _out(f"STOP: {e}")
        return 1
    prices = dev.prices
    _out(
        f"development data: {prices.dates[0].date()} -> {prices.dates[-1].date()} ({len(prices.dates)} sessions, "
        f"{len(prices.tickers)} assets); holdout from {guard.start.date()} is not loaded"
    )
    series = run_baselines(exp, prices, gate)
    registry = Registry(Path(args.runs_dir) / "registry.jsonl")
    run_id = new_run_id()
    folder = save_run(
        exp,
        prices,
        series,
        gate,
        run_id=run_id,
        runs_dir=Path(args.runs_dir),
        registry=registry,
        extra={
            "holdout_start": protocol.holdout.start,
            "gate_hash": ghash,
            "protocol_hash": protocol_hash(args.protocol),
            "synthetic": bool(args.synthetic),
        },
    )
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))["results"]
    first_key = next(iter(results))
    _out(
        f"\nrun {run_id}: {results[first_key]['first_date']} -> {results[first_key]['last_date']}; "
        f"trials in registry: {registry.trial_count()}"
    )
    _print_tables(exp, results, gate)
    _out(f"\nrun folder: {folder}\nnext: atu2 evaluate --run {run_id} --runs-dir {args.runs_dir}")
    central = f"{gate.central_cost_bps:g}"
    implausible = [k for k in main_keys(exp) if results[k]["sweep"][central]["sharpe"] > exp.max_plausible_net_sharpe]
    if implausible and not args.synthetic:
        _out(
            f"STOP: net Sharpe above {exp.max_plausible_net_sharpe:g} at {central} bps on real data for "
            f"{', '.join(implausible)}: treat as a bug until explained"
        )
        return EXIT_IMPLAUSIBLE
    return 0


def cmd_evaluate(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Placebo and gate for a saved run; writes gate.json. With --final: the one holdout evaluation (M5b)."""
    if args.final:
        return cmd_evaluate_final(args, cfg)
    if not args.run:
        _out("ERROR: pass --run ID (or --final for the holdout evaluation)")
        return 2
    folder = Path(args.runs_dir) / args.run
    exp = load_experiment(folder / "config.yaml")
    gate, ghash, _ = _frozen(args)
    out = evaluate_run(folder, exp, gate, ghash, Registry(Path(args.runs_dir) / "registry.jsonl"))
    _out(f"gate hash {ghash}; deflated Sharpe uses {out['trial_count']} trial(s)")
    for key, g in out["gates"].items():
        _out(f"{key:<42}{g['verdict']}")
        for c in g["checks"]:
            _out(f"    {'ok  ' if c['passed'] else 'FAIL'} {c['reason']}")
    return 0


def cmd_evaluate_final(args: argparse.Namespace, cfg: DataConfig) -> int:
    """
    M5b: the single holdout evaluation (atu2/experiments/m5b.py). Raises HoldoutAccessError before any
    data is read unless the owner's unlock file exists in --repo. Trains nothing.
    """
    gate, ghash, protocol = _frozen(args)
    guard = HoldoutGuard.open_for_final(protocol.holdout, args.repo)  # raises without holdout_unlock.txt
    exp = load_experiment(args.config)
    cache = BarCache(Path(args.data_dir or cfg.download.data_dir) / "raw" / exp.feed, exp.feed)
    tickers = _tickers(args, cache)
    if tickers is None:
        return 1
    try:
        final = load_final(cache, tickers, guard, cfg.validation, exp.warm_up_days)
    except DataError as e:
        _out(f"STOP: {e}")
        return 1
    ctx = dataclasses.replace(_m5a_context(args, final.prices), guard=guard, allow_training=False)
    try:
        r = m5b.evaluate_holdout(ctx, gate, ghash, exp.evaluation, exp.seed)
    except (m5a.MissingJobsError, m5b.AlreadyEvaluatedError, ConfigError) as e:
        _out(f"STOP: {e}")
        return 1
    except m5a.LeakageError as e:
        _out(f"STOP: {e}")
        return EXIT_IMPLAUSIBLE
    _out(f"M5b {r['name']}: {r['verdict']} on {r['main_direction']} ({r['sessions']} holdout sessions)")
    for d in m5a.DIRECTIONS:
        for c in r[d]["gate"]["checks"]:
            _out(f"  {d:<11}{'ok  ' if c['passed'] else 'FAIL'} {c['reason']}")
    _out(f"written: {ctx.out.parent / 'm5b'} (holdout.json, report.md, report.html)")
    return 0


def _tickers(args: argparse.Namespace, cache: BarCache) -> list[str] | None:
    """--tickers, every cached ticker (--all-cached) or the confirmed universe; None if unconfirmed."""
    tickers = args.tickers or (cache.tickers() if args.all_cached else None)
    if tickers:
        return list(tickers)
    universe = load_universe(args.universe, args.universe_record)
    if universe.status != "confirmed":
        _out("ERROR: the universe is not confirmed: pass --tickers or --all-cached")
        return None
    return list(universe.confirmed)


def cmd_paper_run(args: argparse.Namespace, cfg: DataConfig) -> int:
    """
    One paper-bot cycle (atu2/paper/scheduler.py). Dry run (no network) unless --send, which uses
    Alpaca's paper endpoint only. Paper dates are after the holdout start, so it needs the M5b
    result and the owner's unlock file; the frozen ensemble trades only if Gate B passed,
    otherwise only the FALLBACK signal may run.
    """
    _, _, protocol = _frozen(args)
    guard = HoldoutGuard.open_for_final(protocol.holdout, args.repo)
    pcfg = load_paper_config(args.paper_config)
    holdout = Path(args.runs_dir) / "m5b" / "holdout.json"
    if not holdout.exists():
        _out(f"STOP: paper trading starts after the M5b holdout evaluation ({holdout} is missing)")
        return 1
    signal_name = args.signal or pcfg.signal
    verdict = json.loads(holdout.read_text(encoding="utf-8"))["verdict"]
    if signal_name == "ensemble" and verdict != "PASS":
        _out(f"STOP: Gate B is {verdict}: the ensemble is not paper traded; only --signal fallback (FALLBACK) may run")
        return 1
    exp = load_experiment(args.config)
    cache = BarCache(Path(args.data_dir or cfg.download.data_dir) / "raw" / exp.feed, exp.feed)
    tickers = _tickers(args, cache)
    if tickers is None:
        return 1
    try:
        prices = load_final(cache, tickers, guard, cfg.validation, exp.warm_up_days).prices
    except DataError as e:
        _out(f"STOP (no trading, positions kept): {e}")
        return EXIT_PAPER_ALERTS
    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now(tz="UTC")
    ctx = dataclasses.replace(_m5a_context(args, prices), guard=guard, allow_training=False)
    signal: SignalSource
    if signal_name == "fallback":
        signal = TrendFallback(pcfg.fallback.lookback_days)
    else:
        signal = FrozenEnsembleSource(ctx, frozen_members(ctx), ctx.plan.phases.phase3.seeds)
    shadows = kronos_shadow_sources(ctx) if "kronos" in pcfg.shadow else []
    repo = Path(args.repo)
    state_dir = repo / pcfg.state_dir
    broker: Broker
    if args.send:
        broker = AlpacaPaperBroker(alpaca_credentials(), requests_http())
    else:
        dry = load_state(state_dir / "state-dry-run.json")
        broker = OfflineBroker(pcfg.dry_run_equity, dict(dry.get("intended_qty", {})))
    rec = run_day(
        DayInputs(
            prices=prices,
            expected_session=last_complete_session(now, cfg.download.settle_time),
            signal=signal,
            shadows=shadows,
            broker=broker,
            cfg=pcfg,
            weighting=exp.baselines,
            kill=KillSwitch(repo / pcfg.kill_switch.file),
            state_dir=state_dir,
            now=now,
            send=args.send,
        )
    )
    _out(
        f"paper bot {'PAPER' if args.send else 'DRY RUN'} session {rec['session']}: mode {rec['mode']}, "
        f"{len(rec['orders'])} order(s); signal: {rec['signal']['label']}"
    )
    for a in rec["alerts"]:
        _out(f"  ALERT {a}")
    _out(f"report: {state_dir / rec['session']}")
    return EXIT_PAPER_ALERTS if rec["alerts"] else 0


def cmd_paper_kill(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Engages the kill switch: the next run only flattens; the owner deletes the file to restart."""
    pcfg = load_paper_config(args.paper_config)
    kill = KillSwitch(Path(args.repo) / pcfg.kill_switch.file)
    kill.engage(f"owner: {args.reason}")
    _out(f"kill switch engaged ({kill.path}): the next run flattens every position; delete the file by hand to restart")
    return 0


def cmd_final_report(args: argparse.Namespace, cfg: DataConfig) -> int:
    """M8: the plain-language final report from whatever results exist (reads files only)."""
    gate, _, _ = _frozen(args)
    plan = load_plan(args.plan, args.plan_record)
    inventory = None
    if args.inventory:
        prices = _development_prices(args, cfg, load_experiment(args.config))
        if prices is not None:
            inventory = m5a.job_inventory(_m5a_context(args, prices))
    runs = Path(args.runs_dir)
    md = render_final(
        runs,
        gate,
        hashes=_frozen_hashes(args),
        trial_cap=plan.trials.cap,
        inventory=inventory,
        kill_file=Path(args.repo) / load_paper_config(args.paper_config).kill_switch.file,
    )
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "final_report.md").write_text(md, encoding="utf-8")
    (runs / "final_report.html").write_text(markdown_page(md, "ATU 2 final report"), encoding="utf-8")
    _out(md)
    _out(f"written: {runs / 'final_report.md'} and final_report.html")
    return 0


def cmd_run_report(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Renders the one-page report; with --compare, checks two runs have identical metrics."""
    folder = Path(args.runs_dir) / args.run
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if args.compare:
        other = json.loads((Path(args.runs_dir) / args.compare / "results.json").read_text(encoding="utf-8"))
        same = results["results"] == other["results"] and results["data_hash"] == other["data_hash"]
        _out(f"runs {args.run} and {args.compare}: {'IDENTICAL metrics' if same else 'metrics DIFFER'}")
        return 0 if same else 1
    exp = load_experiment(folder / "config.yaml")
    gate_path = folder / "gate.json"
    gates = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.exists() else None
    keys = main_keys(exp)
    curves = {
        k: with_flat_cost(
            load_series(folder, k, exp.main_timing), results["central_cost_bps"], exp.borrow_bps_per_year
        ).net
        for k in keys
    }
    comparison = [
        series_key(s, d, t) for t in exp.timings if t != exp.main_timing for s in exp.strategies for d in exp.directions
    ]
    variants = [series_key(s, d, exp.main_timing, uncapped=True) for s in exp.strategies for d in exp.directions]
    markdown, page = render(results, gates, curves, keys, comparison, variant_keys=variants)
    (folder / "report.md").write_text(markdown, encoding="utf-8")
    (folder / "report.html").write_text(page, encoding="utf-8")
    _out(markdown)
    _out(f"written: {folder / 'report.md'} and report.html")
    return 0


def _development_prices(args: argparse.Namespace, cfg: DataConfig, exp: ExperimentConfig) -> PriceFrame | None:
    """The confirmed universe's development bars (before the holdout), validated; None after a STOP."""
    _, _, protocol = _frozen(args)
    guard = HoldoutGuard.from_protocol(protocol.holdout)
    cache = BarCache(Path(args.data_dir or cfg.download.data_dir) / "raw" / exp.feed, exp.feed)
    tickers = args.tickers or (cache.tickers() if args.all_cached else None)
    if not tickers:
        universe = load_universe(args.universe, args.universe_record)
        if universe.status != "confirmed":
            _out("ERROR: the universe is not confirmed: pass --tickers or --all-cached")
            return None
        tickers = list(universe.confirmed)
    try:
        dev = load_development(cache, tickers, guard, cfg.validation, exp.warm_up_days)
    except DataError as e:
        _out(f"STOP: {e}")
        return None
    if dev.prices.dates[-1] >= guard.start:  # defence in depth: the loader already filters
        raise ConfigError("development prices reach the holdout")
    return dev.prices


def cmd_kronos_cache(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Computes the frozen Kronos outputs for every development (date, asset) and saves them."""
    plan = load_plan(args.plan, args.plan_record)
    exp = load_experiment(args.config)
    prices = _development_prices(args, cfg, exp)
    if prices is None:
        return 1
    torch.set_num_threads(args.threads)
    k = plan.kronos
    tok, model = load_kronos(
        args.kronos_code,
        Path(args.kronos_weights) / "Kronos-Tokenizer-base",
        Path(args.kronos_weights) / "Kronos-small",
    )
    meta = {
        "plan_hash": plan_hash(args.plan),
        "data_hash": prices.data_hash,
        "context_days": k.context_days,
        "model_revision": k.model_revision,
        "tokenizer_revision": k.tokenizer_revision,
        "code_commit": k.code_commit,
        "threads": args.threads,
    }
    _out(f"kronos: {len(prices.tickers)} assets, {prices.dates[0].date()} -> {prices.dates[-1].date()}")

    def progress(done: int, total: int) -> None:
        if done == total or done % (args.batch_size * 20) == 0:
            _out(f"  {done}/{total} windows")

    out = compute_kronos_outputs(
        prices,
        tok,
        model,
        context_days=k.context_days,
        clip=k.clip,
        batch_size=args.batch_size,
        meta=meta,
        progress=progress,
    )
    out.save(args.out)
    _out(f"written: {args.out} ({CONTAMINATION_LABEL})")
    return 0


def _m5a_context(args: argparse.Namespace, prices: PriceFrame) -> m5a.Context:
    """The M5a context from the frozen configs, the development prices and the run folder."""
    plan = load_plan(args.plan, args.plan_record)
    exp = load_experiment(args.config)
    gate, _, protocol = _frozen(args)
    return m5a.Context(
        plan=plan,
        plan_hash=plan_hash(args.plan),
        protocol=protocol,
        prices=prices,
        baselines=exp.baselines,
        central_bps=gate.central_cost_bps,
        cost_levels=tuple(gate.reported_cost_levels_bps),
        guard=HoldoutGuard.from_protocol(protocol.holdout),
        out=Path(args.runs_dir) / "m5a",
        registry=Registry(Path(args.runs_dir) / "registry.jsonl"),
        kronos_path=Path(args.kronos_cache),
        workers=getattr(args, "workers", 1),
        say=_out,
        kronos_code=Path(args.kronos_code),
        kronos_weights=Path(args.kronos_weights),
        allow_training=not getattr(args, "no_train", False),
    )


def cmd_train(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Runs one pre-registered M5a phase on the validation folds (docs/experiment_plan.md)."""
    plan = load_plan(args.plan, args.plan_record)
    exp = load_experiment(args.config)
    prices = _development_prices(args, cfg, exp)
    if prices is None:
        return 1
    ctx = _m5a_context(args, prices)
    _out(
        f"phase {args.phase}: {len(prices.tickers)} assets, development data to {prices.dates[-1].date()}; "
        f"trials in registry before: {ctx.registry.trial_count()} (cap {plan.trials.cap})"
    )
    if args.phase == 0:
        report = m5a.render_report(ctx)
        ctx.out.mkdir(parents=True, exist_ok=True)
        (ctx.out / "report.md").write_text(report, encoding="utf-8")
        (ctx.out / "report.html").write_text(markdown_page(report, "ATU 2 M5a report"), encoding="utf-8")
        _out(report)
        return 0
    phase = {1: m5a.phase1, 2: m5a.phase2, 3: m5a.phase3}[args.phase]
    try:
        m5a.check_projection(ctx)
        phase(ctx)
    except m5a.MissingJobsError as e:
        _out(f"STOP: {e}")
        return 1
    except (m5a.ImplausibleResultError, m5a.LeakageError) as e:
        _out(f"STOP: {e}")
        return EXIT_IMPLAUSIBLE
    except m5a.TrialCapError as e:
        _out(f"STOP: {e}")
        return EXIT_TRIAL_CAP
    _out(f"phase {args.phase} done; trials in registry: {ctx.registry.trial_count()}; results in {ctx.out}")
    return 0


# ----------------------------------------------------------------- cloud (ADR 0021)
def _frozen_hashes(args: argparse.Namespace) -> dict[str, str]:
    """Content hashes of the gate, protocol and plan in use (their records are checked when they are loaded)."""
    _frozen(args)
    load_plan(args.plan, args.plan_record)
    return {"gate": gate_hash(args.gate), "protocol": protocol_hash(args.protocol), "plan": plan_hash(args.plan)}


def cmd_export_dev_bundle(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Writes the development-only bundle for cloud training (no holdout row) and checks it reloads identically."""
    load_plan(args.plan, args.plan_record)
    exp = load_experiment(args.config)
    _, _, protocol = _frozen(args)
    guard = HoldoutGuard.from_protocol(protocol.holdout)
    prices = _development_prices(args, cfg, exp)
    if prices is None:
        return 1
    cache = BarCache(Path(args.data_dir or cfg.download.data_dir) / "raw" / exp.feed, exp.feed)
    kronos = Path(args.kronos_cache) if Path(args.kronos_cache).exists() else None
    if kronos is None:
        _out(f"note: no Kronos cache at {args.kronos_cache}; Kronos configurations cannot run from this bundle")
    out = Path(args.out)
    try:
        manifest = cloud.export_dev_bundle(
            out,
            Path(args.repo),
            cache,
            list(prices.tickers),
            guard,
            kronos_cache=kronos,
            data_hash=prices.data_hash,
            git_sha=git_sha(args.repo),
        )
    except cloud.BundleError as e:
        _out(f"STOP: {e}")
        return 1
    again = load_development(
        BarCache(out / "data" / "raw" / exp.feed, exp.feed),
        list(prices.tickers),
        guard,
        cfg.validation,
        exp.warm_up_days,
    )
    if again.prices.data_hash != prices.data_hash:
        _out("STOP: the bundle does not reload to the same development data")
        return 1
    _out(
        f"dev bundle: {out} ({len(manifest['files'])} files); bars to {manifest['last_date']} "
        f"(holdout from {manifest['holdout_start']} not included); data hash {prices.data_hash[:12]}; "
        f"frozen hashes: " + ", ".join(f"{k} {v[:8]}" for k, v in manifest["frozen"].items())
    )
    _out("nothing was uploaded")
    return 0


def cmd_export_completed_jobs(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Packages finished M5a jobs (checkpoints, results, logs) so cloud runs skip them."""
    _, _, protocol = _frozen(args)
    runs = Path(args.runs_dir)
    try:
        manifest = cloud.export_completed_jobs(
            runs / "m5a", runs, Path(args.out), protocol.holdout.start_date, args.configs
        )
    except cloud.BundleError as e:
        _out(f"STOP: {e}")
        return 1
    _out(
        f"completed jobs: {len(manifest['jobs'])} in {args.out} ({len(manifest['files'])} files); nothing was uploaded"
    )
    return 0


def cmd_cloud_train(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Trains the missing jobs of the given configurations within a time budget (no registry writes)."""
    manifest: dict[str, Any] = {}
    if args.bundle:
        try:
            manifest = cloud.verify_bundle(Path(args.bundle))
        except cloud.BundleError as e:
            _out(f"STOP: {e}")
            return 2
    exp = load_experiment(args.config)
    prices = _development_prices(args, cfg, exp)
    if prices is None:
        return 1
    if manifest and prices.data_hash != manifest["data_hash"]:
        _out("STOP: development data hash differs from the bundle manifest")
        return 2
    ctx = _m5a_context(args, prices)
    frozen = _frozen_hashes(args)
    prov = cloud.provenance(prices.data_hash, frozen, str(manifest.get("git_sha", git_sha(args.repo))))
    run = cloud.run_cloud_jobs(
        ctx,
        args.configs,
        prov=prov,
        budget_seconds=args.budget_hours * 3600,
        first_estimate_seconds=args.first_job_minutes * 60,
        seeds=args.seeds,
        folds=args.folds,
    )
    _out(
        f"cloud run: {len(run.done)} done, {len(run.skipped)} skipped (already done), "
        f"{len(run.not_started)} not started (time budget), {len(run.failed)} failed; outputs in {ctx.out}"
    )
    return 1 if run.failed else 0


def cmd_merge_cloud_results(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Verifies cloud outputs and (with --apply) merges their checkpoints into the local runs folder."""
    exp = load_experiment(args.config)
    prices = _development_prices(args, cfg, exp)
    if prices is None:
        return 1
    ctx = _m5a_context(args, prices)
    try:
        local = _frozen_hashes(args)
        plan = cloud.merge_plan(ctx, [Path(s) for s in args.sources], local)
    except cloud.BundleError as e:
        _out(f"STOP: {e}")
        return 1
    except m5a.TrialCapError as e:
        _out(f"STOP: {e}")
        return EXIT_TRIAL_CAP
    _out(
        f"merge: {len(plan.copies)} new jobs, {len(plan.already)} already here (identical), "
        f"{len(plan.failed)} failed cloud jobs; trials {plan.trials_before} -> {plan.trials_after} "
        f"(cap {ctx.plan.trials.cap}; seeds are not trials)"
    )
    for key, jobs in plan.missing.items():
        _out(f"  {key}: {len(jobs)} jobs still missing: {', '.join(jobs[:6])}{' ...' if len(jobs) > 6 else ''}")
    if not args.apply:
        _out("dry run: nothing copied; add --apply to merge")
        return 0
    cloud.apply_merge(ctx, plan)
    _out(f"merged into {ctx.out}; next: atu2 train --phase 2 --runs-dir {args.runs_dir} (rebuilds from checkpoints)")
    return 0


def cmd_cloud_drift(args: argparse.Namespace, cfg: DataConfig) -> int:
    """Compares one job retrained in the cloud with the local result."""
    exp = load_experiment(args.config)
    prices = _development_prices(args, cfg, exp)
    if prices is None:
        return 1
    ctx = _m5a_context(args, prices)
    job = cloud.JobId(args.job_config, args.seed, args.fold)
    result = cloud.drift(ctx, job, Path(args.cloud_m5a))
    path = ctx.out / "drift" / f"{args.job_config}-seed{args.seed}-{args.fold}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    _out(json.dumps({k: v for k, v in result.items() if k != "cloud_provenance"}, indent=1, default=str))
    _out(f"written: {path}")
    return 0


# ----------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    """Builds the argparse tree for every command."""
    parser = argparse.ArgumentParser(prog="atu2", description="ATU 2 research platform (docs/BUILD_PLAN.md)")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data", help="data layer (M1)")
    dsub = data.add_subparsers(dest="action", required=True)
    for name, func, help_text in (
        ("download", cmd_download, "download/update the cache, then validate and cross-check (needs keys)"),
        ("validate", cmd_validate, "validate the cache (no network)"),
        ("report", cmd_report, "summary to paste back (no network, no keys)"),
        ("universe-check", cmd_universe_check, "apply the universe rule (no network)"),
    ):
        p = dsub.add_parser(name, help=help_text)
        p.add_argument("--data-config", default=DEFAULT_DATA_CONFIG, help="path to configs/data.yaml")
        p.add_argument("--universe", default=DEFAULT_UNIVERSE, help="path to configs/universe.yaml")
        p.add_argument("--tickers", nargs="+", help="limit to these tickers")
        p.add_argument("--feed", choices=["sip", "iex"], help="cache feed to read (default: data.yaml)")
        if name == "download":
            p.add_argument("--no-cross-check", action="store_true", help="skip the second-source comparison")
        p.set_defaults(func=func)
    p = dsub.add_parser("spreads", help="cost-tier calibration table from Alpaca quotes (needs keys; applies nothing)")
    _common(p)
    p.add_argument("--universe", default=DEFAULT_UNIVERSE, help="path to configs/universe.yaml")
    p.add_argument("--tickers", nargs="+", help="tickers to calibrate (default: universe candidates)")
    p.add_argument("--feed", choices=["sip", "iex"], help="cache feed to read (default: data.yaml)")
    p.set_defaults(func=cmd_spreads)

    p = sub.add_parser("backtest", help="baselines on development data (M2)")
    _common(p)
    p.add_argument("--config", default=DEFAULT_EXPERIMENT, help="experiment config")
    p.add_argument("--data-dir", help="cache root (default: data.yaml download.data_dir)")
    p.add_argument("--tickers", nargs="+", help="assets to trade (default: the confirmed universe)")
    p.add_argument("--universe", default=DEFAULT_UNIVERSE, help="path to configs/universe.yaml")
    p.add_argument("--universe-record", default="configs/universe.sha256", help="recorded universe hash")
    p.add_argument("--all-cached", action="store_true", help="trade every cached ticker (synthetic samples)")
    p.add_argument("--synthetic", action="store_true", help="mark the run as synthetic (no implausibility stop)")
    p.set_defaults(func=cmd_backtest)
    for name, func, help_text in (
        ("evaluate", cmd_evaluate, "placebo and gate PASS/FAIL for a saved run"),
        ("report", cmd_run_report, "one-page report for a saved run"),
        ("cost-sensitivity", cmd_cost_sensitivity, "tiered costs for a saved run (needs the approved tier table)"),
    ):
        p = sub.add_parser(name, help=help_text)
        _common(p)
        p.add_argument("--run", required=name != "evaluate", help="run id (folder under --runs-dir)")
        if name == "cost-sensitivity":
            p.add_argument("--tiers", help="tier table (default: protocol costs.tiered_sensitivity.approval_file)")
        if name == "evaluate":
            p.add_argument(
                "--final",
                action="store_true",
                help="M5b: the one holdout evaluation (needs the owner's holdout_unlock.txt in --repo)",
            )
            p.add_argument("--repo", default=".", help="repository root that holds holdout_unlock.txt")
            _dev_args(p)
            _kronos_args(p)
        if name == "report":
            p.add_argument("--compare", help="another run id: exit 0 only if both runs have identical metrics")
        p.set_defaults(func=func)
    _add_model_commands(sub)
    _add_cloud_commands(sub)
    _add_paper_commands(sub)
    _add_final_report_command(sub)
    return parser


def _add_final_report_command(sub: Any) -> None:
    """final-report (M8)."""
    p = sub.add_parser("final-report", help="M8 final report from whatever results exist (reads files only)")
    _common(p)
    _dev_args(p)
    p.add_argument("--inventory", action="store_true", help="also count missing jobs (reads development data)")
    p.add_argument("--paper-config", default="configs/paper.yaml")
    p.add_argument("--repo", default=".", help="repository root (kill file)")
    p.add_argument("--kronos-cache", default=paths.kronos_cache())
    p.add_argument("--kronos-code", default=paths.kronos_code())
    p.add_argument("--kronos-weights", default=paths.kronos_weights())
    p.set_defaults(func=cmd_final_report)


def _add_paper_commands(sub: Any) -> None:
    """Paper run / paper kill (owner's M6 = BUILD_PLAN M7 build)."""
    paper = sub.add_parser("paper", help="paper-trading bot (paper endpoint only; dry run by default)")
    psub = paper.add_subparsers(dest="action", required=True)
    p = psub.add_parser("run", help="one daily cycle after the close")
    _common(p)
    _dev_args(p)
    _kronos_args(p)
    p.add_argument("--paper-config", default="configs/paper.yaml", help="guardrails, kill switch, halt rules")
    p.add_argument("--signal", choices=["ensemble", "fallback"], help="default: paper.yaml signal")
    p.add_argument("--send", action="store_true", help="submit PAPER orders (default: dry run, no network)")
    p.add_argument("--now", help="run time (ISO, timezone-aware; default: now) for tests and replays")
    p.add_argument("--repo", default=".", help="repository root (unlock file, state dir, kill file)")
    p.set_defaults(func=cmd_paper_run)
    p = psub.add_parser("kill", help="engage the kill switch (flatten on the next run)")
    _common(p)
    p.add_argument("--paper-config", default="configs/paper.yaml")
    p.add_argument("--repo", default=".")
    p.add_argument("--reason", required=True, help="why (written into the kill file)")
    p.set_defaults(func=cmd_paper_kill)


def _add_model_commands(sub: Any) -> None:
    """kronos-cache and train (M4/M5a)."""
    p = sub.add_parser("kronos-cache", help="frozen Kronos-small outputs on development data")
    _common(p)
    _dev_args(p)
    p.add_argument("--kronos-code", default=paths.kronos_code(), help="pinned Kronos code checkout")
    p.add_argument("--kronos-weights", default=paths.kronos_weights(), help="folder with the pinned weights")
    p.add_argument("--out", default=paths.kronos_cache(), help="output .npz")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--threads", type=int, default=16)
    p.set_defaults(func=cmd_kronos_cache)
    p = sub.add_parser("train", help="run one pre-registered M5a phase on the validation folds")
    _common(p)
    _dev_args(p)
    p.add_argument(
        "--phase", type=int, choices=[0, 1, 2, 3], required=True, help="1-3 run a phase; 0 writes the report"
    )
    p.add_argument("--kronos-cache", default=paths.kronos_cache(), help="output of `atu2 kronos-cache`")
    p.add_argument("--kronos-code", default=paths.kronos_code(), help="pinned Kronos code (leakage re-checks)")
    p.add_argument("--kronos-weights", default=paths.kronos_weights(), help="pinned Kronos weights (leakage re-checks)")
    p.add_argument("--workers", type=int, default=4, help="parallel training processes")
    p.add_argument(
        "--no-train",
        action="store_true",
        help="use only saved positions and checkpoints; stop with the list of missing jobs instead of training",
    )
    p.set_defaults(func=cmd_train)


def _kronos_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--kronos-cache", default=paths.kronos_cache(), help="output of `atu2 kronos-cache`")
    p.add_argument("--kronos-code", default=paths.kronos_code(), help="pinned Kronos code (leakage re-checks)")
    p.add_argument("--kronos-weights", default=paths.kronos_weights(), help="pinned Kronos weights (leakage re-checks)")


def _add_cloud_commands(sub: Any) -> None:
    """Cloud training support (ADR 0021): export, cloud-train, merge, drift."""
    p = sub.add_parser(
        "export-dev-bundle", help="development-only data, Kronos cache, frozen configs, code (no upload)"
    )
    _common(p)
    _dev_args(p)
    _kronos_args(p)
    p.add_argument("--out", required=True, help="empty local folder")
    p.add_argument("--repo", default=".", help="repository root (configs, code, lock file)")
    p.set_defaults(func=cmd_export_dev_bundle)
    p = sub.add_parser("export-completed-jobs", help="finished M5a jobs so cloud runs skip them (no upload)")
    _common(p)
    p.add_argument("--out", required=True, help="empty local folder")
    p.add_argument("--configs", nargs="+", help="configuration keys, e.g. momentum_transformer-l-A (default: all)")
    p.set_defaults(func=cmd_export_completed_jobs)
    p = sub.add_parser("cloud-train", help="train missing jobs of some configurations within a time budget")
    _common(p)
    _dev_args(p)
    _kronos_args(p)
    p.add_argument("--configs", nargs="+", required=True, help="configuration keys, e.g. cross_sectional_net-s-A")
    p.add_argument("--seeds", nargs="+", type=int, help="subset of the plan's seeds")
    p.add_argument("--folds", nargs="+", help="subset of the folds, e.g. V1")
    p.add_argument("--budget-hours", type=float, default=11.0, help="start no job that might end after this")
    p.add_argument("--first-job-minutes", type=float, default=60.0, help="job length assumed before one has ended")
    p.add_argument("--workers", type=int, default=1, help="parallel jobs (each uses the plan's torch_threads)")
    p.add_argument("--bundle", help="dev bundle folder to verify first (manifest, hashes, holdout scan)")
    p.add_argument("--repo", default=".", help="repository root (git sha when not run from a bundle)")
    p.set_defaults(func=cmd_cloud_train)
    p = sub.add_parser("merge-cloud-results", help="verify cloud outputs and merge them into the local runs folder")
    _common(p)
    _dev_args(p)
    _kronos_args(p)
    p.add_argument("sources", nargs="+", help="downloaded kernel output folders")
    p.add_argument("--apply", action="store_true", help="copy the checkpoints (default: dry run)")
    p.set_defaults(func=cmd_merge_cloud_results)
    p = sub.add_parser("cloud-drift", help="one job retrained in the cloud against the local result")
    _common(p)
    _dev_args(p)
    _kronos_args(p)
    p.add_argument("--cloud-m5a", required=True, help="the cloud output's runs/m5a folder")
    p.add_argument("--job-config", required=True, help="configuration key, e.g. lstm-m-A")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fold", required=True)
    p.set_defaults(func=cmd_cloud_drift)


def _dev_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=DEFAULT_EXPERIMENT, help="experiment config (feed, warm-up, costs)")
    p.add_argument("--plan", default=DEFAULT_PLAN, help="frozen experiment plan")
    p.add_argument("--plan-record", default=DEFAULT_PLAN_RECORD, help="recorded plan hash")
    p.add_argument("--data-dir", help="cache root (default: data.yaml download.data_dir)")
    p.add_argument("--tickers", nargs="+", help="assets (default: the confirmed universe)")
    p.add_argument("--universe", default=DEFAULT_UNIVERSE, help="path to configs/universe.yaml")
    p.add_argument("--universe-record", default="configs/universe.sha256", help="recorded universe hash")
    p.add_argument("--all-cached", action="store_true", help="every cached ticker (synthetic samples)")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-config", default=DEFAULT_DATA_CONFIG, help="path to configs/data.yaml")
    p.add_argument("--gate", default=DEFAULT_GATE, help="frozen gate config")
    p.add_argument("--gate-record", default=DEFAULT_GATE_RECORD, help="recorded gate hash")
    p.add_argument("--protocol", default=DEFAULT_PROTOCOL, help="frozen protocol config")
    p.add_argument("--protocol-record", default=DEFAULT_PROTOCOL_RECORD, help="recorded protocol hash")
    p.add_argument("--runs-dir", default=paths.runs_dir(), help="run folders and registry.jsonl (env ATU2_RUNS_DIR)")


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `atu2` console script."""
    args = build_parser().parse_args(argv)
    configure_logging(new_run_id())
    try:
        cfg = with_env_paths(load_data_config(args.data_config))
        code: int = args.func(args, cfg)
    except (ConfigError, FileNotFoundError) as e:
        _out(f"ERROR: {e}")
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
