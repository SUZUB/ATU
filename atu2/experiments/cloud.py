"""
Cloud training for the remaining M5a jobs (NFR-07; FR-07 holdout, FR-11 checkpoints, FR-17 trials; ADR 0021).

Only development data leaves this machine, and the trial counter stays here:

1. `export_dev_bundle`: development bars (rows before the holdout start, read through the holdout
   guard's Parquet row filter, so holdout rows never reach memory), the Kronos development cache,
   the frozen configs with their hash records, the plan document, the code and the lock file, and
   a manifest with the SHA-256 of every file.
2. `export_completed_jobs`: finished (configuration, seed, fold) checkpoints, positions, results
   and logs, so cloud runs resume from them instead of training them again.
3. `run_cloud_jobs`: trains only the missing jobs of the given configurations. Every job writes a
   self-contained output (checkpoint, positions, job record) as soon as it ends, and no job starts
   when it might not end inside the time budget. It never writes to the registry.
4. `merge_plan` / `apply_merge`: verify cloud outputs (file and frozen-config hashes, duplicates,
   missing jobs, trial cap) and copy the checkpoints into the local runs folder. The local
   `atu2 train --phase N` then rebuilds positions from them and logs every seed in the registry.
5. `drift`: one finished job retrained elsewhere, compared with the local result.

`scan_for_late_dates` is the bundle's holdout check: every row of every Parquet and .npz file and
every date written in a JSON, CSV or log file must be before the holdout start. Code and the
frozen YAML configs are not data and are not scanned (they name the holdout start on purpose).
"""

import json
import os
import platform
import re
import shutil
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from atu2.core.config import gate_hash
from atu2.core.errors import ATUError, ConfigError
from atu2.core.hashing import hash_file
from atu2.core.plan import plan_hash
from atu2.core.protocol import protocol_hash
from atu2.data.cache import BarCache
from atu2.data.settings import universe_hash
from atu2.datasets.holdout_guard import HoldoutGuard
from atu2.experiments import m5a
from atu2.models.kronos import KronosOutputs

FORMAT = 1
MANIFEST = "manifest.json"
KRONOS_FILE = Path("data") / "kronos" / "kronos_small.npz"
FROZEN = {
    "gate": ("gate.yaml", "gate.sha256"),
    "protocol": ("protocol.yaml", "protocol.sha256"),
    "plan": ("experiment_plan.yaml", "experiment_plan.sha256"),
    "universe": ("universe.yaml", "universe.sha256"),
}
CODE_DIRS = ("atu2", "scripts")
TOP_FILES = ("pyproject.toml", "requirements-lock.txt", "README.md")
DOC_FILES = (Path("docs") / "experiment_plan.md",)
TEXT_SCANNED = {".json", ".jsonl", ".csv", ".log", ".txt"}
_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
JOB_SUFFIX = ".job.json"
CLOUD_SUFFIX = ".cloud.json"


class BundleError(ATUError):
    """A bundle or cloud output failed a check (hash, holdout date, duplicate, missing file)."""


# ----------------------------------------------------------------------------- hashes and manifests
def frozen_hashes(root: Path) -> dict[str, str]:
    """Content hashes of the frozen configs under root/configs (the plan includes docs/experiment_plan.md)."""
    c = Path(root) / "configs"
    return {
        "gate": gate_hash(c / "gate.yaml"),
        "protocol": protocol_hash(c / "protocol.yaml"),
        "plan": plan_hash(c / "experiment_plan.yaml"),
        "universe": universe_hash(c / "universe.yaml"),
    }


def recorded_hashes(root: Path) -> dict[str, str]:
    """The hashes recorded in root/configs/*.sha256."""
    c = Path(root) / "configs"
    return {k: (c / rec).read_text(encoding="utf-8").split()[0] for k, (_, rec) in FROZEN.items()}


def check_frozen(root: Path) -> dict[str, str]:
    """Frozen hashes of root; raises BundleError unless they equal the recorded ones."""
    actual, recorded = frozen_hashes(root), recorded_hashes(root)
    bad = [k for k in FROZEN if actual[k] != recorded[k]]
    if bad:
        raise BundleError(f"frozen config hash differs from its record: {', '.join(bad)}")
    return actual


def _files(root: Path) -> dict[str, str]:
    """SHA-256 of every file except the manifest and Python bytecode caches (written by importing the code)."""
    return {
        p.relative_to(root).as_posix(): hash_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).as_posix() != MANIFEST and "__pycache__" not in p.parts
    }


def _write_manifest(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    manifest = {"format": FORMAT, "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    manifest["files"] = _files(root)
    (root / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    return manifest


def read_manifest(root: Path) -> dict[str, Any]:
    """The manifest of a bundle folder."""
    path = Path(root) / MANIFEST
    if not path.exists():
        raise BundleError(f"no {MANIFEST} in {root}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def verify_files(root: Path, manifest: dict[str, Any]) -> None:
    """Every listed file exists with its SHA-256, and no unlisted file is present."""
    actual = _files(Path(root))
    listed: dict[str, str] = manifest["files"]
    missing = sorted(set(listed) - set(actual))
    extra = sorted(set(actual) - set(listed))
    changed = sorted(k for k in set(listed) & set(actual) if listed[k] != actual[k])
    if missing or extra or changed:
        raise BundleError(
            f"bundle files differ from the manifest: missing {missing[:5]}, extra {extra[:5]}, changed {changed[:5]}"
        )


# ----------------------------------------------------------------------------- holdout scan
def _late_in_strings(values: Iterable[str], start: pd.Timestamp) -> str | None:
    for v in values:
        for y, m, d in _DATE.findall(str(v)):
            try:
                t = pd.Timestamp(int(y), int(m), int(d))
            except ValueError:
                continue
            if t >= start:
                return str(t.date())
    return None


def _late_in_array(arr: np.ndarray, start: pd.Timestamp) -> str | None:
    if arr.dtype.kind == "M":
        idx = pd.DatetimeIndex(arr.ravel())
        idx = idx.dropna()
        return str(idx.max().date()) if len(idx) and idx.max() >= start else None
    if arr.dtype.kind in "USO":
        return _late_in_strings((str(x) for x in arr.ravel()), start)
    return None


def _late_in_frame(df: pd.DataFrame, start: pd.Timestamp) -> str | None:
    found = _late_in_array(np.asarray(df.index), start)
    for col in df.columns:
        found = found or _late_in_array(df[col].to_numpy(), start)
    return found or _late_in_strings((str(c) for c in df.columns), start)


def scan_for_late_dates(root: Path, holdout_start: pd.Timestamp) -> list[str]:
    """'file: date' for every data file that holds a date on or after holdout_start (empty = clean)."""
    start = pd.Timestamp(holdout_start)
    out = []
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or p.name == MANIFEST:
            continue
        found: str | None = None
        if p.suffix == ".parquet":
            found = _late_in_frame(pd.read_parquet(p), start)
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    found = found or _late_in_array(z[k], start)
        elif p.suffix == ".pt":
            blob = torch.load(p, weights_only=True)
            found = _late_in_strings([json.dumps(blob.get("meta", {}), default=str)], start)
        elif p.suffix in TEXT_SCANNED:
            found = _late_in_strings(p.read_text(encoding="utf-8", errors="replace").splitlines(), start)
        if found:
            out.append(f"{p.relative_to(root).as_posix()}: {found}")
    return out


def check_no_late_dates(root: Path, holdout_start: pd.Timestamp) -> None:
    """Raises BundleError when any data file holds a holdout date."""
    late = scan_for_late_dates(root, holdout_start)
    if late:
        raise BundleError(f"holdout dates in {root}: {late[:5]}")


# ----------------------------------------------------------------------------- dev bundle
def _copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def _empty_target(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise BundleError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)


def export_dev_bundle(
    out: Path,
    repo: Path,
    cache: BarCache,
    tickers: Sequence[str],
    guard: HoldoutGuard,
    *,
    kronos_cache: Path | None,
    data_hash: str,
    git_sha: str,
) -> dict[str, Any]:
    """
    Writes the development bundle to `out` (must be empty) and returns its manifest. Bars are read
    with BarCache.read(before=holdout start), so holdout rows are never loaded; the result is
    scanned again before the manifest is written.
    """
    out, repo = Path(out), Path(repo)
    _empty_target(out)
    raw = out / "data" / "raw" / cache.feed
    raw.mkdir(parents=True)
    last = pd.Timestamp.min
    for t in tickers:
        df = cache.read(t, before=guard.development_end)
        if df is None or len(df) == 0:
            raise BundleError(f"{t}: no development bars in {cache.root}")
        guard.check_dates(df.index)
        last = max(last, df.index.max())
        df.reset_index().to_parquet(raw / f"{t}_1d.parquet", index=False)
    if kronos_cache is not None:
        k = KronosOutputs.load(kronos_cache)
        guard.check_dates(k.dates)
        _copy(Path(kronos_cache), out / KRONOS_FILE)
    for cfg_file in sorted((repo / "configs").iterdir()):
        if cfg_file.suffix in (".yaml", ".sha256"):
            _copy(cfg_file, out / "configs" / cfg_file.name)
    for doc in DOC_FILES:
        _copy(repo / doc, out / doc)
    for folder in CODE_DIRS:
        for p in sorted((repo / folder).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".json", ".md", ".ipynb"):
                _copy(p, out / p.relative_to(repo))
    for name in TOP_FILES:
        _copy(repo / name, out / name)
    hashes = check_frozen(out)
    check_no_late_dates(out, guard.start)
    return _write_manifest(
        out,
        {
            "kind": "dev-bundle",
            "git_sha": git_sha,
            "holdout_start": str(guard.start.date()),
            "last_date": str(last.date()),
            "feed": cache.feed,
            "tickers": list(tickers),
            "data_hash": data_hash,
            "kronos": kronos_cache is not None,
            "frozen": hashes,
        },
    )


def verify_bundle(root: Path, expected_frozen: dict[str, str] | None = None) -> dict[str, Any]:
    """
    Checks a dev bundle before any cloud run: file hashes, frozen-config hashes (against the
    records, the manifest and, when given, the caller's pins) and the holdout scan.
    """
    root = Path(root)
    manifest = read_manifest(root)
    if manifest.get("kind") != "dev-bundle":
        raise BundleError(f"{root} is not a dev bundle")
    verify_files(root, manifest)
    hashes = check_frozen(root)
    if hashes != manifest["frozen"]:
        raise BundleError("frozen hashes differ from the bundle manifest")
    if expected_frozen is not None:
        bad = [k for k, v in expected_frozen.items() if hashes.get(k) != v]
        if bad:
            raise BundleError(f"frozen hashes differ from the pinned values: {', '.join(bad)}")
    check_no_late_dates(root, pd.Timestamp(manifest["holdout_start"]))
    return manifest


# ----------------------------------------------------------------------------- completed jobs
@dataclass(frozen=True)
class JobId:
    """One (configuration, seed, fold) training job."""

    key: str
    seed: int
    fold: str

    @property
    def name(self) -> str:
        """'lstm-m-A/seed_1/V1'."""
        return f"{self.key}/seed_{self.seed}/{self.fold}"

    def checkpoint(self, m5a_dir: Path) -> Path:
        """Where its checkpoint lives under a runs/m5a folder."""
        return Path(m5a_dir) / "candidates" / self.key / f"seed_{self.seed}" / f"{self.fold}.pt"


def _job_from_checkpoint(path: Path) -> JobId:
    return JobId(path.parent.parent.name, int(path.parent.name.removeprefix("seed_")), path.stem)


def completed_jobs(m5a_dir: Path, keys: Sequence[str] | None = None) -> list[JobId]:
    """Jobs with a checkpoint under runs/m5a/candidates (writes are atomic: a checkpoint is a finished job)."""
    base = Path(m5a_dir) / "candidates"
    jobs = [_job_from_checkpoint(p) for p in sorted(base.glob("*/seed_*/*.pt"))] if base.exists() else []
    return [j for j in jobs if keys is None or j.key in keys]


def export_completed_jobs(
    m5a_dir: Path, runs_dir: Path, out: Path, holdout_start: pd.Timestamp, keys: Sequence[str] | None = None
) -> dict[str, Any]:
    """
    Copies finished jobs (checkpoints, per-seed positions and training records, cloud job records),
    the phase results and the run logs to `out` (must be empty), mirroring runs/m5a.
    """
    m5a_dir, out = Path(m5a_dir), Path(out)
    _empty_target(out)
    jobs = completed_jobs(m5a_dir, keys)
    seeds = sorted({(j.key, j.seed) for j in jobs})
    for j in jobs:
        _copy(j.checkpoint(m5a_dir), j.checkpoint(out / "m5a"))
    for key, seed in seeds:
        folder = m5a_dir / "candidates" / key / f"seed_{seed}"
        for p in folder.iterdir():
            if p.name in ("positions.parquet", "training.json") or p.name.endswith((CLOUD_SUFFIX, JOB_SUFFIX)):
                _copy(p, out / "m5a" / p.relative_to(m5a_dir))
    for name in ("phase1.json", "phase2.json"):
        if (m5a_dir / name).exists():
            _copy(m5a_dir / name, out / "m5a" / name)
    for log in sorted(Path(runs_dir).glob("*.log")):
        _copy(log, out / "logs" / log.name)
    check_no_late_dates(out, holdout_start)
    return _write_manifest(
        out,
        {
            "kind": "completed-jobs",
            "holdout_start": str(pd.Timestamp(holdout_start).date()),
            "jobs": [j.name for j in jobs],
        },
    )


# ----------------------------------------------------------------------------- cloud runner
def planned_candidates(ctx: m5a.Context) -> dict[str, m5a.Candidate]:
    """Every pre-registered configuration (phase 1 sets; phase 2 on the adopted set) by key."""
    p1, p2 = ctx.plan.phases.phase1, ctx.plan.phases.phase2
    out = {c.key: c for c in (m5a.Candidate(p1.model, p1.setting, fs) for fs in (*p1.base_sets, *p1.level_sets))}
    phase1 = ctx.out / "phase1.json"
    if phase1.exists():
        adopted = json.loads(phase1.read_text(encoding="utf-8"))["adopted"]
        for model, settings in p2.candidates.items():
            for st in settings:
                c = m5a.Candidate(model, st, "kronos" if model == "kronos_small" else adopted)
                out[c.key] = c
    return out


def expected_jobs(ctx: m5a.Context, key: str) -> list[JobId]:
    """All (seed, fold) jobs of a configuration under the plan (phase-2 seeds; the same 9 in every phase)."""
    folds = [v.name for v in ctx.plan.folds.validation]
    return [JobId(key, s, f) for s in ctx.plan.phases.phase2.seeds for f in folds]


def provenance(data_hash: str, frozen: dict[str, str], bundle_git_sha: str) -> dict[str, Any]:
    """Where and with what a job ran (stored in every job record)."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "data_hash": data_hash,
        "frozen": frozen,
        "bundle_git_sha": bundle_git_sha,
    }


@dataclass(frozen=True)
class CloudJob(m5a.Job):
    """An m5a.Job that also carries the asset names (for the self-contained positions file)."""

    tickers: tuple[str, ...] = ()

    @property
    def id(self) -> JobId:
        """Its (configuration, seed, fold)."""
        return JobId(self.cand.key, self.seed, self.fold.name)


@dataclass
class CloudRun:
    """Outcome of run_cloud_jobs."""

    done: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    not_started: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)


def _timed(job: m5a.Job) -> tuple[dict[str, Any], float]:
    t0 = time.monotonic()
    result = m5a.run_job(job)
    return result, time.monotonic() - t0


def _job_paths(job: m5a.Job) -> tuple[Path, Path]:
    return job.checkpoint.with_suffix(".positions.parquet"), job.checkpoint.with_name(job.checkpoint.stem + JOB_SUFFIX)


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _write_job(job: CloudJob, result: dict[str, Any], seconds: float, prov: dict[str, Any]) -> None:
    pos_path, rec_path = _job_paths(job)
    z = pd.DataFrame(result["positions"], index=job.fold.validation, columns=list(job.tickers))
    z.to_parquet(pos_path)
    _atomic_json(
        rec_path,
        {
            "key": job.cand.key,
            "seed": job.seed,
            "fold": job.fold.name,
            "status": "ok",
            "best_epoch": result["best_epoch"],
            "es_sharpe": result["es_sharpe"],
            "epochs": result.get("epochs"),
            "resumed_from_checkpoint": bool(result.get("resumed_from_checkpoint", False)),
            "seconds": round(seconds, 1),
            "checkpoint_sha256": hash_file(job.checkpoint),
            "positions_sha256": hash_file(pos_path),
            "provenance": prov,
        },
    )


def _write_failure(job: CloudJob, error: BaseException, prov: dict[str, Any]) -> None:
    _atomic_json(
        job.checkpoint.with_name(job.fold.name + ".failed.json"),
        {
            "key": job.cand.key,
            "seed": job.seed,
            "fold": job.fold.name,
            "status": "failed",
            "error": repr(error),
            "provenance": prov,
        },
    )


def _save_progress(out: Path, run: CloudRun, elapsed: float) -> None:
    _atomic_json(out / "progress.json", {"elapsed_seconds": round(elapsed, 1), **run.__dict__})


def cloud_jobs(
    ctx: m5a.Context, keys: Sequence[str], seeds: Sequence[int] | None, folds: Sequence[str] | None
) -> list[CloudJob]:
    """The jobs of pre-registered configurations `keys` (optionally a subset of seeds and folds)."""
    cands = planned_candidates(ctx)
    unknown = [k for k in keys if k not in cands]
    if unknown:
        raise ConfigError(f"not pre-registered configurations: {unknown} (known: {sorted(cands)})")
    chosen = [f for f in m5a.folds_for(ctx) if folds is None or f.name in folds]
    lev, ret, bench = m5a.market_arrays(ctx)
    tradable = ctx.prices.tradable.to_numpy()
    jobs = []
    for key in keys:
        raw = m5a.raw_inputs(ctx, cands[key])
        for s in seeds or ctx.plan.phases.phase2.seeds:
            for f in chosen:
                ckpt = JobId(key, s, f.name).checkpoint(ctx.out)
                jobs.append(
                    CloudJob(
                        cands[key],
                        s,
                        f,
                        raw,
                        lev,
                        ret,
                        bench,
                        tradable,
                        ctx.plan,
                        ctx.prices.dates,
                        ckpt,
                        tuple(ctx.prices.tickers),
                    )
                )
    return jobs


def _run_pool(ctx: m5a.Context, todo: deque[CloudJob], fits: Callable[[], bool], finish: Callable[..., None]) -> None:
    with ProcessPoolExecutor(max_workers=ctx.workers) as pool:
        running: dict[Future[tuple[dict[str, Any], float]], CloudJob] = {}
        failed = False
        while todo or running:
            while todo and not failed and len(running) < ctx.workers and fits():
                job = todo.popleft()
                running[pool.submit(_timed, job)] = job
            if not running:
                break
            ready, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in ready:
                job = running.pop(fut)
                err = fut.exception()
                failed = failed or err is not None
                finish(job, err if err is not None else fut.result())


def run_cloud_jobs(
    ctx: m5a.Context,
    keys: Sequence[str],
    *,
    prov: dict[str, Any],
    budget_seconds: float,
    first_estimate_seconds: float,
    seeds: Sequence[int] | None = None,
    folds: Sequence[str] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> CloudRun:
    """
    Trains the missing jobs of `keys` under ctx.out (runs/m5a). A job whose record exists is
    skipped; a job with a checkpoint but no record (imported, or interrupted after saving) is
    rebuilt from the checkpoint without training. A job starts only if the time used so far plus
    the longest job seen (or `first_estimate_seconds` before any) fits in `budget_seconds`, so a
    kernel time limit loses no finished work. Failures are recorded and stop the run.
    """
    t0 = clock()
    run = CloudRun()
    todo: deque[CloudJob] = deque()
    for job in cloud_jobs(ctx, keys, seeds, folds):
        if _job_paths(job)[1].exists():
            run.skipped.append(job.id.name)
        else:
            todo.append(job)
    ctx.say(f"cloud: {len(todo)} jobs to run, {len(run.skipped)} already done; budget {budget_seconds / 3600:.1f} h")

    def fits() -> bool:
        estimate = max(run.seconds.values(), default=first_estimate_seconds)
        return clock() - t0 + estimate <= budget_seconds

    def finish(job: CloudJob, outcome: tuple[dict[str, Any], float] | BaseException) -> None:
        if isinstance(outcome, BaseException):
            run.failed.append(job.id.name)
            _write_failure(job, outcome, prov)
            ctx.say(f"  {job.id.name}: FAILED {outcome!r}")
        else:
            result, seconds = outcome
            _write_job(job, result, seconds, prov)
            run.done.append(job.id.name)
            if not result.get("resumed_from_checkpoint"):
                run.seconds[job.id.name] = seconds
            ctx.say(f"  {job.id.name}: done in {seconds / 60:.1f} min ({len(todo)} queued)")
        _save_progress(ctx.out, run, clock() - t0)

    if ctx.workers > 1:
        _run_pool(ctx, todo, fits, finish)
    else:
        while todo and not run.failed and fits():
            job = todo.popleft()
            try:
                outcome: tuple[dict[str, Any], float] | BaseException = _timed(job)
            except Exception as e:  # recorded, then the run stops
                outcome = e
            finish(job, outcome)
    run.not_started = [j.id.name for j in todo]
    _save_progress(ctx.out, run, clock() - t0)
    return run


# ----------------------------------------------------------------------------- merge
@dataclass
class MergePlan:
    """What merge-cloud-results would do."""

    copies: list[tuple[JobId, Path, Path]] = field(default_factory=list)  # job, cloud checkpoint, cloud record
    already: list[str] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    missing: dict[str, list[str]] = field(default_factory=dict)
    trials_before: int = 0
    trials_after: int = 0


def _records(sources: Sequence[Path]) -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for src in sources:
        for p in sorted(Path(src).rglob(f"*{JOB_SUFFIX}")) + sorted(Path(src).rglob("*.failed.json")):
            out.append((p, json.loads(p.read_text(encoding="utf-8"))))
    return out


def merge_plan(ctx: m5a.Context, sources: Sequence[Path], local_frozen: dict[str, str]) -> MergePlan:
    """
    Checks cloud outputs and plans the merge into ctx.out. Raises BundleError on a frozen-hash
    mismatch, a checkpoint whose hash differs from its record, a job present twice, or a cloud job
    that would replace a different local checkpoint; raises TrialCapError above the cap.
    """
    cands = planned_candidates(ctx)
    plan = MergePlan()
    seen: dict[JobId, Path] = {}
    for path, rec in _records(sources):
        job = JobId(rec["key"], int(rec["seed"]), rec["fold"])
        if job.key not in cands:
            raise BundleError(f"{path}: {job.key} is not a pre-registered configuration")
        frozen = rec["provenance"]["frozen"]
        bad = [k for k in ("gate", "protocol", "plan") if frozen.get(k) != local_frozen[k]]
        if bad:
            raise BundleError(f"{path}: ran with different frozen configs ({', '.join(bad)})")
        if rec["status"] != "ok":
            plan.failed.append(rec)
            continue
        if job in seen:
            raise BundleError(f"{job.name} appears twice: {seen[job]} and {path}")
        seen[job] = path
        cloud_pt = path.with_name(job.fold + ".pt")
        if not cloud_pt.exists() or hash_file(cloud_pt) != rec["checkpoint_sha256"]:
            raise BundleError(f"{cloud_pt}: missing or its hash differs from the job record")
        local = job.checkpoint(ctx.out)
        if local.exists():
            if hash_file(local) != rec["checkpoint_sha256"]:
                raise BundleError(f"{job.name}: the cloud checkpoint would replace a different local one")
            plan.already.append(job.name)
            continue
        plan.copies.append((job, cloud_pt, path))
    touched = sorted({j.key for j, _, _ in plan.copies} | {r["key"] for r in plan.failed})
    incoming = {j for j, _, _ in plan.copies}
    for key in touched:
        missing = [j.name for j in expected_jobs(ctx, key) if j not in incoming and not j.checkpoint(ctx.out).exists()]
        if missing:
            plan.missing[key] = missing
    known = {e["config_hash"] for e in ctx.registry.entries()}
    new = {m5a._config_hash(ctx, cands[k], d) for k in touched for d in m5a.DIRECTIONS} - known
    plan.trials_before = len(known)
    plan.trials_after = len(known) + len(new)
    if plan.trials_after > ctx.plan.trials.cap:
        raise m5a.TrialCapError(
            f"merging would take the trial count to {plan.trials_after} (> cap {ctx.plan.trials.cap})"
        )
    m5a.check_projection(ctx)
    return plan


def apply_merge(ctx: m5a.Context, plan: MergePlan) -> None:
    """Copies the checkpoints (atomically) with their cloud records and logs failed cloud jobs in the registry."""
    for job, cloud_pt, record in plan.copies:
        dest = job.checkpoint(ctx.out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.copyfile(cloud_pt, tmp)
        os.replace(tmp, dest)
        shutil.copyfile(record, dest.with_name(job.fold + CLOUD_SUFFIX))
    cands = planned_candidates(ctx)
    for rec in plan.failed:
        m5a._record(
            ctx,
            cands[rec["key"]],
            direction="long_short",
            seed=int(rec["seed"]),
            status="failed",
            metrics_={},
            details={"error": rec.get("error"), "fold": rec["fold"], "where": "cloud", "provenance": rec["provenance"]},
        )


# ----------------------------------------------------------------------------- drift
def _state(path: Path) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = torch.load(path, weights_only=True)["state"]
    return state


def drift(ctx: m5a.Context, job: JobId, cloud_m5a: Path) -> dict[str, Any]:
    """
    One job trained here and elsewhere: largest absolute weight and position difference, and the
    fold's validation net Sharpe at the central cost from each (the rest of the seed kept local).
    """
    local_pt, cloud_pt = job.checkpoint(ctx.out), job.checkpoint(cloud_m5a)
    a, b = _state(local_pt), _state(cloud_pt)
    if a.keys() != b.keys():
        raise BundleError(f"{job.name}: the two checkpoints have different parameters")
    weight_diff = max(float((a[k].double() - b[k].double()).abs().max()) for k in a)
    z_local = pd.read_parquet(m5a.positions_path(ctx, planned_candidates(ctx)[job.key], job.seed))
    z_cloud_fold = pd.read_parquet(cloud_pt.with_suffix(".positions.parquet"))
    z_cloud = z_local.copy()
    z_cloud.loc[z_cloud_fold.index] = z_cloud_fold.to_numpy()
    pos_diff = float(np.nanmax(np.abs(z_local.loc[z_cloud_fold.index].to_numpy() - z_cloud_fold.to_numpy())))
    c = f"{ctx.central_bps:g}"
    s_local = m5a.metrics(ctx, m5a.backtest_positions(ctx, z_local, "long_short"))["fold_sharpe"][job.fold]
    s_cloud = m5a.metrics(ctx, m5a.backtest_positions(ctx, z_cloud, "long_short"))["fold_sharpe"][job.fold]
    record = json.loads(cloud_pt.with_name(job.fold + JOB_SUFFIX).read_text(encoding="utf-8"))
    return {
        "job": job.name,
        "max_abs_weight_diff": weight_diff,
        "max_abs_position_diff": pos_diff,
        f"fold_net_sharpe_at_{c}bps_local": s_local,
        f"fold_net_sharpe_at_{c}bps_cloud": s_cloud,
        "sharpe_diff": s_cloud - s_local,
        "bitwise_equal_weights": weight_diff == 0.0,
        "cloud_provenance": record["provenance"],
        "cloud_best_epoch": record["best_epoch"],
        "local_best_epoch": torch.load(local_pt, weights_only=True)["meta"]["best_epoch"],
    }
