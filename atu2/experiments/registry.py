"""Append-only JSON-lines run registry (FR-17, CLAUDE.md rule 8).

Every run appends one line, including failed runs: run_id, time (UTC), git sha, config hash,
data hash, seed, trial index, status, metrics and free-form details. Lines are never edited.

Trials: a trial is one distinct configuration tried (its config hash). A new config hash,
whether the run succeeds or fails, increases the trial count; re-running an identical config
(a reproduction, e.g. the Gate A determinism check) keeps its trial index. The deflated
Sharpe uses `trial_count()`.
"""

import json
import math
import statistics
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_sha(repo: str | Path = ".") -> str:
    """Current commit, with '+dirty' when the work tree has changes; 'unknown' outside git."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return sha + ("+dirty" if dirty else "")


@dataclass
class Registry:
    """runs/registry.jsonl (or any path)."""

    path: Path

    def entries(self) -> list[dict[str, Any]]:
        """All logged runs, oldest first."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def trial_count(self) -> int:
        """Number of distinct configurations ever tried (failed ones included)."""
        return len({e["config_hash"] for e in self.entries()})

    def trial_index(self, config_hash: str) -> int:
        """Existing index of this config, or the next free index (1-based)."""
        for e in self.entries():
            if e["config_hash"] == config_hash:
                return int(e["trial_index"])
        return self.trial_count() + 1

    def record(
        self,
        *,
        run_id: str,
        config_hash: str,
        data_hash: str,
        seed: int,
        status: str,
        metrics: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
        sha: str | None = None,
    ) -> dict[str, Any]:
        """Appends one run (status 'ok' or 'failed') and returns the logged entry."""
        entry = {
            "run_id": run_id,
            "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": sha if sha is not None else git_sha(),
            "config_hash": config_hash,
            "data_hash": data_hash,
            "seed": seed,
            "trial_index": self.trial_index(config_hash),
            "status": status,
            "metrics": metrics or {},
            "details": details or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry


SHARPE_KEYS = ("net_sharpe_central", "net_sharpe_at_central")


def trial_sharpes(entries: list[dict[str, Any]]) -> dict[str, float]:
    """
    One annualised net Sharpe at the central cost per trial (config hash): the median over its
    successful runs, the last entry per (trial, seed) counting once. Trials without a Sharpe are left out.
    """
    last: dict[tuple[str, int], float] = {}
    for e in entries:
        value = next((e["metrics"][k] for k in SHARPE_KEYS if k in e.get("metrics", {})), None)
        if e.get("status") == "ok" and value is not None and not math.isnan(value):
            last[(e["config_hash"], int(e.get("seed", 0)))] = float(value)
    by_trial: dict[str, list[float]] = {}
    for (h, _), v in last.items():
        by_trial.setdefault(h, []).append(v)
    return {h: float(statistics.median(v)) for h, v in by_trial.items()}
