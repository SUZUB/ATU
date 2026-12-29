"""Frozen-model inference from saved checkpoints (no training): the M5b holdout and the paper bot.

`CheckpointPositions` predicts given dates with each (candidate, seed)'s fold-V3 checkpoint (the last
fold, fitted on the latest development dates; ADR 0022). Each job first predicts its own V3
validation dates on the data it is given and must reproduce the saved validation positions, so new
rows after the development period change nothing before them (LeakageError otherwise).

`FrozenEnsembleSource` is the paper bot's signal source (atu2.paper.signals.SignalSource): the frozen
phase-3 ensemble, seeds averaged, equal weight. `kronos_shadow_sources` gives the phase-2 Kronos
configurations as shadow sources (logged, never traded).
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from atu2.core.errors import ConfigError
from atu2.core.types import PriceFrame
from atu2.experiments import m5a
from atu2.experiments.m5a import Candidate, Context
from atu2.models.kronos import CONTAMINATION_LABEL


def checkpoint_path(ctx: Context, cand: Candidate, seed: int, fold: str) -> Path:
    """Saved best weights of one (candidate, seed, fold) job."""
    return ctx.out / "candidates" / cand.key / f"seed_{seed}" / f"{fold}.pt"


def frozen_members(ctx: Context) -> list[Candidate]:
    """The phase-3 members (runs/m5a/phase3.json), as candidates."""
    p3 = ctx.out / "phase3.json"
    p2 = ctx.out / "phase2.json"
    if not p3.exists() or not p2.exists():
        raise ConfigError("needs the finished phase 3 (runs/m5a/phase3.json)")
    keys = json.loads(p3.read_text(encoding="utf-8"))["members"]
    res = json.loads(p2.read_text(encoding="utf-8"))["results"]
    return [Candidate(**{k: res[key]["candidate"][k] for k in ("model", "setting", "feature_set")}) for key in keys]


class CheckpointPositions:
    """Positions on given dates per (candidate, seed) from fold-V3 checkpoints, computed once each."""

    def __init__(self, ctx: Context, dates: pd.DatetimeIndex) -> None:
        self.ctx, self.dates = ctx, dates
        self.fold = m5a.folds_for(ctx)[-1]
        self.lev, self.ret, self.bench = m5a.market_arrays(ctx)
        self.raw: dict[str, Any] = {}
        self.cache: dict[tuple[str, int], pd.DataFrame] = {}
        self.reproduced: list[str] = []

    def seed(self, cand: Candidate, seed: int) -> pd.DataFrame:
        """Positions (dates x tickers) of one seed, after the reproduction check."""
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
                checkpoint_path(ctx, cand, seed, self.fold.name),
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
        """Seed-averaged positions of one candidate."""
        return m5a.mean_frames([self.seed(cand, s) for s in seeds])


class FrozenEnsembleSource:
    """The frozen phase-3 ensemble as a paper-bot signal source (positions for the last session)."""

    def __init__(
        self, ctx: Context, members: Sequence[Candidate], seeds: Sequence[int], name: str = "ensemble"
    ) -> None:
        self.ctx, self.members, self.seeds, self._name = ctx, list(members), list(seeds), name
        fold = m5a.folds_for(ctx)[-1].name
        missing = [
            f"{c.key}/seed_{s}/{fold}" for c in members for s in seeds if not checkpoint_path(ctx, c, s, fold).exists()
        ]
        if missing:
            raise m5a.MissingJobsError(f"{len(missing)} checkpoints are missing: {', '.join(missing[:9])}")

    @property
    def name(self) -> str:
        """Source name."""
        return self._name

    @property
    def label(self) -> str:
        """Members and seeds (with the contamination label if Kronos is a member)."""
        keys = ", ".join(c.key for c in self.members)
        kronos = any(c.model == "kronos_small" for c in self.members)
        return f"frozen ensemble {keys} (seeds {self.seeds})" + (f"; {CONTAMINATION_LABEL}" if kronos else "")

    def positions(self, prices: PriceFrame) -> pd.Series:
        """Ensemble positions for the last session in prices."""
        ctx = replace(self.ctx, prices=prices)
        pos = CheckpointPositions(ctx, pd.DatetimeIndex([prices.dates[-1]]))
        ens = m5a.mean_frames([pos.member(c, self.seeds) for c in self.members])
        return ens.iloc[-1]


def kronos_shadow_sources(ctx: Context) -> list[FrozenEnsembleSource]:
    """Each phase-2 Kronos configuration with V3 checkpoints, as a single-member shadow source."""
    p2 = ctx.out / "phase2.json"
    if not p2.exists():
        return []
    res = json.loads(p2.read_text(encoding="utf-8"))["results"]
    fold = m5a.folds_for(ctx)[-1].name
    out = []
    for key, r in sorted(res.items()):
        cd = r["candidate"]
        if cd["model"] != "kronos_small":
            continue
        cand = Candidate(cd["model"], cd["setting"], cd["feature_set"])
        seeds = [s for s in ctx.plan.phases.phase2.seeds if checkpoint_path(ctx, cand, s, fold).exists()]
        if seeds:
            out.append(FrozenEnsembleSource(ctx, [cand], seeds, name=f"shadow:{key}"))
    return out
