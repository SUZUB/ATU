"""Typed schema of configs/experiment_plan.yaml: the pre-registered M4/M5a plan (docs/experiment_plan.md).

Frozen like configs/protocol.yaml. configs/experiment_plan.sha256 records two hashes: the parsed
YAML content and the plan document's text (line endings normalised). `load_plan(...,
recorded_hash_path)` refuses either file once it has changed.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from atu2.core.config import load_config, read_yaml
from atu2.core.errors import ConfigTypeError, HashMismatchError
from atu2.core.hashing import hash_bytes, hash_config

ModelName = Literal["lstm", "momentum_transformer", "cross_sectional_net", "kronos_small"]
MODEL_NAMES: tuple[ModelName, ...] = ("lstm", "momentum_transformer", "cross_sectional_net", "kronos_small")


@dataclass(frozen=True)
class ValidationWindow:
    """One validation fold, by calendar (inclusive dates)."""

    name: str
    start: str
    end: str


@dataclass(frozen=True)
class FoldPlan:
    """Expanding training from `train_start`; `embargo_sessions` sessions between train and validation."""

    train_start: str
    embargo_sessions: int
    validation: tuple[ValidationWindow, ...]
    early_stopping_fraction: float

    def validate(self) -> None:
        """Ordered, non-overlapping windows after the training start; sane embargo and share."""
        ends = [pd.Timestamp(self.train_start)]
        for v in self.validation:
            a, b = pd.Timestamp(v.start), pd.Timestamp(v.end)
            if not a > ends[-1] or not b >= a:
                raise ConfigTypeError(f"folds.validation {v.name}: dates out of order")
            ends.append(b)
        if self.embargo_sessions < 2:
            raise ConfigTypeError("folds.embargo_sessions must cover the 2-session label span")
        if not 0.0 < self.early_stopping_fraction < 0.5:
            raise ConfigTypeError("folds.early_stopping_fraction must be in (0, 0.5)")


@dataclass(frozen=True)
class LossPlan:
    """Training loss: costs in bps one-way (borrow bps a year); penalty weights are dimensionless."""

    cost_bps: float
    borrow_bps_per_year: float
    turnover_penalty: float
    corr_penalty: float
    vol_target_annual: float
    vol_ewm_span_days: int
    max_vol_scale: float
    max_gross_exposure: float
    # Optional paper ideas, OFF and absent from configs/experiment_plan.yaml (adding them would change
    # the frozen plan hash and cost a trial each): training cost multiplier and SoftMin window term.
    train_cost_scale: float = 1.0
    softmin_window_weight: float = 0.0


@dataclass(frozen=True)
class TrainingPlan:
    """Optimiser and batching; lengths in trading days."""

    window_days: int
    block_days: int
    blocks_per_step: int
    max_epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    grad_clip_norm: float
    feature_clip: float
    torch_threads: int


@dataclass(frozen=True)
class ModelSetting:
    """One fixed hyperparameter setting (fields a model does not use keep their defaults)."""

    dropout: float
    hidden: int = 0
    heads: int = 0
    layers: int = 0
    mode: Literal["", "features", "zero_shot_forecast"] = ""


@dataclass(frozen=True)
class KronosPlan:
    """Pinned Kronos-small weights and code; context in sessions."""

    model_repo: str
    model_revision: str
    tokenizer_repo: str
    tokenizer_revision: str
    code_commit: str
    context_days: int
    decoding: Literal["greedy"]
    clip: float
    pretraining_data_cutoff: str
    pretraining_includes_us_etfs: bool


@dataclass(frozen=True)
class Phase1:
    """Feature-set ablation with one fast model."""

    model: ModelName
    setting: str
    seeds: tuple[int, ...]
    base_sets: tuple[str, ...]
    level_sets: tuple[str, ...]


@dataclass(frozen=True)
class Phase2:
    """Model comparison on the adopted feature set."""

    feature_set: Literal["adopted"]
    seeds: tuple[int, ...]
    candidates: dict[ModelName, tuple[str, ...]]


@dataclass(frozen=True)
class Phase3:
    """Equal-weight ensemble of the top candidates."""

    seeds: tuple[int, ...]
    top_k_min: int
    top_k_max: int
    third_member_rule: Literal["positive_validation_net_sharpe"]


@dataclass(frozen=True)
class Phases:
    """The three phases."""

    phase1: Phase1
    phase2: Phase2
    phase3: Phase3


@dataclass(frozen=True)
class SelectionPlan:
    """How settings, sets and ensemble members are chosen (validation only)."""

    metric: Literal["validation_net_sharpe"]
    per_model: Literal["best_setting_by_stitched_validation"]
    fold_rule: Literal["protocol.features.adoption"]


@dataclass(frozen=True)
class TrialPlan:
    """Trial accounting: registry total cap, baselines included."""

    cap: int
    identity_plan_hash: str
    long_flat_counts_separately: bool
    worst_case_new: int


@dataclass(frozen=True)
class StopRules:
    """
    Validation net Sharpe at the central cost above the limit (ADR 0020): a stop when the per-fold
    or stitched median across seeds exceeds it; a single seed above it triggers a leakage re-check.
    """

    max_plausible_net_sharpe: float
    applies_to: tuple[Literal["per_fold_seed_median", "stitched_seed_median"], ...]
    single_seed_above: Literal["leakage_recheck"]


@dataclass(frozen=True)
class ReportingPlan:
    """What every M5a table shows (ADR 0020)."""

    seed_statistics: tuple[Literal["mean", "median", "seed_averaged_positions"], ...]
    with_every_sharpe: tuple[Literal["ann_return", "ann_vol", "gross_exposure"], ...]
    baselines_per_fold: bool


@dataclass(frozen=True)
class M5bPlan:
    """Pre-registered M5b reporting: Kronos candidates also on the holdout slice after its cutoff."""

    kronos_post_cutoff_slice_start: str


@dataclass(frozen=True)
class ExperimentPlan:
    """configs/experiment_plan.yaml."""

    version: int
    decided: str
    amended: str
    folds: FoldPlan
    loss: LossPlan
    training: TrainingPlan
    models: dict[ModelName, dict[str, ModelSetting]]
    kronos: KronosPlan
    phases: Phases
    selection: SelectionPlan
    trials: TrialPlan
    stop_rules: StopRules
    reporting: ReportingPlan
    m5b: M5bPlan

    def validate(self) -> None:
        """At most 3 settings per model; every phase-2 setting exists; the worst case fits the cap."""
        for name, settings in self.models.items():
            if len(settings) > 3:
                raise ConfigTypeError(f"models.{name}: at most 3 settings are allowed")
        for name, chosen in self.phases.phase2.candidates.items():
            missing = set(chosen) - set(self.models.get(name, {}))
            if missing:
                raise ConfigTypeError(f"phases.phase2.{name}: unknown settings {sorted(missing)}")
        if self.phases.phase1.setting not in self.models.get(self.phases.phase1.model, {}):
            raise ConfigTypeError("phases.phase1.setting is not a setting of its model")
        if pd.Timestamp(self.m5b.kronos_post_cutoff_slice_start) <= pd.Timestamp(self.kronos.pretraining_data_cutoff):
            raise ConfigTypeError("m5b.kronos_post_cutoff_slice_start must be after the Kronos pretraining cutoff")
        if self.trials.worst_case_new != worst_case_new_trials(self):
            raise ConfigTypeError(f"trials.worst_case_new must be {worst_case_new_trials(self)}")


def worst_case_new_trials(plan: "ExperimentPlan") -> int:
    """
    Distinct configurations the plan can add, times the directions. The phase-1 setting on the
    adopted set is the same configuration in phase 2, so it is not counted twice.
    """
    p1, p2 = plan.phases.phase1, plan.phases.phase2
    n = len(p1.base_sets) + len(p1.level_sets)
    for name, settings in p2.candidates.items():
        n += len(settings) - (1 if name == p1.model and p1.setting in settings else 0)
    n += 1  # the ensemble
    return n * (2 if plan.trials.long_flat_counts_separately else 1)


def _doc_path(path: Path) -> Path:
    return path.parents[1] / "docs" / "experiment_plan.md"


def plan_hashes(path: str | Path) -> tuple[str, str]:
    """(content hash of the YAML, hash of docs/experiment_plan.md with LF line endings)."""
    p = Path(path)
    text = _doc_path(p).read_text(encoding="utf-8").replace("\r\n", "\n")
    return hash_config(read_yaml(p)), hash_bytes(text.encode("utf-8"))


def plan_hash(path: str | Path) -> str:
    """One hash for both files (what the registry and the record store)."""
    yaml_hash, doc_hash = plan_hashes(path)
    return hash_config({"yaml": yaml_hash, "doc": doc_hash})


def load_plan(path: str | Path, recorded_hash_path: str | Path | None = None) -> ExperimentPlan:
    """Loads the plan; with `recorded_hash_path`, refuses it if the YAML or the document changed."""
    if recorded_hash_path is not None:
        expected = Path(recorded_hash_path).read_text(encoding="utf-8").split()[0]
        actual = plan_hash(path)
        if actual != expected:
            raise HashMismatchError(f"{path} or docs/experiment_plan.md: hash {actual} != recorded {expected}")
    return load_config(path, ExperimentPlan)
