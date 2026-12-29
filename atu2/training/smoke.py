"""Smoke budget (adopted from the reference kit): tests and smoke runs may use at most 1 % of the
training volume of the real plan, so the suite never becomes a hidden training run.

Volume of one job, an upper bound in model-input elements processed:
    max_epochs x fitting rows (days) x assets x window_days (days per sequence)
A run's volume is the sum over its jobs. `assert_smoke_budget` raises above the fraction.
"""

from dataclasses import dataclass

from atu2.core.errors import ATUError
from atu2.core.plan import ExperimentPlan, TrainingPlan

SMOKE_FRACTION = 0.01


class SmokeBudgetError(ATUError):
    """A test or smoke run would train more than its budget."""


@dataclass(frozen=True)
class Volume:
    """Inputs of the volume formula; days are trading days."""

    max_epochs: int
    fit_rows: int
    assets: int
    window_days: int
    jobs: int = 1

    @property
    def elements(self) -> int:
        """Model-input elements processed, summed over the jobs."""
        return self.max_epochs * self.fit_rows * self.assets * self.window_days * self.jobs


def job_volume(tp: TrainingPlan, fit_rows: int, assets: int, jobs: int = 1) -> Volume:
    """Volume of `jobs` jobs of a training plan."""
    return Volume(tp.max_epochs, fit_rows, assets, tp.window_days, jobs)


def plan_jobs(plan: ExperimentPlan) -> int:
    """Training jobs of the full plan: (phase-1 sets + phase-2 settings) x seeds x folds (phase 3 reuses them)."""
    p1, p2 = plan.phases.phase1, plan.phases.phase2
    configs = len(p1.base_sets) + len(p1.level_sets) + sum(len(v) for v in p2.candidates.values())
    return configs * len(p2.seeds) * len(plan.folds.validation)


def assert_smoke_budget(used: Volume, full: Volume, fraction: float = SMOKE_FRACTION) -> float:
    """Returns used / full; raises SmokeBudgetError when it exceeds `fraction`."""
    share = used.elements / full.elements
    if share > fraction:
        raise SmokeBudgetError(f"smoke volume is {share:.2%} of the full run (limit {fraction:.0%})")
    return share
