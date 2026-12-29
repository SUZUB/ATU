"""Smoke budget: every training the test suite does stays at or below 1 % of the real plan's volume."""

from pathlib import Path

import pytest

from atu2.core.plan import load_plan
from atu2.training.smoke import (
    SMOKE_FRACTION,
    SmokeBudgetError,
    Volume,
    assert_smoke_budget,
    job_volume,
    plan_jobs,
)
from tests.experiments.test_m5a import _tiny_plan
from tests.training.test_trainer import TP

REPO = Path(__file__).resolve().parents[2]
PLAN = load_plan(REPO / "configs" / "experiment_plan.yaml", REPO / "configs" / "experiment_plan.sha256")
REAL_ROWS, REAL_ASSETS = 1500, 37  # about the V3 fitting rows of the real development data, 37 ETFs
TEST_ROWS, TEST_ASSETS = 2000, 4  # the synthetic markets of the M5a and cloud tests (upper bound)


def _real_job() -> Volume:
    return job_volume(PLAN.training, REAL_ROWS, REAL_ASSETS)


def test_the_guard_allows_one_percent_and_refuses_more():
    full = Volume(10, 100, 10, 10)  # 100,000 elements
    assert assert_smoke_budget(Volume(1, 10, 10, 10), full) == pytest.approx(SMOKE_FRACTION)
    with pytest.raises(SmokeBudgetError):
        assert_smoke_budget(Volume(1, 11, 10, 10), full)


def test_full_plan_job_count():
    assert plan_jobs(PLAN) == (5 + 11) * 9 * 3


def test_the_m5a_test_plan_is_within_budget_per_job_and_per_run(tmp_path):
    path, record = _tiny_plan(tmp_path, cap=100, seeds=(1, 2))
    tiny = load_plan(path, record)
    assert_smoke_budget(job_volume(tiny.training, TEST_ROWS, TEST_ASSETS), _real_job())
    jobs = plan_jobs(tiny) + len(tiny.phases.phase3.seeds) * 3 * len(tiny.folds.validation)  # phase-3 extra seeds
    run = job_volume(tiny.training, TEST_ROWS, TEST_ASSETS, jobs)
    full = job_volume(PLAN.training, REAL_ROWS, REAL_ASSETS, plan_jobs(PLAN))
    assert assert_smoke_budget(run, full) < 0.001


def test_the_trainer_tests_are_within_budget_per_job():
    assert_smoke_budget(job_volume(TP, 600, 4), _real_job())
    assert_smoke_budget(Volume(15, 600, 4, TP.window_days), _real_job())  # the planted-trend test
