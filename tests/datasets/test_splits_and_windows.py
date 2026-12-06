"""FR-07, ADR 0018: walk-forward folds with the embargo (T-SPLIT-1), scalers, windows."""

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2.core.calendars import trading_days
from atu2.core.errors import ConfigTypeError, ContractError, HoldoutAccessError
from atu2.core.plan import FoldPlan, load_plan
from atu2.datasets.holdout_guard import HoldoutGuard
from atu2.datasets.scalers import Standardiser
from atu2.datasets.splits import make_folds
from atu2.datasets.windows import windows

REPO = Path(__file__).resolve().parents[2]
PLAN = load_plan(REPO / "configs" / "experiment_plan.yaml", REPO / "configs" / "experiment_plan.sha256")
GUARD = HoldoutGuard(pd.Timestamp("2023-12-05"))
DEV = pd.DatetimeIndex(trading_days("2016-01-04", "2023-12-04"))


def test_t_split_1_frozen_folds_match_adr_0018():
    folds = make_folds(DEV, PLAN.folds, GUARD)
    expected = {"V1": ("2019-11-29", 377), "V2": ("2021-06-01", 379), "V3": ("2022-11-30", 232)}
    for f in folds:
        end, n = expected[f.name]
        assert f.train_end == pd.Timestamp(end) and len(f.validation) == n
        gap = DEV[(f.train_end < DEV) & (f.validation[0] > DEV)]
        assert len(gap) == PLAN.folds.embargo_sessions == 21
        es_gap = DEV[(f.fit[-1] < DEV) & (f.early_stop[0] > DEV)]
        assert len(es_gap) == 21
        assert f.fit[-1] < f.early_stop[0] and f.early_stop[-1] < f.validation[0]  # disjoint, in order
        assert not set(f.fit) & set(f.validation) and not set(f.early_stop) & set(f.validation)
        assert len(f.early_stop) == round((len(f.fit) + 21 + len(f.early_stop)) * 0.15)
    assert folds[-1].validation[-1] == pd.Timestamp("2023-12-04")
    assert all(a.validation[-1] < b.validation[0] for a, b in itertools.pairwise(folds))


def test_usable_start_and_errors():
    late = make_folds(DEV, PLAN.folds, GUARD, first_usable=pd.Timestamp("2017-06-01"))
    assert late[0].fit[0] >= pd.Timestamp("2017-06-01")
    with pytest.raises(HoldoutAccessError):
        make_folds(DEV.append(pd.DatetimeIndex(["2023-12-05"])), PLAN.folds, GUARD)
    with pytest.raises(ContractError):
        make_folds(DEV[DEV < "2021-01-01"], PLAN.folds, GUARD)  # a window outside the dates
    with pytest.raises(ContractError):
        make_folds(DEV, PLAN.folds, GUARD, first_usable=pd.Timestamp("2019-11-01"))  # too little training


def test_embargo_must_cover_the_label_span():
    with pytest.raises(ConfigTypeError):
        FoldPlan(**{**PLAN.folds.__dict__, "embargo_sessions": 1}).validate()
    bad = replace(PLAN.folds, validation=tuple(reversed(PLAN.folds.validation)))
    with pytest.raises(ConfigTypeError):
        bad.validate()


def test_standardiser_uses_only_the_fitting_rows():
    rng = np.random.default_rng(0)
    fit_rows = rng.normal(3.0, 2.0, size=(500, 2))
    s = Standardiser.fit(fit_rows, clip=5.0)
    assert s.mean == pytest.approx([3.0, 3.0], abs=0.3) and s.std == pytest.approx([2.0, 2.0], abs=0.3)
    out = s.transform(np.array([[3.0, 1e6], [np.nan, -1e6]]))
    assert out[0, 0] == pytest.approx((3.0 - s.mean[0]) / s.std[0]) and out[0, 1] == 5.0 and out[1, 1] == -5.0
    assert np.isnan(out[1, 0])
    flat = Standardiser.fit(np.ones((10, 1)), clip=5.0)
    assert flat.transform(np.array([[7.0]]))[0, 0] == 0.0


def test_windows_end_at_their_date_and_pad_the_start():
    v = np.arange(10 * 2 * 1, dtype=np.float32).reshape(10, 2, 1)
    v[4, 1, 0] = np.nan
    w = windows(v, np.array([0, 5, 9]), 3)
    assert w.shape == (3, 2, 3, 1)
    assert w[0, 0, :, 0].tolist() == [0.0, 0.0, 0.0]  # padded before the first date
    assert w[1, 0, :, 0].tolist() == [6.0, 8.0, 10.0]  # dates 3, 4, 5 of asset 0
    assert w[1, 1, :, 0].tolist() == [7.0, 0.0, 11.0]  # NaN filled with 0
    assert w[2, 0, -1, 0] == v[9, 0, 0]
