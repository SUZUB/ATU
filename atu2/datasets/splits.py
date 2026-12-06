"""Expanding-window walk-forward folds with an embargo (FR-07, ADR 0018).

For each validation window: training dates run from `train_start` to the session that leaves
exactly `embargo_sessions` sessions before the window's first date. Inside the training dates
that are usable (features defined), the last `early_stopping_fraction` is the early-stopping
split, separated from the fitting dates by the same embargo. Validation dates are the window's
development sessions. Every date must be before the holdout (checked by the guard).
"""

from dataclasses import dataclass

import pandas as pd

from atu2.core.errors import ContractError
from atu2.core.plan import FoldPlan
from atu2.datasets.holdout_guard import HoldoutGuard


@dataclass(frozen=True)
class Fold:
    """Dates of one fold: fitting, early stopping and validation (disjoint, in that order)."""

    name: str
    fit: pd.DatetimeIndex
    early_stop: pd.DatetimeIndex
    validation: pd.DatetimeIndex

    @property
    def train_end(self) -> pd.Timestamp:
        """Last training date (fitting or early stopping)."""
        return pd.Timestamp(self.early_stop[-1])


def make_folds(
    dates: pd.DatetimeIndex, plan: FoldPlan, guard: HoldoutGuard, first_usable: pd.Timestamp | None = None
) -> list[Fold]:
    """Folds over the development `dates` (trading sessions); `first_usable` = first date with features."""
    guard.check_dates(dates)
    start = pd.Timestamp(plan.train_start)
    usable_from = max(start, first_usable) if first_usable is not None else start
    emb = plan.embargo_sessions
    folds = []
    for v in plan.validation:
        a, b = pd.Timestamp(v.start), pd.Timestamp(v.end)
        if a not in dates or b not in dates:
            raise ContractError(f"fold {v.name}: {v.start} or {v.end} is not a development session")
        i = dates.get_loc(a)
        if not isinstance(i, int) or i - emb - 1 < 0:
            raise ContractError(f"fold {v.name}: not enough sessions before the window")
        train = dates[(dates >= usable_from) & (dates <= dates[i - emb - 1])]
        n_es = max(1, round(len(train) * plan.early_stopping_fraction))
        if len(train) - n_es - emb < 1:
            raise ContractError(f"fold {v.name}: too few usable training dates ({len(train)})")
        folds.append(
            Fold(
                v.name, train[: len(train) - n_es - emb], train[len(train) - n_es :], dates[(dates >= a) & (dates <= b)]
            )
        )
    return folds
