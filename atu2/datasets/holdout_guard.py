"""Holdout guard (FR-07, T-LEAK-3, ADR 0010).

The holdout is every date on or after `configs/protocol.yaml` holdout.start (2023-12-05).
Code asks the guard for the last date it may read (`development_end`, exclusive) and passes
it to `BarCache.read(before=...)`, so holdout rows are never loaded. Asking for any date in
the holdout raises HoldoutAccessError unless the guard was opened for the final evaluation.

Only `atu2 evaluate --final` (milestone M5b) may open it, and only when the unlock file
exists. The unlock file is created by the owner, never by tooling.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from atu2.core.errors import HoldoutAccessError
from atu2.core.protocol import HoldoutProtocol


@dataclass(frozen=True)
class HoldoutGuard:
    """Refuses holdout dates unless `final` is set (see `open_for_final`)."""

    start: pd.Timestamp
    final: bool = False

    @classmethod
    def from_protocol(cls, holdout: HoldoutProtocol) -> "HoldoutGuard":
        """Closed guard from the frozen protocol."""
        return cls(holdout.start_date)

    @classmethod
    def open_for_final(cls, holdout: HoldoutProtocol, repo_root: str | Path) -> "HoldoutGuard":
        """Opened guard; raises HoldoutAccessError unless the owner's unlock file exists."""
        unlock = Path(repo_root) / holdout.unlock_file
        if not unlock.exists():
            raise HoldoutAccessError(
                f"holdout is locked: {holdout.unlock_file} does not exist (only the owner creates it)"
            )
        return cls(holdout.start_date, final=True)

    @property
    def development_end(self) -> pd.Timestamp:
        """First date that may NOT be read in development (exclusive end of development data)."""
        return self.start

    def check_dates(self, dates: Iterable[pd.Timestamp] | pd.DatetimeIndex) -> None:
        """Raises HoldoutAccessError if any date is in the holdout and the guard is closed."""
        if self.final:
            return
        idx = pd.DatetimeIndex(list(dates) if not isinstance(dates, pd.DatetimeIndex) else dates)
        if len(idx) and idx.max() >= self.start:
            raise HoldoutAccessError(
                f"holdout dates requested ({idx.max().date()} >= {self.start.date()}); "
                "only `atu2 evaluate --final` may read them"
            )

    def check_range(self, start: str | pd.Timestamp, end: str | pd.Timestamp) -> None:
        """Raises HoldoutAccessError if [start, end] reaches into the holdout."""
        if pd.Timestamp(start) > pd.Timestamp(end):
            raise ValueError("start after end")
        self.check_dates([pd.Timestamp(end)])
