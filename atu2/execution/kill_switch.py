"""Kill switch for the paper bot (FR-20; docs/BUILD_PLAN.md runbook: "flatten to cash, require manual restart").

The switch is a file. While it exists the bot trades nothing except orders that flatten every
position. The bot creates it itself when the drawdown from the peak equity exceeds the limit; the
owner creates it with `atu2 paper kill`. Only the owner removes it (manual restart): no code path
deletes it.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class KillSwitch:
    """The kill file at `path`."""

    path: Path

    @property
    def engaged(self) -> bool:
        """True while the kill file exists."""
        return self.path.exists()

    def reason(self) -> str:
        """The text written when the switch was engaged ('' if it is not)."""
        return self.path.read_text(encoding="utf-8").strip() if self.engaged else ""

    def engage(self, reason: str) -> None:
        """Creates the kill file (never overwrites the first reason)."""
        if self.engaged:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"{pd.Timestamp.now(tz='UTC').isoformat()} {reason}\n", encoding="utf-8")


def drawdown(equity: float, peak: float) -> float:
    """Drawdown from the peak as a fraction (0 at or above the peak); equity and peak in account currency."""
    return 0.0 if peak <= 0 or equity >= peak else 1.0 - equity / peak
