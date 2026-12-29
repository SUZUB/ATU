"""configs/paper.yaml: the paper bot's guardrails, kill switch, halt rules and fallback signal (FR-19, FR-20).

Not frozen like the gate; during the 3-month paper window it changes only through a logged bug
fix (docs/BUILD_PLAN.md, "Rollback and change freeze"). Units: weights and turnover are fractions
of account equity; money in account currency (USD); times are New York time.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from atu2.core.config import load_config
from atu2.core.errors import ConfigTypeError


@dataclass(frozen=True)
class CapSettings:
    """max_position: |w| per asset; max_gross: sum |w|; max_daily_turnover: sum |dw| per run; min_order_usd."""

    max_position: float
    max_gross: float
    max_daily_turnover: float
    min_order_usd: float


@dataclass(frozen=True)
class KillSettings:
    """file: the kill-switch file; max_drawdown: fraction below the peak equity that engages it."""

    file: str
    max_drawdown: float


@dataclass(frozen=True)
class HaltSettings:
    """
    M7 halt rules. min_paper_window_months: no conclusion (Gate C) and no change of model before
    this; max_turnover_vs_backtest: stop and investigate above this multiple of the backtest's
    mean daily turnover; max_alert_days: halt after this many consecutive runs with an alert.
    """

    min_paper_window_months: int
    max_turnover_vs_backtest: float
    max_alert_days: int


@dataclass(frozen=True)
class FallbackSettings:
    """FALLBACK long/flat trend: long when the total return over lookback_days is positive."""

    lookback_days: int


@dataclass(frozen=True)
class OrderWindow:
    """Alpaca accepts market-on-open orders from `opens` the evening before until `closes` (New York)."""

    opens: str
    closes: str


@dataclass(frozen=True)
class PaperConfig:
    """configs/paper.yaml (see the module docstring)."""

    version: int
    signal: Literal["ensemble", "fallback"]
    shadow: tuple[str, ...]
    state_dir: str
    dry_run_equity: float
    max_abs_position: float
    caps: CapSettings
    kill_switch: KillSettings
    halt: HaltSettings
    fallback: FallbackSettings
    order_window: OrderWindow

    def validate(self) -> None:
        """Positive limits; the gross cap is at most the backtest's 2x."""
        c = self.caps
        if not (0 < c.max_position <= c.max_gross <= 2.0) or c.max_daily_turnover <= 0 or c.min_order_usd < 0:
            raise ConfigTypeError("paper.caps: need 0 < max_position <= max_gross <= 2, positive turnover cap")
        if not 0 < self.kill_switch.max_drawdown < 1:
            raise ConfigTypeError("paper.kill_switch.max_drawdown must be in (0, 1)")
        if self.halt.min_paper_window_months < 3:
            raise ConfigTypeError("paper.halt.min_paper_window_months must be at least 3 (locked decision D9)")
        if self.dry_run_equity <= 0 or self.max_abs_position <= 0 or self.fallback.lookback_days < 2:
            raise ConfigTypeError("paper: dry_run_equity, max_abs_position and fallback.lookback_days must be positive")


def load_paper_config(path: str | Path) -> PaperConfig:
    """Loads and validates configs/paper.yaml."""
    return load_config(path, PaperConfig)
