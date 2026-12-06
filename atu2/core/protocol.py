"""Typed schema of configs/protocol.yaml: the owner's frozen research decisions (ADRs 0010-0016).

The file is frozen like configs/gate.yaml: its content hash is recorded in
configs/protocol.sha256 and `load_protocol(..., recorded_hash_path)` refuses an edited file.
Every layer may read it (it lives in core): the holdout guard reads `holdout`, the backtest
reads `execution` and `costs`, the feature builder (M4) reads `features`.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from atu2.core.config import load_config, read_yaml
from atu2.core.errors import ConfigTypeError, HashMismatchError
from atu2.core.hashing import hash_config


@dataclass(frozen=True)
class HoldoutProtocol:
    """Frozen holdout: every date on or after `start` (a trading date) is the holdout."""

    boundary_rule: str
    start: str
    unlock_file: str

    @property
    def start_date(self) -> pd.Timestamp:
        """First holdout date (timezone-naive)."""
        return pd.Timestamp(self.start)


@dataclass(frozen=True)
class DirectionProtocol:
    """Main position direction and the variants always reported next to it."""

    main: Literal["long_short", "long_flat"]
    variants: tuple[Literal["long_short", "long_flat"], ...]


@dataclass(frozen=True)
class TieredCosts:
    """
    Tiered cost sensitivity; tier_bps are one-way bps for liquidity thirds (most liquid first).
    Tiers are used only after the owner approves the calibration table into `approval_file`.
    """

    approval_file: str
    rank_by: Literal["median_dollar_volume"]
    tier_bps: tuple[float, float, float]
    calibration: Literal["median_quoted_half_spread"]
    calibration_window_sessions: int


@dataclass(frozen=True)
class CostProtocol:
    """Gate cost (flat bps one-way) and the tiered sensitivity."""

    gate_flat_bps: float
    tiered_sensitivity: TieredCosts
    flag_hard_to_borrow: bool


@dataclass(frozen=True)
class ExecutionProtocol:
    """Timing: signal after the close of t, trade at the open of t+1, open-to-open returns."""

    signal_at: Literal["close_t"]
    trade_at: Literal["open_t_plus_1"]
    returns: Literal["open_to_open"]


@dataclass(frozen=True)
class FeatureSet:
    """A nested feature set: the groups of `extends` (a set name, best_of_ABC or none) plus its own."""

    extends: str | None
    groups: tuple[str, ...]


@dataclass(frozen=True)
class Adoption:
    """Rule for adopting a larger feature set (validation folds only)."""

    metric: Literal["validation_net_sharpe"]
    n_folds: int
    min_fold_wins: int
    ties_go_to: Literal["simpler"]
    f_must_beat_p: bool
    every_set_is_a_trial: bool


@dataclass(frozen=True)
class FeatureProtocol:
    """Feature parameters (all lookbacks in trading days) and the nested sets A, B, C, F, P."""

    vol_norm_ewm_span_days: int
    vol_norm_return_horizons_days: tuple[int, ...]
    macd_pairs_days: tuple[tuple[int, int], ...]
    realised_vol_windows_days: tuple[int, ...]
    range_lookback_days: int
    donchian_windows_days: tuple[int, ...]
    short_return_days: int
    relative_volume_days: int
    xs_momentum_horizon_days: int
    market_ticker: str
    market_vol_days: int
    market_corr_days: int
    swing_lookback_days: int
    fibonacci_levels: tuple[float, ...]
    placebo_levels: tuple[float, ...]
    sets: dict[str, FeatureSet]
    adoption: Adoption
    excluded_indicators: tuple[str, ...]

    def validate(self) -> None:
        """The five sets exist and only extend known sets."""
        if set(self.sets) != {"A", "B", "C", "F", "P"}:
            raise ConfigTypeError(f"features.sets: expected A, B, C, F, P, got {sorted(self.sets)}")
        for name, s in self.sets.items():
            if s.extends is not None and s.extends not in {*self.sets, "best_of_ABC"}:
                raise ConfigTypeError(f"features.sets.{name}: unknown base '{s.extends}'")
        if not self.adoption.min_fold_wins <= self.adoption.n_folds:
            raise ConfigTypeError("features.adoption: min_fold_wins > n_folds")


@dataclass(frozen=True)
class Ensemble:
    """Final ensemble: equal-weight average of the positions of the top-k models."""

    method: Literal["equal_weight_positions"]
    rank_by: Literal["validation_net_sharpe"]
    top_k_min: int
    top_k_max: int
    seeds_per_model: int


@dataclass(frozen=True)
class ModelProtocol:
    """Model candidates, all trained on identical development folds."""

    candidates: tuple[str, ...]
    identical_folds: bool
    ensemble: Ensemble


@dataclass(frozen=True)
class KronosProtocol:
    """Kronos handling: frozen weights, contamination label, shadow mode in paper trading."""

    variant: Literal["small"]
    frozen: bool
    modes: tuple[Literal["features", "zero_shot_forecast"], ...]
    result_label: str
    report_pretraining_data_cutoff: bool
    ensemble_entry: Literal["beats_every_other_candidate_in_every_fold"]
    paper_trading: Literal["shadow_until_earned_on_new_data"]


@dataclass(frozen=True)
class Protocol:
    """configs/protocol.yaml."""

    version: int
    decided: str
    holdout: HoldoutProtocol
    direction: DirectionProtocol
    costs: CostProtocol
    execution: ExecutionProtocol
    features: FeatureProtocol
    models: ModelProtocol
    kronos: KronosProtocol


def protocol_hash(path: str | Path) -> str:
    """Hash of the protocol's parsed content (independent of formatting and line endings)."""
    return hash_config(read_yaml(path))


def load_protocol(path: str | Path, recorded_hash_path: str | Path | None = None) -> Protocol:
    """Loads configs/protocol.yaml; with `recorded_hash_path`, refuses a file whose hash changed."""
    if recorded_hash_path is not None:
        expected = Path(recorded_hash_path).read_text(encoding="utf-8").split()[0]
        actual = protocol_hash(path)
        if actual != expected:
            raise HashMismatchError(f"{path}: content hash {actual} != recorded {expected}")
    return load_config(path, Protocol)
