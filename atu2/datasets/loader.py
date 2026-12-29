"""Development-data loader: cached bars before the holdout, validated, as a PriceFrame (FR-07).

Rows on or after the holdout start are never loaded (BarCache.read(before=...)). Validation
(atu2.data.validators) runs on the loaded development rows only; any error-level finding
stops the run unless the move is approved in configs/data.yaml (CLAUDE.md: stop when data
validation fails).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from atu2.core.errors import DataError, HoldoutAccessError
from atu2.core.types import PriceFrame
from atu2.data.cache import BarCache
from atu2.data.settings import ValidationSettings
from atu2.data.universe import build_price_frame
from atu2.data.validators import Finding, findings
from atu2.datasets.holdout_guard import HoldoutGuard


@dataclass(frozen=True)
class DevelopmentData:
    """Validated development prices and the validation findings (warnings only when returned)."""

    prices: PriceFrame
    findings: tuple[Finding, ...]


def load_development(
    cache: BarCache,
    tickers: Sequence[str],
    guard: HoldoutGuard,
    validation: ValidationSettings,
    warm_up_days: int,
) -> DevelopmentData:
    """Reads, validates and aligns development bars; raises DataError on missing data or errors."""
    bars = {}
    found: list[Finding] = []
    for t in tickers:
        df = cache.read(t, before=guard.development_end)
        if df is None or len(df) == 0:
            raise DataError(f"{t}: no cached development data in {cache.root}")
        guard.check_dates(df.index)
        found += findings(t, df, validation)
        bars[t] = df
    errors = [f for f in found if f.severity == "error"]
    if errors:
        listing = "; ".join(f"{f.ticker} {f.check}: {f.message}" for f in errors[:10])
        more = f" (+{len(errors) - 10} more)" if len(errors) > 10 else ""
        raise DataError(f"development data failed validation: {listing}{more}")
    return DevelopmentData(build_price_frame(bars, warm_up_days), tuple(found))


def load_final(
    cache: BarCache,
    tickers: Sequence[str],
    guard: HoldoutGuard,
    validation: ValidationSettings,
    warm_up_days: int,
) -> DevelopmentData:
    """
    Development and holdout bars for `atu2 evaluate --final` only (M5b). Raises HoldoutAccessError
    unless the guard was opened with the owner's unlock file (HoldoutGuard.open_for_final).
    """
    if not guard.final:
        raise HoldoutAccessError("holdout bars are read only by `atu2 evaluate --final` with the unlock file")
    bars = {}
    found: list[Finding] = []
    for t in tickers:
        df = cache.read(t)
        if df is None or len(df) == 0 or df.index.max() < guard.start:
            raise DataError(f"{t}: no cached holdout data in {cache.root}")
        found += findings(t, df, validation)
        bars[t] = df
    errors = [f for f in found if f.severity == "error"]
    if errors:
        listing = "; ".join(f"{f.ticker} {f.check}: {f.message}" for f in errors[:10])
        raise DataError(f"final data failed validation: {listing}")
    return DevelopmentData(build_price_frame(bars, warm_up_days), tuple(found))
