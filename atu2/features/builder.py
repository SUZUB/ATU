"""Feature builder: the nested sets A, B, C, F and P of ADR 0014 (FR-04, FR-06).

`build_features(prices, fp, set_name, adopted_base)` returns a FeaturePanel: values (dates,
assets, features) with the names and each feature's declared lookback (feature_spec). Every
value at t uses data up to the close of t; truncating data after t leaves earlier values
unchanged (T-LEAK-1). Values are raw (not standardised): scalers are fitted per fold on
training rows only (atu2.datasets.scalers).

Groups (all lookbacks in trading days; "vol" = EWM vol, span vol_norm_ewm_span_days):
    vol_norm_returns   r(t-h, t) / (vol sqrt(h)) for each horizon
    macd               Baz et al. response per pair (atu2.features.macd)
    realised_vol       annualised rolling vol per window
    range_distance     to the range_lookback high and low, vol units
    donchian_position  per window, in [-1, 1]
    short_return       short_return_days vol-normalised return
    relative_volume    log((volume + 1) / (mean volume over the window + 1))
    xs_momentum_rank   rank of the xs horizon vol-normalised return among tradable assets
    market_vol         realised vol of the market ticker (same for every asset)
    market_corr        rolling correlation of daily returns with the market ticker
    swing              direction and position over swing_lookback_days
    retracement_levels distances to the Fibonacci levels and the nearest one
    placebo_levels     the same with the placebo levels
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from atu2.core.errors import ConfigError
from atu2.core.protocol import FeatureProtocol
from atu2.core.types import PriceFrame
from atu2.features.levels import donchian_position, level_distances, range_distance, swing
from atu2.features.macd import macd_response
from atu2.features.ranks import cross_sectional_rank, rolling_market_corr
from atu2.features.returns import daily_vol, realised_vol, vol_normalised_return

MACD_PRICE_STD_DAYS = 63  # Baz et al., the same as the MACD baseline (configs/backtest.yaml)
MACD_SIGNAL_STD_DAYS = 252
BASE_SETS = ("A", "B", "C")


@dataclass(frozen=True)
class FeatureSpec:
    """One feature: name, group and declared lookback (trading days of history it needs)."""

    name: str
    group: str
    lookback_days: int


@dataclass(frozen=True)
class FeaturePanel:
    """values[t, i, k] = feature k of asset i at date t (NaN where undefined)."""

    dates: pd.DatetimeIndex
    tickers: list[str]
    specs: tuple[FeatureSpec, ...]
    values: npt.NDArray[np.float64]

    @property
    def names(self) -> list[str]:
        """Feature names in column order."""
        return [s.name for s in self.specs]

    @property
    def max_lookback(self) -> int:
        """Longest declared lookback (trading days)."""
        return max(s.lookback_days for s in self.specs)


def set_groups(fp: FeatureProtocol, set_name: str, adopted_base: str | None = None) -> tuple[str, ...]:
    """Groups of a set, base first; F and P need the adopted base (one of A, B, C)."""
    if set_name not in fp.sets:
        raise ConfigError(f"unknown feature set '{set_name}'")
    s = fp.sets[set_name]
    if s.extends is None:
        return s.groups
    base = s.extends
    if base == "best_of_ABC":
        if adopted_base not in BASE_SETS:
            raise ConfigError(f"set {set_name} needs the adopted base (one of {BASE_SETS}), got {adopted_base!r}")
        base = adopted_base
    return set_groups(fp, base, adopted_base) + s.groups


def _group(
    name: str, prices: PriceFrame, fp: FeatureProtocol, cache: dict[str, pd.DataFrame]
) -> list[tuple[FeatureSpec, pd.DataFrame]]:
    p = prices.adj_close
    vol = cache["vol"]
    span = fp.vol_norm_ewm_span_days
    if name == "vol_norm_returns":
        return [
            (FeatureSpec(f"ret_{h}", name, h + span), vol_normalised_return(p, vol, h))
            for h in fp.vol_norm_return_horizons_days
        ]
    if name == "macd":
        return [
            (
                FeatureSpec(f"macd_{a}_{b}", name, max(b, MACD_PRICE_STD_DAYS) + MACD_SIGNAL_STD_DAYS),
                macd_response(p, a, b, MACD_PRICE_STD_DAYS, MACD_SIGNAL_STD_DAYS),
            )
            for a, b in fp.macd_pairs_days
        ]
    if name == "realised_vol":
        return [(FeatureSpec(f"rvol_{w}", name, w + 1), realised_vol(p, w)) for w in fp.realised_vol_windows_days]
    if name == "range_distance":
        n = fp.range_lookback_days
        hi, lo = range_distance(p, vol, n)
        return [
            (FeatureSpec(f"dist_high_{n}", name, max(n, span + 1)), hi),
            (FeatureSpec(f"dist_low_{n}", name, max(n, span + 1)), lo),
        ]
    if name == "donchian_position":
        return [(FeatureSpec(f"donchian_{w}", name, w), donchian_position(p, w)) for w in fp.donchian_windows_days]
    if name == "short_return":
        h = fp.short_return_days
        return [(FeatureSpec(f"ret_short_{h}", name, h + span), vol_normalised_return(p, vol, h))]
    if name == "relative_volume":
        w = fp.relative_volume_days
        v = prices.volume
        rel = pd.DataFrame(
            np.log((v + 1.0) / (v.rolling(w, min_periods=w).mean() + 1.0)), index=v.index, columns=v.columns
        )
        return [(FeatureSpec(f"rel_volume_{w}", name, w), rel)]
    if name == "xs_momentum_rank":
        h = fp.xs_momentum_horizon_days
        score = vol_normalised_return(p, vol, h)
        return [(FeatureSpec(f"xs_rank_{h}", name, h + span), cross_sectional_rank(score, prices.tradable))]
    if name == "market_vol":
        m = fp.market_ticker
        if m not in p.columns:
            raise ConfigError(f"market ticker {m} is not among the assets")
        mv = realised_vol(p[[m]], fp.market_vol_days)[m]
        frame = pd.DataFrame(np.repeat(mv.to_numpy()[:, None], p.shape[1], axis=1), index=p.index, columns=p.columns)
        return [(FeatureSpec(f"market_vol_{fp.market_vol_days}", name, fp.market_vol_days + 1), frame)]
    if name == "market_corr":
        w = fp.market_corr_days
        return [(FeatureSpec(f"market_corr_{w}", name, w + 1), rolling_market_corr(p, fp.market_ticker, w))]
    if name in ("swing", "retracement_levels", "placebo_levels"):
        n = fp.swing_lookback_days
        if "swing" not in cache:
            f = prices.adj_close / prices.close
            cache.update({f"swing_{k}": v for k, v in swing(prices.high * f, prices.low * f, p, n).items()})
            cache["swing"] = cache["swing_high"]
        sw = {k: cache[f"swing_{k}"] for k in ("high", "low", "direction", "position")}
        if name == "swing":
            return [
                (FeatureSpec(f"swing_direction_{n}", name, n), sw["direction"]),
                (FeatureSpec(f"swing_position_{n}", name, n), sw["position"]),
            ]
        levels = fp.fibonacci_levels if name == "retracement_levels" else fp.placebo_levels
        prefix = "fib" if name == "retracement_levels" else "placebo"
        return [(FeatureSpec(f"{prefix}_{k}", name, n), v) for k, v in level_distances(sw, p, levels).items()]
    raise ConfigError(f"unknown feature group '{name}'")


def build_features(
    prices: PriceFrame, fp: FeatureProtocol, set_name: str, adopted_base: str | None = None
) -> FeaturePanel:
    """The features of `set_name` for every date and asset (NaN where not yet defined or not tradable)."""
    cache: dict[str, pd.DataFrame] = {"vol": daily_vol(prices.adj_close, fp.vol_norm_ewm_span_days)}
    specs: list[FeatureSpec] = []
    frames: list[pd.DataFrame] = []
    for g in set_groups(fp, set_name, adopted_base):
        for spec, frame in _group(g, prices, fp, cache):
            specs.append(spec)
            frames.append(frame.where(prices.tradable))
    values = np.stack([f.to_numpy(dtype=float) for f in frames], axis=-1)
    values[~np.isfinite(values)] = np.nan
    return FeaturePanel(prices.dates, list(prices.tickers), tuple(specs), values)
