"""Synthetic markets as PriceFrames and bar caches, through the same path real data takes."""

from pathlib import Path

import pandas as pd

from atu2.core.types import PriceFrame
from atu2.data.cache import BarCache
from atu2.data.universe import build_price_frame
from tests.synthetic.generators import SyntheticMarket, to_ohlcv


def market_bars(market: SyntheticMarket, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Consistent OHLCV bars with adj_close = close (no corporate actions)."""
    out = {}
    for ticker, bars in to_ohlcv(market.prices, seed=seed).items():
        df = bars.copy()
        df["adj_close"] = df["close"]
        df.index = pd.DatetimeIndex(df.index, name="date")
        out[ticker] = df
    return out


def market_frame(market: SyntheticMarket, warm_up_days: int = 252, seed: int = 0) -> PriceFrame:
    """PriceFrame of a synthetic market."""
    return build_price_frame(market_bars(market, seed), warm_up_days)


def write_cache(market: SyntheticMarket, root: Path, seed: int = 0) -> BarCache:
    """Writes the market into <root>/raw/sip as a bar cache."""
    cache = BarCache(root / "raw" / "sip", "sip")
    for ticker, df in market_bars(market, seed).items():
        cache.write(ticker, df, "sip")
    return cache
