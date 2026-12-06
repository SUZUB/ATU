"""Writes a seeded synthetic market (tests/synthetic/generators.py) into a bar cache, so every
command can run end to end without keys (FR-22).

python scripts/synthetic_cache.py --kind planted_trend --out runs/synthetic/planted --seed 1
atu2 backtest --data-dir runs/synthetic/planted --all-cached --synthetic --runs-dir runs/synthetic/runs

Bars: open/high/low/close/volume from to_ohlcv, adj_close = close (no corporate actions).
Dates start 2010-01-04, so the default 3000-day market ends in 2021, before the holdout.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atu2.data.cache import BarCache  # noqa: E402
from tests.synthetic.generators import planted_trend, random_walk, regime_switching, to_ohlcv  # noqa: E402

KINDS = {"random_walk": random_walk, "planted_trend": planted_trend, "regime_switching": regime_switching}


def write_synthetic(kind: str, out: Path, *, n_assets: int, n_days: int, seed: int) -> list[str]:
    """Generates the market and writes one Parquet file per asset under <out>/raw/sip/."""
    market = KINDS[kind](n_assets=n_assets, n_days=n_days, seed=seed)
    cache = BarCache(out / "raw" / "sip", "sip")
    for ticker, bars in to_ohlcv(market.prices, seed=seed).items():
        df = bars.copy()
        df["adj_close"] = df["close"]
        cache.write(ticker, df, "sip")
    return cache.tickers()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=sorted(KINDS), default="planted_trend")
    parser.add_argument("--out", required=True, help="cache root to create")
    parser.add_argument("--assets", type=int, default=8)
    parser.add_argument("--days", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    tickers = write_synthetic(args.kind, Path(args.out), n_assets=args.assets, n_days=args.days, seed=args.seed)
    print(f"{args.kind}: {len(tickers)} assets x {args.days} days -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
