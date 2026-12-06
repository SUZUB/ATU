"""Cost-tier calibration (ADR 0012): median quoted half-spread, liquidity tiers, borrow flags.

Tiers by rule: assets are ranked by median dollar volume (close x volume) over the
protocol's calibration window (the last `sessions` complete sessions), most liquid first,
and cut into thirds: tier = 1 + floor(3 * rank / n), so 1 = most liquid third (1 bp),
2 = middle (2 bps), 3 = thinnest third (5 bps); the bps come from configs/protocol.yaml.

Calibration evidence: the median quoted half-spread in bps, (ask - bid) / (ask + bid) x 10 000,
from Alpaca historical quotes sampled at fixed New York times (configs/data.yaml `spreads`).
Borrow flags come from Alpaca's asset endpoint (`shortable`, `easy_to_borrow`): a fund is
flagged as likely hard to borrow when it is not shortable or not easy to borrow.

Liquidity exception (ADR 0012, owner's decision 3): the window is the latest 60 sessions,
which lie in the holdout period. Only close x volume (for ranking) and quotes are read, never
returns,
and only through BarCache.read_dollar_volume (the audited path). Nothing here is used until the owner approves the table
into configs/cost_tiers.yaml.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from atu2.core.calendars import trading_days
from atu2.core.credentials import AlpacaCredentials
from atu2.core.errors import DataSourceError, RateLimitError
from atu2.data.alpaca_client import NY_TZ, HttpClient, requests_client
from atu2.data.settings import SpreadSettings


def half_spread_bps(bids: np.ndarray, asks: np.ndarray) -> np.ndarray:
    """Quoted half-spread over mid, in bps, for valid quotes (0 < bid < ask)."""
    b = np.asarray(bids, dtype=float)
    a = np.asarray(asks, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0) & (a > b)
    out: np.ndarray = (a[ok] - b[ok]) / (a[ok] + b[ok]) * 10_000.0
    return out


def assign_tiers(dollar_volume: pd.Series) -> pd.Series:
    """Tier 1/2/3 by thirds of median dollar volume, most liquid first (ties: ticker order)."""
    order = dollar_volume.sort_values(ascending=False, kind="mergesort")
    n = len(order)
    tiers = [1 + (3 * i) // n for i in range(n)]
    return pd.Series(tiers, index=order.index, name="tier").reindex(dollar_volume.index)


def sample_windows(
    last_session: pd.Timestamp, sessions: int, s: SpreadSettings
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) UTC windows: every n-th of the last `sessions` sessions, at each sample time."""
    days = trading_days(last_session - pd.Timedelta(days=int(sessions * 1.6) + 10), last_session)[-sessions:]
    out = []
    for d in days[:: -s.every_n_sessions][::-1]:
        for t in s.sample_times:
            start = pd.Timestamp(f"{pd.Timestamp(d).date()} {t}").tz_localize(NY_TZ).tz_convert("UTC")
            out.append((start, start + pd.Timedelta(seconds=s.sample_seconds)))
    return out


@dataclass
class AlpacaQuoteClient:
    """Reads Alpaca historical quotes and asset flags (read-only GETs; keys only in headers)."""

    credentials: AlpacaCredentials
    settings: SpreadSettings
    feed: str = "sip"
    pause_seconds: float = 0.35
    max_retries: int = 6
    http: HttpClient | None = None
    sleep: Callable[[float], None] = time.sleep
    requests_made: int = field(default=0)

    def _get(self, url: str, params: dict[str, Any]) -> Any:
        http = self.http or requests_client()
        headers = {"APCA-API-KEY-ID": self.credentials.key_id, "APCA-API-SECRET-KEY": self.credentials.secret}
        for attempt in range(self.max_retries + 1):
            resp = http.get(url, headers=headers, params=params, timeout=30)
            self.requests_made += 1
            if int(resp.status_code) == 429:
                if attempt == self.max_retries:
                    break
                self.sleep(min(2.0 ** (attempt + 1), 30.0))
                continue
            if int(resp.status_code) != 200:
                raise DataSourceError(
                    f"HTTP {resp.status_code} from {url.split('?', maxsplit=1)[0]}: {str(resp.text)[:200]}"
                )
            if self.pause_seconds:
                self.sleep(self.pause_seconds)
            return resp.json()
        raise RateLimitError(f"still rate-limited after {self.max_retries} retries")

    def half_spreads(self, symbol: str, windows: list[tuple[pd.Timestamp, pd.Timestamp]]) -> np.ndarray:
        """Half-spreads (bps) of every valid quote in the sampled windows."""
        url = self.settings.quotes_url.format(symbol=symbol)
        parts = []
        for start, end in windows:
            payload = self._get(
                url,
                {
                    "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "limit": self.settings.quotes_per_request,
                    "feed": self.feed,
                },
            )
            quotes = (payload or {}).get("quotes") or []
            if quotes:
                parts.append(
                    half_spread_bps(
                        np.array([q.get("bp", np.nan) for q in quotes]), np.array([q.get("ap", np.nan) for q in quotes])
                    )
                )
        return np.concatenate(parts) if parts else np.array([], dtype=float)

    def borrow_flags(self, symbol: str) -> dict[str, bool | None]:
        """{'shortable', 'easy_to_borrow'} from the asset endpoint (None when absent)."""
        payload = self._get(self.settings.assets_url.format(symbol=symbol), {}) or {}
        return {"shortable": payload.get("shortable"), "easy_to_borrow": payload.get("easy_to_borrow")}


def calibration_table(
    dollar_volume: pd.Series,
    spreads: dict[str, np.ndarray],
    borrow: dict[str, dict[str, bool | None]],
    tier_bps: tuple[float, float, float],
) -> pd.DataFrame:
    """One row per ticker: median $ volume, tier, tier bps, median and p90 half-spread, quote count, borrow flags."""
    tiers = assign_tiers(dollar_volume)
    rows = []
    for t in dollar_volume.index:
        hs = spreads.get(t, np.array([]))
        flags = borrow.get(t, {})
        shortable, etb = flags.get("shortable"), flags.get("easy_to_borrow")
        rows.append(
            {
                "ticker": t,
                "median_dollar_volume": float(dollar_volume[t]),
                "tier": int(tiers[t]),
                "tier_bps": tier_bps[int(tiers[t]) - 1],
                "median_half_spread_bps": float(np.median(hs)) if len(hs) else float("nan"),
                "p90_half_spread_bps": float(np.percentile(hs, 90)) if len(hs) else float("nan"),
                "quotes": len(hs),
                "shortable": shortable,
                "easy_to_borrow": etb,
                "hard_to_borrow_flag": shortable is False or etb is False,
            }
        )
    return pd.DataFrame(rows).set_index("ticker").sort_values(["tier", "median_dollar_volume"], ascending=[True, False])


def tier_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per tier: members, median and max of the median half-spreads, and whether tier bps covers the median."""
    g = table.groupby("tier")
    out = pd.DataFrame(
        {
            "members": g.size(),
            "tier_bps": g["tier_bps"].first(),
            "median_half_spread_bps": g["median_half_spread_bps"].median(),
            "max_half_spread_bps": g["median_half_spread_bps"].max(),
        }
    )
    out["tier_bps_covers_median"] = out["tier_bps"] >= out["median_half_spread_bps"]
    return out
