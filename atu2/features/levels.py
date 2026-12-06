"""Price-range features (ADR 0014 sets B, F, P). Adjusted prices up to t only.

- range distance: log(p / max_n p) and log(p / min_n p), each divided by vol x sqrt(n)
- Donchian position over w days: 2 (p - min_w) / (max_w - min_w) - 1, in [-1, 1]
- swing over n days (the fixed rule of ADR 0014): H = highest adjusted high, L = lowest adjusted
  low; direction +1 if H came after L, else -1; position (p - L) / (H - L)
- levels: for each level x, level price H - x (H - L) on an up swing, L + x (H - L) on a down
  swing; feature = (p - level price) / (H - L); plus the signed distance to the nearest level
"""

import numpy as np
import pandas as pd


def range_distance(adj_close: pd.DataFrame, vol: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(distance to the n-day high, distance to the n-day low), in vol units."""
    scale = vol * np.sqrt(n)
    hi = adj_close.rolling(n, min_periods=n).max()
    lo = adj_close.rolling(n, min_periods=n).min()
    return np.log(adj_close / hi) / scale, np.log(adj_close / lo) / scale


def donchian_position(adj_close: pd.DataFrame, w: int) -> pd.DataFrame:
    """Position inside the w-day closing range, in [-1, 1] (0 when the range is flat)."""
    hi = adj_close.rolling(w, min_periods=w).max()
    lo = adj_close.rolling(w, min_periods=w).min()
    width = (hi - lo).replace(0.0, np.nan)
    out: pd.DataFrame = (2.0 * (adj_close - lo) / width - 1.0).where(width.notna(), 0.0).where(hi.notna())
    return out


def _last_argmax(a: np.ndarray) -> float:
    return float(len(a) - 1 - np.argmax(a[::-1]))


def _last_argmin(a: np.ndarray) -> float:
    return float(len(a) - 1 - np.argmin(a[::-1]))


def swing(adj_high: pd.DataFrame, adj_low: pd.DataFrame, adj_close: pd.DataFrame, n: int) -> dict[str, pd.DataFrame]:
    """H, L, direction (+1 up, -1 down) and position (p - L) / (H - L) over the last n days."""
    hi = adj_high.rolling(n, min_periods=n)
    lo = adj_low.rolling(n, min_periods=n)
    h, low = hi.max(), lo.min()
    t_h = hi.apply(_last_argmax, raw=True)
    t_l = lo.apply(_last_argmin, raw=True)
    direction = pd.DataFrame(np.where(t_h > t_l, 1.0, -1.0), index=h.index, columns=h.columns).where(h.notna())
    width = (h - low).replace(0.0, np.nan)
    return {"high": h, "low": low, "direction": direction, "position": (adj_close - low) / width}


def level_distances(
    sw: dict[str, pd.DataFrame], adj_close: pd.DataFrame, levels: tuple[float, ...]
) -> dict[str, pd.DataFrame]:
    """Signed distance of the close to each retracement level, and to the nearest one, in range units."""
    h, low, up = sw["high"], sw["low"], sw["direction"] > 0
    width = (h - low).replace(0.0, np.nan)
    out: dict[str, pd.DataFrame] = {}
    for x in levels:
        price = (h - x * (h - low)).where(up, low + x * (h - low))
        out[f"level_{x:g}"] = (adj_close - price) / width
    stack = np.stack([v.to_numpy() for v in out.values()])
    idx = np.nanargmin(np.where(np.isnan(stack), np.inf, np.abs(stack)), axis=0)
    nearest = np.take_along_axis(stack, idx[None], axis=0)[0]
    out["level_nearest"] = pd.DataFrame(nearest, index=adj_close.index, columns=adj_close.columns)
    return out
