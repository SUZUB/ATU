"""Kronos-small, frozen (ADR 0016, ADR 0019): one deterministic pass per (date, asset).

For every date t and asset with `context_days` complete sessions ending at t, the window of
adjusted open, high, low, close, volume and amount (volume x mean adjusted price) is normalised
as the Kronos predictor does (window mean and std, clipped at `clip`), tokenised, and passed
through the frozen transformer with calendar stamps (minute 0, hour 0, weekday, day, month).
Two outputs:
- embedding: the last token's context vector (d_model = 512), the "features" mode;
- forecast: a greedy one-step decode (argmax s1 then s2 token), de-normalised, as the return
  forecast close_{t+1} / close_t - 1, the "zero_shot_forecast" mode.
Both use data up to the close of t only; for a one-step forecast the next date's stamp is not
used by the model, so no date after t is needed.

The Kronos code and weights are third-party (MIT), pinned in configs/experiment_plan.yaml and
downloaded to data/external/ (not in the repository). The tests use a stand-in module with the
same interface. Every result built on this module carries the label
"possible pretraining contamination".
"""

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from atu2.core.errors import ContractError
from atu2.core.types import PriceFrame
from atu2.data.returns import adjusted_open

CONTAMINATION_LABEL = "possible pretraining contamination"
PRICE_FIELDS = 6  # open, high, low, close, volume, amount


@dataclass(frozen=True)
class KronosOutputs:
    """Per date and asset: embedding (dates, assets, d) float16 and forecast return (dates, assets)."""

    dates: pd.DatetimeIndex
    tickers: list[str]
    embedding: npt.NDArray[np.float16]
    forecast: npt.NDArray[np.float32]
    meta: dict[str, Any]

    def save(self, path: str | Path) -> None:
        """Writes one compressed .npz file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dates=np.array([d.strftime("%Y-%m-%d") for d in self.dates]),
            tickers=np.array(self.tickers),
            embedding=self.embedding,
            forecast=self.forecast,
            meta=np.array([repr(sorted(self.meta.items()))]),
        )

    @classmethod
    def load(cls, path: str | Path) -> "KronosOutputs":
        """Reads a file written by `save`."""
        with np.load(path, allow_pickle=False) as z:
            meta_text = str(z["meta"][0])
            return cls(
                dates=pd.DatetimeIndex(pd.to_datetime(z["dates"])),
                tickers=[str(t) for t in z["tickers"]],
                embedding=z["embedding"],
                forecast=z["forecast"],
                meta={"repr": meta_text},
            )


def kronos_frame(prices: PriceFrame) -> dict[str, npt.NDArray[np.float64]]:
    """Adjusted OHLC, volume and amount per field, each (dates, assets)."""
    f = prices.adj_close / prices.close
    o = adjusted_open(prices)
    h, lo, c = prices.high * f, prices.low * f, prices.adj_close
    amount = prices.volume * (o + h + lo + c) / 4.0
    return {
        k: v.to_numpy(dtype=float)
        for k, v in (("o", o), ("h", h), ("l", lo), ("c", c), ("v", prices.volume), ("a", amount))
    }


def normalise_window(
    x: npt.NDArray[np.float64], clip: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The Kronos predictor's normalisation of windows (batch, time, 6): (x - mean) / (std + 1e-5), clipped."""
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return np.clip((x - mean) / (std + 1e-5), -clip, clip), mean, std


def calendar_stamps(dates: pd.DatetimeIndex) -> npt.NDArray[np.float32]:
    """Kronos time features per date: minute, hour, weekday, day, month (daily bars: 0, 0, ...)."""
    return np.stack(
        [np.zeros(len(dates)), np.zeros(len(dates)), dates.day_of_week, dates.day, dates.month], axis=1
    ).astype(np.float32)


def load_kronos(code_dir: str | Path, tokenizer_dir: str | Path, model_dir: str | Path) -> tuple[Any, Any]:
    """Imports the pinned Kronos code from `code_dir` and loads the frozen tokenizer and model (eval mode)."""
    code = str(Path(code_dir).resolve())
    if code not in sys.path:
        sys.path.insert(0, code)
    mod = importlib.import_module("model")
    tokenizer = mod.KronosTokenizer.from_pretrained(str(tokenizer_dir)).eval()
    model = mod.Kronos.from_pretrained(str(model_dir)).eval()
    for p in list(tokenizer.parameters()) + list(model.parameters()):
        p.requires_grad_(False)
    return tokenizer, model


@torch.no_grad()
def kronos_step(tokenizer: Any, model: Any, x: torch.Tensor, stamp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    One deterministic pass on normalised windows x (batch, time, 6) with stamps (batch, time, 5):
    (last-token context (batch, d), greedy one-step forecast in normalised units (batch, 6)).
    """
    s1, s2 = tokenizer.encode(x, half=True)
    s1_logits, context = model.decode_s1(s1, s2, stamp)
    next_s1 = s1_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    s2_logits = model.decode_s2(context, next_s1)
    next_s2 = s2_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    decoded = tokenizer.decode([torch.cat([s1, next_s1], dim=1), torch.cat([s2, next_s2], dim=1)], half=True)
    return context[:, -1, :], decoded[:, -1, :]


def compute_kronos_outputs(
    prices: PriceFrame,
    tokenizer: Any,
    model: Any,
    *,
    context_days: int,
    clip: float,
    batch_size: int = 256,
    meta: dict[str, Any] | None = None,
    progress: Any = None,
    only_index: list[int] | None = None,
) -> KronosOutputs:
    """
    Embedding and greedy forecast for every (date, asset) with a complete window ending at that date
    (only at the date indices in `only_index` when given; other rows stay NaN).
    """
    fields = kronos_frame(prices)
    cube = np.stack([fields[k] for k in ("o", "h", "l", "c", "v", "a")], axis=-1)  # dates, assets, 6
    n_dates, n_assets, _ = cube.shape
    stamps = calendar_stamps(prices.dates)
    jobs = [
        (i, j)
        for i in (
            range(context_days - 1, n_dates) if only_index is None else [k for k in only_index if k >= context_days - 1]
        )
        for j in range(n_assets)
        if np.isfinite(cube[i - context_days + 1 : i + 1, j]).all()
    ]
    d_model = int(getattr(model, "d_model", 0)) or 1
    emb = np.full((n_dates, n_assets, d_model), np.nan, dtype=np.float16)
    fc = np.full((n_dates, n_assets), np.nan, dtype=np.float32)
    for b in range(0, len(jobs), batch_size):
        chunk = jobs[b : b + batch_size]
        win = np.stack([cube[i - context_days + 1 : i + 1, j] for i, j in chunk])
        st = np.stack([stamps[i - context_days + 1 : i + 1] for i, _ in chunk])
        xn, mean, std = normalise_window(win, clip)
        ctx, pred = kronos_step(tokenizer, model, torch.from_numpy(xn.astype(np.float32)), torch.from_numpy(st))
        if ctx.shape[-1] != d_model:
            raise ContractError(f"kronos: context width {ctx.shape[-1]} != model d_model {d_model}")
        close_hat = pred[:, 3].double().numpy() * (std[:, 0, 3] + 1e-5) + mean[:, 0, 3]
        last_close = win[:, -1, 3]
        for k, (i, j) in enumerate(chunk):
            emb[i, j] = ctx[k].numpy().astype(np.float16)
            fc[i, j] = np.float32(close_hat[k] / last_close[k] - 1.0)
        if progress is not None:
            progress(min(b + batch_size, len(jobs)), len(jobs))
    return KronosOutputs(prices.dates, list(prices.tickers), emb, fc, dict(meta or {}))
