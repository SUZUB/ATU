"""Seeded trainer with early stopping on a held-back slice of the training window (FR-11, ADR 0019).

The Sharpe ratio used for stopping comes from the loss module's tensor functions with every
penalty off (net Sharpe at the plan's cost and borrow), on the early-stopping dates only; the
validation fold is never seen here.

Data (all numpy, development dates only):
    x       standardised features (dates, assets, features), NaN where undefined
    usable  bool (dates, assets): tradable, features defined, vol defined
    lev     min(vol_target / vol, max_vol_scale) (dates, assets)
    ret     forward open-to-open return (dates, assets), NaN where unknown
    bench   long-only (1/N over tradable assets) forward return (dates,)
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from atu2.core.plan import TrainingPlan
from atu2.datasets.windows import windows
from atu2.models.losses import LossWeights, net_returns, portfolio_loss, portfolio_weights, sharpe
from atu2.training.seeds import seed_everything

F32 = npt.NDArray[np.float32]
PREDICT_CHUNK_DATES = 64


@dataclass(frozen=True)
class TrainData:
    """Model inputs and targets on the development dates (see module docstring)."""

    x: F32
    usable: npt.NDArray[np.bool_]
    lev: F32
    ret: F32
    bench: F32


@dataclass
class TrainResult:
    """Best epoch, its early-stopping net Sharpe, the history and the trained model (best weights)."""

    model: nn.Module
    best_epoch: int
    best_es_sharpe: float
    history: list[dict[str, float]] = field(default_factory=list)


def _tensors(d: TrainData, idx: npt.NDArray[np.int64], window: int) -> tuple[torch.Tensor, ...]:
    xw = torch.from_numpy(windows(d.x, idx, window))
    known = d.usable[idx] & np.isfinite(d.ret[idx])
    return (
        xw,
        torch.from_numpy(known),
        torch.from_numpy(np.nan_to_num(d.lev[idx])),
        torch.from_numpy(np.nan_to_num(d.ret[idx])),
        torch.from_numpy(np.nan_to_num(d.bench[idx])),
    )


def predict(model: nn.Module, d: TrainData, idx: npt.NDArray[np.int64]) -> F32:
    """Positions (len(idx), assets) in eval mode; NaN where the asset is not usable."""
    window = int(getattr(model, "window_days", 1))
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(idx), PREDICT_CHUNK_DATES):
            chunk = idx[a : a + PREDICT_CHUNK_DATES]
            mask = torch.from_numpy(d.usable[chunk])
            z = model(torch.from_numpy(windows(d.x, chunk, window)), mask).numpy()
            out.append(np.where(d.usable[chunk], z, np.nan).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, d.x.shape[1]), dtype=np.float32)


def slice_sharpe(z: F32, d: TrainData, idx: npt.NDArray[np.int64], lw: LossWeights) -> float:
    """Net Sharpe (cost and borrow, no penalties) of positions z on contiguous dates idx."""
    known = d.usable[idx] & np.isfinite(d.ret[idx]) & np.isfinite(z)
    zt = torch.from_numpy(np.nan_to_num(z))[None]
    w = portfolio_weights(
        zt, torch.from_numpy(np.nan_to_num(d.lev[idx]))[None], torch.from_numpy(known)[None], lw.max_gross
    )
    net, _ = net_returns(w, torch.from_numpy(np.nan_to_num(d.ret[idx]))[None] * torch.from_numpy(known)[None], lw)
    return float(sharpe(net.reshape(-1)))


def train(
    make_model: Callable[[], nn.Module],
    d: TrainData,
    fit_idx: npt.NDArray[np.int64],
    es_idx: npt.NDArray[np.int64],
    tp: TrainingPlan,
    *,
    lw: LossWeights,
    seed: int,
    log: Callable[[str], None] | None = None,
) -> TrainResult:
    """Trains a fresh model on fit_idx, keeps the weights of the best early-stopping epoch."""
    rng = seed_everything(seed, tp.torch_threads)
    model = make_model()
    window = int(getattr(model, "window_days", 1))
    opt = torch.optim.Adam(model.parameters(), lr=tp.learning_rate, weight_decay=tp.weight_decay)
    no_penalty = LossWeights(lw.cost, lw.borrow_per_year, 0.0, 0.0, lw.max_gross)
    best = TrainResult(copy.deepcopy(model), 0, float("-inf"))
    stale = 0
    for epoch in range(1, tp.max_epochs + 1):
        model.train()
        offset = int(rng.integers(0, tp.block_days))
        starts = np.arange(offset, len(fit_idx) - tp.block_days + 1, tp.block_days)
        rng.shuffle(starts)
        losses = []
        for s in range(0, len(starts), tp.blocks_per_step):
            blocks = np.stack([fit_idx[a : a + tp.block_days] for a in starts[s : s + tp.blocks_per_step]])
            k, t = blocks.shape
            xw, known, lev, ret, bench = _tensors(d, blocks.reshape(-1), window)
            z = model(xw, known).reshape(k, t, -1)
            loss = portfolio_loss(
                z,
                lev=lev.reshape(k, t, -1),
                ret=ret.reshape(k, t, -1),
                mask=known.reshape(k, t, -1),
                bench=bench.reshape(k, t),
                lw=lw,
            )
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), tp.grad_clip_norm)
            opt.step()
            losses.append(float(loss.detach()))
        es = slice_sharpe(predict(model, d, es_idx), d, es_idx, no_penalty)
        best_now = es > best.best_es_sharpe
        best.history.append(
            {"epoch": epoch, "loss": float(np.mean(losses)) if losses else float("nan"), "es_sharpe": es}
        )
        if log is not None:
            log(f"epoch {epoch}: loss {best.history[-1]['loss']:.3f}, early-stopping Sharpe {es:.2f}")
        if best_now:
            best.model, best.best_epoch, best.best_es_sharpe, stale = copy.deepcopy(model), epoch, es, 0
        else:
            stale += 1
            if stale >= tp.patience:
                break
    best.model.eval()
    return best
