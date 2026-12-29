"""Portfolio Sharpe loss with cost, borrow, turnover and long-only-correlation terms (FR-10, ADR 0019).

Inputs per step, for K blocks of T contiguous dates and N assets:
    z     positions in [-1, 1]                  (K, T, N)
    lev   min(vol_target / vol, max_vol_scale)  (K, T, N)
    ret   forward return of the position        (K, T, N)   (open t+1 -> open t+2)
    mask  asset usable at that date             (K, T, N)   (bool)
    bench long-only portfolio return            (K, T)
Weights follow the backtest exactly: w = z lev / N_t on usable assets, scaled down per date so
that sum |w| <= max_gross. Then, per date,
    gross  = sum_i w r;  cost = c sum_i |w_t - w_t-1| (within a block);  borrow = b/252 sum_i max(-w, 0)
    net    = gross - cost - borrow
    L = -sqrt(252) mean(net) / std(net) + lambda_turn mean|z_t - z_t-1| + lambda_corr |corr(gross, bench)|
With c = b = lambda_turn = lambda_corr = 0 and no cap, L is minus the plain Sharpe of the
vol-scaled portfolio (the papers' loss). Units: c and b as fractions (bps / 10 000).

Optional terms from the reference papers, OFF by default and not used by the frozen plan (each would
be a new trial): `cost_scale` multiplies c in the training loss only (e.g. 0.5); `softmin_weight` adds
weight * (-softmin_k S_k), where S_k is the annualised Sharpe of block k and
softmin = -tau log(mean_k exp(-S_k / tau)) is a smooth worst-window Sharpe (tau = softmin_temperature).
At the defaults (1.0 and 0.0) both code paths are skipped, so the loss is bitwise unchanged.
"""

from dataclasses import dataclass, replace

import torch

TRADING_DAYS = 252.0
EPS = 1e-9


@dataclass(frozen=True)
class LossWeights:
    """c and b as fractions (one-way cost per unit of |dw|; borrow per year on short notional)."""

    cost: float
    borrow_per_year: float
    turnover_penalty: float
    corr_penalty: float
    max_gross: float = float("inf")
    cost_scale: float = 1.0  # OFF at 1.0 (training-loss cost multiplier)
    softmin_weight: float = 0.0  # OFF at 0.0 (smooth worst-window Sharpe term)
    softmin_temperature: float = 1.0


def portfolio_weights(z: torch.Tensor, lev: torch.Tensor, mask: torch.Tensor, max_gross: float) -> torch.Tensor:
    """Weights z lev / N_t on usable assets, with the per-date gross cap (same shape as z)."""
    m = mask.to(z.dtype)
    n = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    w = z * lev * m / n
    if max_gross != float("inf"):
        gross = w.abs().sum(dim=-1, keepdim=True)
        w = w * torch.clamp(max_gross / (gross + EPS), max=1.0)
    return w


def net_returns(w: torch.Tensor, ret: torch.Tensor, lw: LossWeights) -> tuple[torch.Tensor, torch.Tensor]:
    """(net, gross) portfolio returns per date (K, T); turnover cost only within each block."""
    gross = (w * ret).sum(dim=-1)
    dw = torch.zeros_like(w)
    dw[:, 1:] = w[:, 1:] - w[:, :-1]
    cost = lw.cost * dw.abs().sum(dim=-1)
    borrow = lw.borrow_per_year / TRADING_DAYS * torch.relu(-w).sum(dim=-1)
    return gross - cost - borrow, gross


def sharpe(x: torch.Tensor) -> torch.Tensor:
    """Annualised Sharpe of a flat tensor of daily returns."""
    out: torch.Tensor = x.mean() / (x.std() + EPS) * TRADING_DAYS**0.5
    return out


def correlation(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of two flat tensors."""
    a, b = a - a.mean(), b - b.mean()
    return (a * b).mean() / (a.pow(2).mean().sqrt() * b.pow(2).mean().sqrt() + EPS)


def softmin_sharpe(net: torch.Tensor, temperature: float) -> torch.Tensor:
    """Smooth minimum over blocks (rows of net, (K, T)) of the annualised block Sharpe."""
    s = torch.stack([sharpe(row) for row in net])
    k = torch.tensor(float(len(s)), dtype=s.dtype)
    return -temperature * (torch.logsumexp(-s / temperature, dim=0) - torch.log(k))


def portfolio_loss(
    z: torch.Tensor,
    *,
    lev: torch.Tensor,
    ret: torch.Tensor,
    mask: torch.Tensor,
    bench: torch.Tensor,
    lw: LossWeights,
) -> torch.Tensor:
    """The training loss (scalar); see module docstring."""
    w = portfolio_weights(z, lev, mask, lw.max_gross)
    costs = lw if lw.cost_scale == 1.0 else replace(lw, cost=lw.cost * lw.cost_scale)
    net, gross = net_returns(w, ret.masked_fill(~mask, 0.0), costs)
    loss = -sharpe(net.reshape(-1))
    if lw.softmin_weight:
        loss = loss - lw.softmin_weight * softmin_sharpe(net, lw.softmin_temperature)
    if lw.turnover_penalty:
        m = (mask[:, 1:] & mask[:, :-1]).to(z.dtype)
        dz = (z[:, 1:] - z[:, :-1]).abs() * m
        loss = loss + lw.turnover_penalty * dz.sum() / m.sum().clamp(min=1.0)
    if lw.corr_penalty:
        loss = loss + lw.corr_penalty * correlation(gross.reshape(-1), bench.reshape(-1)).abs()
    return loss
