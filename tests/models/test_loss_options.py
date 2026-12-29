"""Optional paper loss terms (training cost scale, SoftMin worst window): OFF by default, bitwise-neutral
when off, and absent from the frozen plan (each would cost a trial)."""

import math
from pathlib import Path

import pytest
import torch

from atu2.core.plan import load_plan
from atu2.models.losses import LossWeights, net_returns, portfolio_loss, portfolio_weights, sharpe, softmin_sharpe

LW = LossWeights(cost=2e-4, borrow_per_year=50e-4, turnover_penalty=0.1, corr_penalty=0.1, max_gross=2.0)


def _batch(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    k, t, n = 3, 40, 4
    z = torch.tanh(torch.randn(k, t, n, generator=g, dtype=torch.float64))
    lev = torch.ones(k, t, n, dtype=torch.float64)
    ret = 0.01 * torch.randn(k, t, n, generator=g, dtype=torch.float64)
    mask = torch.ones(k, t, n, dtype=torch.bool)
    bench = ret.mean(dim=-1)
    return {"lev": lev, "ret": ret, "mask": mask, "bench": bench}, z


def test_defaults_are_off_and_bitwise_neutral():
    assert LW.cost_scale == 1.0 and LW.softmin_weight == 0.0
    kw, z = _batch()
    a = portfolio_loss(z, lw=LW, **kw)
    b = portfolio_loss(z, lw=LossWeights(2e-4, 50e-4, 0.1, 0.1, 2.0, cost_scale=1.0, softmin_weight=0.0), **kw)
    assert torch.equal(a, b)


def test_the_frozen_plan_keeps_both_off():
    plan = load_plan("configs/experiment_plan.yaml", "configs/experiment_plan.sha256")
    assert plan.loss.train_cost_scale == 1.0 and plan.loss.softmin_window_weight == 0.0
    text = Path("configs/experiment_plan.yaml").read_text(encoding="utf-8")
    assert "train_cost_scale" not in text and "softmin" not in text


def test_cost_scale_halves_the_training_cost():
    kw, z = _batch(1)
    plain = LossWeights(2e-4, 0.0, 0.0, 0.0, 2.0)
    half = LossWeights(2e-4, 0.0, 0.0, 0.0, 2.0, cost_scale=0.5)
    expected = LossWeights(1e-4, 0.0, 0.0, 0.0, 2.0)
    assert torch.equal(portfolio_loss(z, lw=half, **kw), portfolio_loss(z, lw=expected, **kw))
    assert not torch.equal(portfolio_loss(z, lw=half, **kw), portfolio_loss(z, lw=plain, **kw))


def test_softmin_is_a_smooth_worst_block_sharpe():
    kw, z = _batch(2)
    w = portfolio_weights(z, kw["lev"], kw["mask"], 2.0)
    net, _ = net_returns(w, kw["ret"], LW)
    blocks = [float(sharpe(r)) for r in net]
    cold = float(softmin_sharpe(net, 1e-3))
    assert cold == pytest.approx(min(blocks), abs=1e-2)
    warm = float(softmin_sharpe(net, 1e6))
    assert warm == pytest.approx(sum(blocks) / len(blocks), rel=1e-3)
    on = LossWeights(2e-4, 50e-4, 0.1, 0.1, 2.0, softmin_weight=0.5)
    diff = float(portfolio_loss(z, lw=on, **kw) - portfolio_loss(z, lw=LW, **kw))
    assert math.isclose(diff, -0.5 * float(softmin_sharpe(net, 1.0)), rel_tol=1e-9)
