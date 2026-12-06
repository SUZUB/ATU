"""FR-10: the portfolio loss (T-LOSS-1, T-LOSS-2) and its agreement with the backtest engine."""

import numpy as np
import pandas as pd
import pytest
import torch

from atu2.backtest.costs import CostModel
from atu2.backtest.engine import run_backtest
from atu2.core.metrics import sharpe_ratio
from atu2.models.losses import LossWeights, net_returns, portfolio_loss, portfolio_weights, sharpe

PLAIN = LossWeights(0.0, 0.0, 0.0, 0.0)
FULL = LossWeights(2e-4, 50e-4, 0.1, 0.1, 2.0)


def _inputs(k=2, t=40, n=4, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    ret = torch.randn(k, t, n, generator=g, dtype=dtype) * 0.01
    lev = 0.5 + torch.rand(k, t, n, generator=g, dtype=dtype)
    mask = torch.ones(k, t, n, dtype=torch.bool)
    mask[0, :5, 0] = False
    bench = ret.mean(dim=-1)
    return ret, lev, mask, bench


def test_t_loss_1_gradient_check_every_term():
    ret, lev, mask, bench = _inputs(t=12, n=3)
    z = (torch.rand(2, 12, 3, dtype=torch.float64) * 1.6 - 0.8).requires_grad_()
    for lw in (
        PLAIN,
        LossWeights(2e-4, 0, 0, 0),
        LossWeights(0, 50e-4, 0, 0),
        LossWeights(0, 0, 0.1, 0),
        LossWeights(0, 0, 0, 0.1),
        LossWeights(0, 0, 0, 0, 0.5),
        FULL,
    ):
        assert torch.autograd.gradcheck(
            lambda x, lw=lw: portfolio_loss(x, lev=lev, ret=ret, mask=mask, bench=bench, lw=lw), (z,), atol=1e-6
        )


def test_t_loss_2_perfect_foresight_beats_random_positions():
    ret, lev, mask, bench = _inputs(t=120, n=5, seed=1)
    perfect = torch.sign(ret)
    rand = torch.rand_like(ret) * 2 - 1
    for lw in (PLAIN, FULL):
        good = portfolio_loss(perfect, lev=lev, ret=ret, mask=mask, bench=bench, lw=lw)
        bad = portfolio_loss(rand, lev=lev, ret=ret, mask=mask, bench=bench, lw=lw)
        assert good < bad


def test_zero_weights_recover_the_plain_sharpe_loss():
    ret, lev, mask, bench = _inputs()
    z = torch.rand_like(ret) * 2 - 1
    m = mask.double()
    port = (z * lev * m / m.sum(-1, keepdim=True) * ret).sum(-1).reshape(-1).numpy()
    loss = portfolio_loss(z, lev=lev, ret=ret, mask=mask, bench=bench, lw=PLAIN)
    assert float(loss) == pytest.approx(-sharpe_ratio(port), rel=1e-6)


def test_net_returns_match_the_backtest_engine():
    ret, lev, mask, _ = _inputs(k=1, t=30, n=3, seed=2)
    mask[:] = True
    z = torch.rand_like(ret) * 2 - 1
    lw = LossWeights(3e-4, 50e-4, 0.0, 0.0, 0.8)
    w = portfolio_weights(z, lev, mask, lw.max_gross)
    net, gross = net_returns(w, ret, lw)
    assert (w.abs().sum(-1) <= 0.8 + 1e-12).all()
    idx = pd.date_range("2020-01-01", periods=30)
    wf = pd.DataFrame(w[0].numpy(), index=idx, columns=list("abc"))
    rf = pd.DataFrame(ret[0].numpy(), index=idx, columns=list("abc"))
    rs = run_backtest(wf, rf, CostModel.flat(3.0, 50.0), "open_to_open")
    # the engine charges the first day's trade from flat; the loss starts each block at its first weights
    np.testing.assert_allclose(net[0, 1:].numpy(), rs.net.to_numpy()[1:], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(gross[0].numpy(), rs.gross.to_numpy(), rtol=1e-12)


def test_sharpe_of_constant_returns_is_finite():
    assert torch.isfinite(sharpe(torch.full((10,), 0.001)))
