"""FR-11, NFR-01, NFR-02: seeded training (T-DET-1), no look-ahead through training (T-LEAK-2),
and learning a planted trend (the M4 synthetic check)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from atu2.backtest.baselines import ewm_volatility
from atu2.core.plan import ModelSetting, TrainingPlan
from atu2.core.protocol import load_protocol
from atu2.data.returns import forward_returns
from atu2.data.universe import build_price_frame
from atu2.datasets.scalers import Standardiser
from atu2.features.builder import build_features
from atu2.models.losses import LossWeights
from atu2.models.registry import build_model
from atu2.training.checkpoints import load_checkpoint, save_checkpoint
from atu2.training.trainer import TrainData, predict, slice_sharpe, train
from tests.synthetic.frames import market_bars
from tests.synthetic.generators import planted_trend, random_walk

REPO = Path(__file__).resolve().parents[2]
FP = replace(load_protocol(REPO / "configs" / "protocol.yaml").features, market_ticker="A00")
TP = TrainingPlan(
    window_days=10,
    block_days=20,
    blocks_per_step=4,
    max_epochs=6,
    patience=3,
    learning_rate=0.01,
    weight_decay=1e-5,
    grad_clip_norm=1.0,
    feature_clip=5.0,
    torch_threads=1,
)
LW = LossWeights(2e-4, 50e-4, 0.1, 0.1, 2.0)
SET = ModelSetting(dropout=0.1, hidden=8)


def _data(bars, fit_end: int):
    prices = build_price_frame(bars, 30)
    raw = build_features(prices, FP, "A").values
    vol = ewm_volatility(prices, 60)
    lev = (0.15 / vol).clip(upper=10.0).where(prices.tradable).to_numpy(np.float32)
    ret = forward_returns(prices, "open_to_open").where(prices.tradable).to_numpy(np.float32)
    bench = np.nanmean(np.where(np.isfinite(ret), ret, np.nan), axis=1).astype(np.float32)
    usable = prices.tradable.to_numpy() & np.isfinite(raw).all(axis=2) & np.isfinite(lev)
    first = int(np.argmax(usable.all(axis=1)))
    fit = np.arange(first, fit_end - 60, dtype=np.int64)
    es = np.arange(fit_end - 40, fit_end, dtype=np.int64)
    scaler = Standardiser.fit(raw[fit][usable[fit]], 5.0)
    x = scaler.transform(raw).astype(np.float32)
    return TrainData(x, usable, lev, ret, bench), fit, es


def _train(d, fit, es, *, seed=1, name="lstm", setting=SET):
    n_features = d.x.shape[2]
    return train(lambda: build_model(name, setting, n_features, TP.window_days), d, fit, es, TP, lw=LW, seed=seed)


def test_t_det_1_same_seed_same_weights_and_positions(tmp_path):
    bars = market_bars(planted_trend(n_assets=4, n_days=700, seed=3), seed=3)
    d, fit, es = _data(bars, 600)
    a, b = _train(d, fit, es), _train(d, fit, es)
    for (ka, va), (kb, vb) in zip(a.model.state_dict().items(), b.model.state_dict().items(), strict=True):
        assert ka == kb and torch.equal(va, vb)
    val = np.arange(620, 690, dtype=np.int64)
    np.testing.assert_array_equal(predict(a.model, d, val), predict(b.model, d, val))
    assert a.history == b.history
    c = _train(d, fit, es, seed=2)
    assert not np.array_equal(predict(a.model, d, val), predict(c.model, d, val))
    path = tmp_path / "m.pt"
    save_checkpoint(path, a.model, {"best_epoch": a.best_epoch})
    fresh = build_model("lstm", SET, d.x.shape[2], TP.window_days)
    assert load_checkpoint(path, fresh) == {"best_epoch": a.best_epoch}
    np.testing.assert_array_equal(predict(fresh, d, val), predict(a.model, d, val))


@pytest.mark.parametrize("name", ["lstm", "momentum_transformer", "cross_sectional_net"])
def test_t_leak_2_scrambled_future_prices_leave_training_and_positions_unchanged(name):
    bars = market_bars(planted_trend(n_assets=4, n_days=650, seed=4), seed=4)
    cut = 600  # last early-stopping date is 599; its label uses opens 600 and 601
    rng = np.random.default_rng(9)
    scrambled = {}
    for t, b in bars.items():
        s = b.copy()
        tail = s.iloc[cut + 2 :]
        s.iloc[cut + 2 :] = tail.to_numpy()[rng.permutation(len(tail))]
        scrambled[t] = s
    setting = ModelSetting(dropout=0.1, hidden=8, heads=2, layers=1)
    d1, fit, es = _data(bars, cut)
    d2, fit2, es2 = _data(scrambled, cut)
    assert np.array_equal(fit, fit2) and np.array_equal(es, es2)
    m1 = _train(d1, fit, es, name=name, setting=setting)
    m2 = _train(d2, fit, es, name=name, setting=setting)
    upto = np.arange(0, cut + 2, dtype=np.int64)
    np.testing.assert_array_equal(predict(m1.model, d1, upto), predict(m2.model, d2, upto))
    after = np.arange(cut + 10, 640, dtype=np.int64)
    assert not np.allclose(predict(m1.model, d1, after), predict(m2.model, d2, after), equal_nan=True)


def test_trained_lstm_finds_the_planted_trend_and_not_noise():
    tp = replace(TP, max_epochs=15, patience=5)
    out = {}
    for kind, market in (
        ("trend", planted_trend(n_assets=6, n_days=1500, seed=11, drift_to_vol=0.2)),
        ("noise", random_walk(n_assets=6, n_days=1500, seed=11)),
    ):
        d, fit, es = _data(market_bars(market, seed=11), 1200)
        n = d.x.shape[2]
        res = train(lambda n=n: build_model("lstm", SET, n, tp.window_days), d, fit, es, tp, lw=LW, seed=1)
        val = np.arange(1220, 1490, dtype=np.int64)
        out[kind] = slice_sharpe(predict(res.model, d, val), d, val, LossWeights(2e-4, 50e-4, 0, 0, 2.0))
    assert out["trend"] > 1.0, out
    assert out["noise"] < out["trend"] - 0.8, out
