"""ADR 0016, ADR 0019: the Kronos adapter, with a stand-in tokenizer and model of the same interface.

The real weights are third-party and not in the repository; these tests check the window
handling (no look-ahead), the normalisation, the greedy decode wiring and the cache file.
"""

import numpy as np
import torch

from atu2.data.universe import build_price_frame
from atu2.models.kronos import (
    CONTAMINATION_LABEL,
    KronosOutputs,
    calendar_stamps,
    compute_kronos_outputs,
    kronos_frame,
    normalise_window,
)
from tests.synthetic.frames import market_bars
from tests.synthetic.generators import planted_trend


class StubTokenizer:
    """Token ids from the sign of each normalised field; decode returns the mean close of the window."""

    def encode(self, x, half=True):
        ids = (x[..., :3] > 0).long() @ torch.tensor([1, 2, 4]) if x.dim() == 3 else None
        return ids, (x[..., 3] > 0).long()

    def decode(self, tokens, half=True):
        s1, s2 = tokens
        out = torch.zeros(*s1.shape, 6)
        out[..., 3] = s2.float() * 0.5 - 0.25 + s1.float() * 0.01
        return out


class StubModel:
    d_model = 4

    def decode_s1(self, s1, s2, stamp):
        ctx = torch.stack([s1.float().cumsum(1), s2.float().cumsum(1), stamp[..., 2], stamp[..., 4]], dim=-1)
        logits = torch.nn.functional.one_hot(s1, 8).float()
        return logits, ctx

    def decode_s2(self, context, s1_ids):
        return torch.nn.functional.one_hot((context[..., 1] > 3).long(), 2).float()


def _prices(n_days=120, seed=0):
    return build_price_frame(market_bars(planted_trend(n_assets=3, n_days=n_days, seed=seed), seed=seed), 10)


def test_outputs_only_use_the_window_ending_at_each_date():
    p = _prices()
    full = compute_kronos_outputs(p, StubTokenizer(), StubModel(), context_days=16, clip=5.0, batch_size=50)
    assert full.embedding.shape == (120, 3, 4) and full.forecast.shape == (120, 3)
    assert np.isnan(full.forecast[:15]).all() and np.isfinite(full.forecast[15:]).all()
    cut = build_price_frame(
        {t: market_bars(planted_trend(n_assets=3, n_days=120, seed=0), seed=0)[t].iloc[:90] for t in p.tickers}, 10
    )
    short = compute_kronos_outputs(cut, StubTokenizer(), StubModel(), context_days=16, clip=5.0, batch_size=7)
    np.testing.assert_array_equal(full.forecast[:90], short.forecast)
    np.testing.assert_array_equal(full.embedding[:90], short.embedding)


def test_normalisation_and_stamps_follow_the_kronos_predictor():
    x = np.random.default_rng(0).normal(100, 5, size=(2, 30, 6))
    xn, mean, std = normalise_window(x, 3.0)
    np.testing.assert_allclose(xn, np.clip((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-5), -3, 3))
    assert mean.shape == (2, 1, 6) and std.shape == (2, 1, 6)
    p = _prices(30)
    st = calendar_stamps(p.dates)
    assert st.shape == (30, 5) and (st[:, :2] == 0).all() and (st[:, 2] == p.dates.day_of_week).all()
    f = kronos_frame(p)
    np.testing.assert_allclose(f["c"], p.adj_close.to_numpy())
    np.testing.assert_allclose(f["a"], p.volume.to_numpy() * (f["o"] + f["h"] + f["l"] + f["c"]) / 4)


def test_cache_round_trip(tmp_path):
    out = compute_kronos_outputs(_prices(60), StubTokenizer(), StubModel(), context_days=8, clip=5.0, meta={"x": 1})
    out.save(tmp_path / "k.npz")
    back = KronosOutputs.load(tmp_path / "k.npz")
    assert back.dates.equals(out.dates) and back.tickers == out.tickers
    np.testing.assert_array_equal(back.forecast, out.forecast)
    assert "x" in back.meta["repr"]
    assert CONTAMINATION_LABEL == "possible pretraining contamination"


def test_only_index_recomputes_single_dates_identically():
    """ADR 0020 leakage re-check: one date recomputed alone equals the full pass; other rows stay NaN."""
    p = _prices()
    full = compute_kronos_outputs(p, StubTokenizer(), StubModel(), context_days=16, clip=5.0, batch_size=50)
    one = compute_kronos_outputs(p, StubTokenizer(), StubModel(), context_days=16, clip=5.0, only_index=[40, 3])
    np.testing.assert_array_equal(one.forecast[40], full.forecast[40])
    np.testing.assert_array_equal(one.embedding[40], full.embedding[40])
    assert np.isnan(one.forecast[:40]).all() and np.isnan(one.forecast[41:]).all()
