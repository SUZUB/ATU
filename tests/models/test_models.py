"""FR-09: every model's output shape and bounds, masking and window use."""

import pytest
import torch

from atu2.core.errors import ConfigError
from atu2.core.plan import ModelSetting
from atu2.models.registry import build_model

SETTINGS = {
    "lstm": ModelSetting(dropout=0.1, hidden=8),
    "momentum_transformer": ModelSetting(dropout=0.1, hidden=8, heads=2),
    "cross_sectional_net": ModelSetting(dropout=0.1, hidden=8, heads=2, layers=2),
    "kronos_small": ModelSetting(dropout=0.2, mode="features"),
}


@pytest.mark.parametrize("name", list(SETTINGS))
def test_shape_and_bounds_for_random_input(name):
    torch.manual_seed(0)
    model = build_model(name, SETTINGS[name], n_features=5, window_days=7)
    w = model.window_days
    x = torch.randn(3, 4, w, 5) * 10
    mask = torch.ones(3, 4, dtype=torch.bool)
    for mode in (model.train, model.eval):
        mode()
        z = model(x, mask)
        assert z.shape == (3, 4) and torch.isfinite(z).all() and (z.abs() <= 1).all()
    z.sum().backward() if z.requires_grad else None


def test_cross_sectional_net_ignores_masked_assets():
    torch.manual_seed(0)
    model = build_model("cross_sectional_net", SETTINGS["cross_sectional_net"], 5, 1).eval()
    x = torch.randn(2, 4, 1, 5)
    mask = torch.tensor([[True, True, True, False], [True, True, True, False]])
    z1 = model(x, mask)
    x2 = x.clone()
    x2[:, 3] = 99.0  # change only the masked asset
    z2 = model(x2, mask)
    torch.testing.assert_close(z1[:, :3], z2[:, :3])
    none = model(x, torch.zeros(2, 4, dtype=torch.bool))
    assert (none == 0).all()


@pytest.mark.parametrize("name", ["lstm", "momentum_transformer"])
def test_sequence_models_use_only_their_window(name):
    torch.manual_seed(0)
    model = build_model(name, SETTINGS[name], 3, 6).eval()
    x = torch.randn(1, 2, 6, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    base = model(x, mask)
    x2 = x.clone()
    x2[0, 1] = torch.randn(6, 3)  # another asset's window does not change asset 0
    torch.testing.assert_close(model(x2, mask)[0, 0], base[0, 0])


def test_unknown_model():
    with pytest.raises(ConfigError):
        build_model("gpt", SETTINGS["lstm"], 3, 5)  # type: ignore[arg-type]
