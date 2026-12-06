"""Model registry: builds a position network from its plan name and fixed setting (ADR 0019).

Every model maps x (batch, assets, window, features) and mask (batch, assets) to positions
(batch, assets) in [-1, 1] and exposes `window_days`, the window length it reads.
"""

from torch import nn

from atu2.core.errors import ConfigError
from atu2.core.plan import ModelName, ModelSetting
from atu2.models.cross_sectional import CrossSectionalNet, LinearTanhHead
from atu2.models.lstm import LSTMPositionNet
from atu2.models.tft import MomentumTransformer


def build_model(name: ModelName, setting: ModelSetting, n_features: int, window_days: int) -> nn.Module:
    """A fresh, untrained network (seed torch before calling for reproducible weights)."""
    if name == "lstm":
        return LSTMPositionNet(n_features, setting.hidden, setting.dropout, window_days)
    if name == "momentum_transformer":
        return MomentumTransformer(n_features, setting.hidden, setting.heads, setting.dropout, window_days)
    if name == "cross_sectional_net":
        return CrossSectionalNet(n_features, setting.hidden, setting.heads, setting.layers, setting.dropout)
    if name == "kronos_small":
        return LinearTanhHead(n_features, setting.dropout)
    raise ConfigError(f"unknown model '{name}'")
