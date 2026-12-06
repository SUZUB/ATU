"""Cross-sectional position network (ADR 0015, ADR 0019).

At each date, every usable asset's features at t are encoded by a shared MLP; transformer
encoder layers then let the assets attend to each other (assets not usable at t are masked
out, so they influence nothing); a linear tanh head gives each asset's position in [-1, 1].
Input x (batch, assets, 1, features) and mask (batch, assets); output (batch, assets).
"""

import torch
from torch import nn


class CrossSectionalNet(nn.Module):
    """Per-asset encoder, attention across assets, tanh head."""

    window_days = 1

    def __init__(self, n_features: int, hidden: int, heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(n_features, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        layer = nn.TransformerEncoderLayer(
            hidden, heads, dim_feedforward=2 * hidden, dropout=dropout, batch_first=True, norm_first=True
        )
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Positions (batch, assets); rows without any usable asset return 0."""
        h = self.encode(x[:, :, -1, :])
        any_usable = mask.any(dim=1)
        safe = mask | ~any_usable[:, None]  # avoid an all-masked row (NaN attention)
        h = self.mix(h, src_key_padding_mask=~safe)
        z = torch.tanh(self.head(self.drop(h))).squeeze(-1)
        return z * any_usable[:, None].to(z.dtype)


class LinearTanhHead(nn.Module):
    """Kronos position head (ADR 0016): dropout, linear, tanh on precomputed per-date inputs."""

    window_days = 1

    def __init__(self, n_features: int, dropout: float) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Positions (batch, assets) in [-1, 1]."""
        return torch.tanh(self.head(self.drop(x[:, :, -1, :]))).squeeze(-1)
