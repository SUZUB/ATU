"""LSTM position network with tanh output in [-1, 1] (FR-09, ADR 0019).

Input x (batch, assets, window, features); each asset's window runs through one LSTM layer and
the last step's hidden state gives the position z = tanh(linear(dropout(h))). Output (batch, assets).
"""

import torch
from torch import nn


class LSTMPositionNet(nn.Module):
    """One-layer LSTM, dropout, linear head, tanh."""

    window_days: int

    def __init__(self, n_features: int, hidden: int, dropout: float, window_days: int) -> None:
        super().__init__()
        self.window_days = window_days
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Positions (batch, assets) in [-1, 1]; `mask` is unused (per-asset model)."""
        b, n, t, f = x.shape
        out, _ = self.lstm(x.reshape(b * n, t, f))
        z = torch.tanh(self.head(self.drop(out[:, -1, :])))
        return z.reshape(b, n)
