"""Momentum Transformer: a decoder-only TFT-style position network (FR-09, ADR 0019; Wood et al. 2021).

Per asset window (window, features):
1. variable selection: each feature is embedded to `hidden` by its own linear map; a gated
   residual network (GRN) over the flattened features gives softmax weights; the embedding is
   the weighted sum;
2. an LSTM over the window;
3. causal multi-head self-attention (each step attends to itself and earlier steps only),
   added back through a gated linear unit and layer norm;
4. a GRN and a linear tanh head on the last step. Output: positions (batch, assets) in [-1, 1].
"""

import torch
from torch import nn


class GRN(nn.Module):
    """Gated residual network: LayerNorm(skip(x) + GLU(W2 elu(W1 x)))."""

    def __init__(self, d_in: int, hidden: int, d_out: int, dropout: float) -> None:
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, 2 * d_out)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Same leading shape, last dimension d_out."""
        h = self.drop(self.fc2(nn.functional.elu(self.fc1(x))))
        out: torch.Tensor = self.norm(self.skip(x) + nn.functional.glu(h, dim=-1))
        return out


class MomentumTransformer(nn.Module):
    """Variable selection, LSTM, causal attention with gated skip, GRN, tanh head."""

    window_days: int

    def __init__(self, n_features: int, hidden: int, heads: int, dropout: float, window_days: int) -> None:
        super().__init__()
        self.window_days = window_days
        self.embed = nn.Parameter(torch.randn(n_features, hidden) * 0.1)
        self.embed_bias = nn.Parameter(torch.zeros(n_features, hidden))
        self.select = GRN(n_features, hidden, n_features, dropout)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.lstm_gate = GRN(hidden, hidden, hidden, dropout)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.attn_gate = nn.Linear(hidden, 2 * hidden)
        self.attn_norm = nn.LayerNorm(hidden)
        self.out = GRN(hidden, hidden, hidden, dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Positions (batch, assets) in [-1, 1]; `mask` is unused (per-asset model)."""
        b, n, t, f = x.shape
        x = x.reshape(b * n, t, f)
        weights = torch.softmax(self.select(x), dim=-1)  # (bn, t, f)
        emb = x.unsqueeze(-1) * self.embed + self.embed_bias  # (bn, t, f, hidden)
        h = (weights.unsqueeze(-1) * emb).sum(dim=2)
        lstm_out, _ = self.lstm(h)
        h = self.lstm_gate(lstm_out + h)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        h = self.attn_norm(h + nn.functional.glu(self.attn_gate(a), dim=-1))
        z = torch.tanh(self.head(self.out(h[:, -1, :])))
        return z.reshape(b, n)
