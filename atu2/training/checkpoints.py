"""Checkpoints (FR-11): the best weights of a training run plus metadata, as a torch state dict.

Loaded with weights_only=True (no pickled code). `resume` lets a phase skip a (config, seed,
fold) whose checkpoint already exists with the same metadata.
"""

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict[str, Any]) -> None:
    """Writes the model's state dict and JSON-safe metadata."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path, model: nn.Module) -> dict[str, Any]:
    """Loads weights into `model` and returns the stored metadata."""
    blob = torch.load(path, weights_only=True)
    model.load_state_dict(blob["state"])
    meta: dict[str, Any] = blob["meta"]
    return meta
