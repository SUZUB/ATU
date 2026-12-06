"""Checkpoints (FR-11): the best weights of a training run plus metadata, as a torch state dict.

Loaded with weights_only=True (no pickled code). Written atomically (a temporary file, then a
rename), so an interrupted run leaves either a complete checkpoint or none; the M5a runner resumes
a (config, seed, fold) job from its checkpoint instead of training it again.
"""

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict[str, Any]) -> None:
    """Writes the model's state dict and JSON-safe metadata (atomically)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    torch.save({"state": model.state_dict(), "meta": meta}, tmp)
    os.replace(tmp, target)


def load_checkpoint(path: str | Path, model: nn.Module) -> dict[str, Any]:
    """Loads weights into `model` and returns the stored metadata."""
    blob = torch.load(path, weights_only=True)
    model.load_state_dict(blob["state"])
    meta: dict[str, Any] = blob["meta"]
    return meta
