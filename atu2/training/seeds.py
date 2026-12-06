"""Seeding (CLAUDE.md rule 8, NFR-01): one call seeds Python, NumPy and torch and makes torch
deterministic on CPU with a fixed thread count, so the same seed reproduces the same weights.
"""

import random

import numpy as np
import torch


def seed_everything(seed: int, threads: int) -> np.random.Generator:
    """Seeds every random source and returns a NumPy generator for batching."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return np.random.default_rng(seed)
