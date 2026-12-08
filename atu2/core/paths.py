"""Configurable locations (NFR-07): data, runs and Kronos folders from environment variables.

Every variable is optional. Unset or empty means the default, a path relative to the working
directory, which is the behaviour before this module existed. Command-line flags still win over
the variables. Nothing in ATU 2 assumes a particular user's home folder or drive.

    ATU2_DATA_DIR         data cache root          (default: configs/data.yaml download.data_dir)
    ATU2_RUNS_DIR         run folders + registry   (default: runs)
    ATU2_KRONOS_CACHE     Kronos outputs (.npz)    (default: <data>/kronos/kronos_small.npz)
    ATU2_KRONOS_CODE      pinned Kronos code       (default: <data>/external/kronos)
    ATU2_KRONOS_WEIGHTS   pinned Kronos weights    (default: <data>/external/hf)

<data> is ATU2_DATA_DIR when set, else "data".
"""

import os
from collections.abc import Mapping
from pathlib import Path

DATA_DIR = "ATU2_DATA_DIR"
RUNS_DIR = "ATU2_RUNS_DIR"
KRONOS_CACHE = "ATU2_KRONOS_CACHE"
KRONOS_CODE = "ATU2_KRONOS_CODE"
KRONOS_WEIGHTS = "ATU2_KRONOS_WEIGHTS"

DEFAULT_DATA = "data"
DEFAULT_RUNS = "runs"


def env_value(name: str, env: Mapping[str, str] | None = None) -> str | None:
    """The variable's value, or None when it is unset or empty."""
    value = (os.environ if env is None else env).get(name, "").strip()
    return value or None


def data_dir(default: str = DEFAULT_DATA, env: Mapping[str, str] | None = None) -> str:
    """Data cache root: ATU2_DATA_DIR, else `default`."""
    return env_value(DATA_DIR, env) or default


def runs_dir(env: Mapping[str, str] | None = None) -> str:
    """Run folders and registry.jsonl: ATU2_RUNS_DIR, else 'runs'."""
    return env_value(RUNS_DIR, env) or DEFAULT_RUNS


def kronos_cache(env: Mapping[str, str] | None = None) -> str:
    """Frozen Kronos outputs (.npz)."""
    return env_value(KRONOS_CACHE, env) or str(Path(data_dir(env=env)) / "kronos" / "kronos_small.npz")


def kronos_code(env: Mapping[str, str] | None = None) -> str:
    """Pinned Kronos code checkout."""
    return env_value(KRONOS_CODE, env) or str(Path(data_dir(env=env)) / "external" / "kronos")


def kronos_weights(env: Mapping[str, str] | None = None) -> str:
    """Folder with the pinned Kronos weights."""
    return env_value(KRONOS_WEIGHTS, env) or str(Path(data_dir(env=env)) / "external" / "hf")
