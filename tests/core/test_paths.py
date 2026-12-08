"""Configurable paths (NFR-07): environment variables override, defaults are unchanged."""

import re
from pathlib import Path

from atu2 import cli
from atu2.core import paths
from atu2.data.settings import load_data_config

REPO = Path(__file__).resolve().parents[2]


def test_defaults_are_the_previous_relative_paths():
    env: dict[str, str] = {}
    assert paths.runs_dir(env) == "runs"
    assert paths.data_dir("data", env) == "data"
    assert Path(paths.kronos_cache(env)) == Path("data/kronos/kronos_small.npz")
    assert Path(paths.kronos_code(env)) == Path("data/external/kronos")
    assert Path(paths.kronos_weights(env)) == Path("data/external/hf")


def test_variables_override_and_empty_means_unset(tmp_path):
    env = {paths.DATA_DIR: str(tmp_path / "d"), paths.RUNS_DIR: str(tmp_path / "r"), paths.KRONOS_CACHE: "  "}
    assert paths.runs_dir(env) == str(tmp_path / "r")
    assert paths.data_dir("data", env) == str(tmp_path / "d")
    # the Kronos defaults follow the data root; a blank variable counts as unset
    assert Path(paths.kronos_cache(env)) == tmp_path / "d" / "kronos" / "kronos_small.npz"
    assert Path(paths.kronos_weights({**env, paths.KRONOS_WEIGHTS: "w"})) == Path("w")


def test_cli_defaults_follow_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.RUNS_DIR, str(tmp_path / "runs"))
    monkeypatch.setenv(paths.KRONOS_CACHE, str(tmp_path / "k.npz"))
    args = cli.build_parser().parse_args(["train", "--phase", "0"])
    assert args.runs_dir == str(tmp_path / "runs")
    assert args.kronos_cache == str(tmp_path / "k.npz")
    # a flag still wins
    args = cli.build_parser().parse_args(["train", "--phase", "0", "--runs-dir", "x"])
    assert args.runs_dir == "x"


def test_data_dir_variable_replaces_the_config_root(monkeypatch, tmp_path):
    cfg = load_data_config(REPO / "configs" / "data.yaml")
    monkeypatch.delenv(paths.DATA_DIR, raising=False)
    assert cli.with_env_paths(cfg) is cfg
    monkeypatch.setenv(paths.DATA_DIR, str(tmp_path))
    moved = cli.with_env_paths(cfg)
    assert moved.download.data_dir == str(tmp_path)
    assert moved.raw_dir == tmp_path / "raw" / cfg.download.feed
    assert moved.validation == cfg.validation


def test_no_code_assumes_a_user_home_or_drive():
    pattern = re.compile(r"[A-Za-z]:[\\/]+Users|/home/[a-z]|/Users/[A-Za-z]")
    offenders = [
        str(p.relative_to(REPO))
        for folder in ("atu2", "scripts")
        for p in (REPO / folder).rglob("*.py")
        if pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []
