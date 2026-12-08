"""Cloud bootstrap and Kaggle packaging (ADR 0021): refuses wrong hashes or holdout rows, stages
completed jobs, private CPU kernels only, and the generated kernel finds its bundles. No network:
every kaggle command runs with --dry-run, and the bootstrap skips pip."""

import importlib.util
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import torch

from atu2.cli import main
from atu2.experiments import cloud
from tests.synthetic.frames import write_cache
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
HOLDOUT_START = pd.Timestamp("2023-12-05")


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bundles(tmp_path_factory) -> dict[str, Path]:
    """A dev bundle from a synthetic market that reaches into the holdout, and a completed-jobs bundle."""
    root = tmp_path_factory.mktemp("bundles")
    market = planted_trend(n_assets=4, n_days=2150, seed=5, start="2016-01-04")
    market = replace(market, prices=market.prices.rename(columns={"A00": "SPY"}))
    write_cache(market, root / "cache", seed=5)
    args = ["--data-dir", str(root / "cache"), "--all-cached", "--kronos-cache", str(root / "none.npz")]
    assert main(["export-dev-bundle", "--out", str(root / "dev"), "--repo", str(REPO), *args]) == 0
    runs = root / "runs"
    seed = runs / "m5a" / "candidates" / "momentum_transformer-l-A" / "seed_1"
    seed.mkdir(parents=True)
    for fold in ("V1", "V2"):
        torch.save({"state": {"w": torch.zeros(2)}, "meta": {"best_epoch": 3, "es_sharpe": 0.1}}, seed / f"{fold}.pt")
    (runs / "m5a" / "phase1.json").write_text(json.dumps({"adopted": "A"}), encoding="utf-8")
    (runs / "phase2.log").write_text("phase 2: development data to 2023-12-04\n", encoding="utf-8")
    assert main(["export-completed-jobs", "--out", str(root / "done"), "--runs-dir", str(runs)]) == 0
    return {"root": root, "dev": root / "dev", "done": root / "done"}


def _expect() -> str:
    rec = cloud.recorded_hashes(REPO)
    return json.dumps({k: rec[k] for k in ("gate", "protocol", "plan")})


def _bootstrap(
    bundle: Path, work: Path, expect: str, completed: Path | None = None
) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(bundle / "scripts" / "cloud_bootstrap.py"), "--bundle", str(bundle)]
    cmd += ["--work", str(work), "--expect", expect, "--skip-install"]
    if completed is not None:
        cmd += ["--completed", str(completed)]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=work.parent, check=False)


def test_bootstrap_verifies_and_stages_completed_jobs(bundles, tmp_path):
    done = _bootstrap(bundles["dev"], tmp_path / "work", _expect(), bundles["done"])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "bundle verified" in done.stdout and "no holdout row" in done.stdout
    staged = tmp_path / "work" / "runs" / "m5a" / "candidates" / "momentum_transformer-l-A" / "seed_1"
    assert sorted(p.name for p in staged.iterdir()) == ["V1.pt", "V2.pt"]


def test_bootstrap_refuses_other_pinned_hashes_and_holdout_rows(bundles, tmp_path):
    wrong = json.loads(_expect())
    wrong["gate"] = "0" * 64
    r = _bootstrap(bundles["dev"], tmp_path / "w1", json.dumps(wrong))
    assert r.returncode == 1 and "REFUSED" in r.stdout
    # a completed-jobs bundle with a holdout-dated log line is refused
    bad = tmp_path / "bad_done"
    shutil.copytree(bundles["done"], bad)
    log = bad / "logs" / "phase2.log"
    log.write_text(log.read_text(encoding="utf-8") + "evaluated to 2024-02-01\n", encoding="utf-8")
    manifest = cloud.read_manifest(bad)
    manifest["files"]["logs/phase2.log"] = cloud.hash_file(log)
    (bad / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    r = _bootstrap(bundles["dev"], tmp_path / "w2", _expect(), bad)
    assert r.returncode == 1 and "holdout dates" in r.stdout
    assert not (tmp_path / "w2" / "runs").exists()  # nothing staged after a refusal


def test_kaggle_staging_is_private_cpu_only_and_never_public(bundles, tmp_path, capsys):
    kj = _load(REPO / "scripts" / "kaggle_jobs.py", "kaggle_jobs")
    stage = tmp_path / "stage_dev"
    assert (
        kj.main(
            [
                "stage-dataset",
                "--bundle",
                str(bundles["dev"]),
                "--slug",
                "atu2-dev-bundle",
                "--user",
                "u",
                "--out",
                str(stage),
            ]
        )
        == 0
    )
    meta = json.loads((stage / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["isPrivate"] is True and meta["id"] == "u/atu2-dev-bundle"
    assert kj.main(["--dry-run", "datasets-create", str(stage)]) == 0
    printed = capsys.readouterr().out
    assert "kaggle datasets create -p" in printed and "--public" not in printed
    kernel = tmp_path / "k"
    argv = [
        "stage-kernel",
        "--name",
        "transformer-l",
        "--configs",
        "momentum_transformer-l-A",
        "--user",
        "u",
        "--out",
        str(kernel),
    ]
    assert kj.main(argv) == 0
    km = json.loads((kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert km["is_private"] is True and km["enable_gpu"] is False and km["enable_internet"] is True
    assert km["dataset_sources"] == ["u/atu2-dev-bundle", "u/atu2-completed-jobs"]
    code = (kernel / "kernel.py").read_text(encoding="utf-8")
    compile(code, "kernel.py", "exec")
    assert "__JOB__" not in code and json.loads(_expect())["gate"] in code
    assert kj.main(["--dry-run", "push", str(kernel)]) == 0
    assert "kaggle kernels push -p" in capsys.readouterr().out
    for key, value in (("is_private", False), ("enable_gpu", True)):
        (kernel / "kernel-metadata.json").write_text(json.dumps({**km, key: value}), encoding="utf-8")
        with pytest.raises(SystemExit, match="REFUSED"):
            kj.main(["--dry-run", "push", str(kernel)])
    (stage / "dataset-metadata.json").write_text(json.dumps({**meta, "isPrivate": False}), encoding="utf-8")
    with pytest.raises(SystemExit, match="private"):
        kj.main(["--dry-run", "datasets-create", str(stage)])


def test_generated_kernel_finds_and_unpacks_its_bundles(bundles, tmp_path):
    kj = _load(REPO / "scripts" / "kaggle_jobs.py", "kaggle_jobs2")
    inputs = tmp_path / "input"
    kj.stage_dataset(bundles["dev"], "atu2-dev-bundle", "dev", "u", inputs / "atu2-dev-bundle")
    kj.stage_kernel(
        "t", "u", ["momentum_transformer-l-A"], dev_dataset="atu2-dev-bundle", completed_dataset=None,
        budget_hours=1.0, workers=1, seeds=None, folds=None, out=tmp_path / "k",
    )  # fmt: skip
    kernel = _load(tmp_path / "k" / "kernel.py", "kernel")
    kernel.INPUT, kernel.UNPACK = inputs, tmp_path / "unpacked"
    found = kernel.find_bundle("dev-bundle")
    assert cloud.verify_bundle(found)["kind"] == "dev-bundle"
    with pytest.raises(SystemExit, match="no completed-jobs"):
        kernel.find_bundle("completed-jobs")
