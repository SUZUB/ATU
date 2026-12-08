"""Kaggle packaging and helper commands for the cloud M5a runs (ADR 0021, docs/cloud_training.md).

Staging (local only, nothing is uploaded):
    python scripts/kaggle_jobs.py stage-dataset --bundle cloud/dev_bundle --slug atu2-dev-bundle --out cloud/stage/dev
    python scripts/kaggle_jobs.py stage-kernel --name transformer-l --configs momentum_transformer-l-A \
        --out cloud/kernels/transformer-l

Kaggle commands (wrap the official `kaggle` CLI; it reads its own credentials file, which this
script never opens or prints; --dry-run prints the command instead):
    python scripts/kaggle_jobs.py datasets-create cloud/stage/dev        # first upload (always private)
    python scripts/kaggle_jobs.py datasets-version cloud/stage/dev -m "jobs after merge 1"
    python scripts/kaggle_jobs.py push cloud/kernels/transformer-l       # refuses a public, GPU or offline kernel
    python scripts/kaggle_jobs.py status <user>/atu2-m5a-transformer-l
    python scripts/kaggle_jobs.py output <user>/atu2-m5a-transformer-l --out cloud/outputs/transformer-l

The Kaggle user name comes from --user or the KAGGLE_USERNAME environment variable.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from atu2.experiments import cloud  # noqa: E402

TEMPLATE = REPO / "scripts" / "kaggle" / "kernel_template.py"
KERNEL_PREFIX = "atu2-m5a-"
ARCHIVES = {"dev-bundle": "atu2_dev_bundle", "completed-jobs": "atu2_completed_jobs"}


def _user(args: argparse.Namespace) -> str:
    user = args.user or os.environ.get("KAGGLE_USERNAME", "").strip()
    if not user:
        raise SystemExit("ERROR: pass --user or set KAGGLE_USERNAME (your Kaggle user name, not a key)")
    return str(user)


def _torch_version() -> str:
    return str(torch.__version__).split("+")[0]


def stage_dataset(bundle: Path, slug: str, title: str, user: str, out: Path) -> Path:
    """Verifies a bundle (files, holdout scan) and writes <out>/<archive>.tar + a private dataset-metadata.json."""
    manifest = cloud.read_manifest(bundle)
    cloud.verify_files(bundle, manifest)
    cloud.check_no_late_dates(bundle, pd.Timestamp(manifest["holdout_start"]))
    if manifest["kind"] == "dev-bundle":
        cloud.verify_bundle(bundle)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    archive = out / f"{ARCHIVES[manifest['kind']]}.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(bundle, arcname=ARCHIVES[manifest["kind"]])
    meta = {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "other"}], "isPrivate": True}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return archive


def stage_kernel(
    name: str,
    user: str,
    configs: list[str],
    *,
    dev_dataset: str,
    completed_dataset: str | None,
    budget_hours: float,
    workers: int,
    seeds: list[int] | None,
    folds: list[str] | None,
    out: Path,
) -> Path:
    """Writes kernel-metadata.json (private, CPU, internet for pip) and kernel.py with the job filled in."""
    recorded = cloud.recorded_hashes(REPO)
    job = {
        "configs": configs,
        "seeds": seeds,
        "folds": folds,
        "budget_hours": budget_hours,
        "workers": workers,
        "use_completed": completed_dataset is not None,
        "expected_frozen": {k: recorded[k] for k in ("gate", "protocol", "plan")},
        "torch": _torch_version(),
        "archives": ARCHIVES,
    }
    out.mkdir(parents=True, exist_ok=True)
    code = TEMPLATE.read_text(encoding="utf-8").replace("__JOB__", json.dumps(job))
    (out / "kernel.py").write_text(code, encoding="utf-8")
    sources = [f"{user}/{dev_dataset}"] + ([f"{user}/{completed_dataset}"] if completed_dataset else [])
    meta = {
        "id": f"{user}/{KERNEL_PREFIX}{name}",
        "title": f"{KERNEL_PREFIX}{name}",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def check_kernel(folder: Path) -> None:
    """Refuses anything but a private CPU kernel with internet (for pip) and our own code file."""
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    problems = []
    if meta.get("is_private") is not True:
        problems.append("is_private must be true")
    if meta.get("enable_gpu") or meta.get("enable_tpu"):
        problems.append("GPU/TPU off: the plan trains on CPU with fixed threads")
    if not str(meta.get("id", "")).split("/")[-1].startswith(KERNEL_PREFIX):
        problems.append(f"kernel id must start with {KERNEL_PREFIX}")
    if problems:
        raise SystemExit("REFUSED: " + "; ".join(problems))


def check_dataset(folder: Path) -> None:
    """Refuses a dataset folder whose metadata is not private or that holds anything but our tar."""
    meta = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))
    if meta.get("isPrivate") is not True:
        raise SystemExit("REFUSED: the dataset must be private")
    extra = [p.name for p in folder.iterdir() if p.name != "dataset-metadata.json" and not p.name.endswith(".tar")]
    if extra:
        raise SystemExit(f"REFUSED: unexpected files in {folder}: {extra}")


def kaggle_command(args: argparse.Namespace) -> list[str]:
    """The kaggle CLI call for a helper subcommand (never with --public)."""
    if args.cmd == "datasets-create":
        check_dataset(Path(args.folder))
        return ["kaggle", "datasets", "create", "-p", args.folder]
    if args.cmd == "datasets-version":
        check_dataset(Path(args.folder))
        return ["kaggle", "datasets", "version", "-p", args.folder, "-m", args.message]
    if args.cmd == "push":
        check_kernel(Path(args.folder))
        return ["kaggle", "kernels", "push", "-p", args.folder]
    if args.cmd == "status":
        return ["kaggle", "kernels", "status", args.kernel]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    return ["kaggle", "kernels", "output", args.kernel, "-p", args.out]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the kaggle command instead of running it")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage-dataset", help="tar a verified bundle with private dataset metadata")
    p.add_argument("--bundle", required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--title")
    p.add_argument("--user")
    p.add_argument("--out", required=True)
    p = sub.add_parser("stage-kernel", help="kernel.py + private kernel metadata for some configurations")
    p.add_argument("--name", required=True, help="short name, e.g. transformer-l")
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--folds", nargs="+")
    p.add_argument("--user")
    p.add_argument("--dev-dataset", default="atu2-dev-bundle")
    p.add_argument("--completed-dataset", default="atu2-completed-jobs", help="'none' to train from scratch")
    p.add_argument("--budget-hours", type=float, default=11.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True)
    for name in ("datasets-create", "push"):
        p = sub.add_parser(name)
        p.add_argument("folder")
    p = sub.add_parser("datasets-version")
    p.add_argument("folder")
    p.add_argument("-m", "--message", required=True)
    p = sub.add_parser("status")
    p.add_argument("kernel")
    p = sub.add_parser("output")
    p.add_argument("kernel")
    p.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "stage-dataset":
        archive = stage_dataset(Path(args.bundle), args.slug, args.title or args.slug, _user(args), Path(args.out))
        print(f"staged {archive} ({archive.stat().st_size / 1e6:.1f} MB), private; nothing uploaded")
        return 0
    if args.cmd == "stage-kernel":
        completed = None if args.completed_dataset == "none" else args.completed_dataset
        folder = stage_kernel(
            args.name,
            _user(args),
            args.configs,
            dev_dataset=args.dev_dataset,
            completed_dataset=completed,
            budget_hours=args.budget_hours,
            workers=args.workers,
            seeds=args.seeds,
            folds=args.folds,
            out=Path(args.out),
        )
        print(f"staged kernel {folder} (private, CPU); push with: python scripts/kaggle_jobs.py push {folder}")
        return 0
    cmd = kaggle_command(args)
    print("$ " + " ".join(cmd))
    if args.dry_run:
        return 0
    if shutil.which("kaggle") is None:
        print("ERROR: the kaggle CLI is not installed (pip install kaggle) or not on PATH")
        return 2
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
