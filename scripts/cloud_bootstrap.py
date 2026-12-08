"""Cloud bootstrap (ADR 0021): install the pinned dependencies, verify the bundles, stage the work folder.

Runs on the cloud machine before any training, from the dev bundle's own copy of this script:

    python <bundle>/scripts/cloud_bootstrap.py --bundle <dev bundle> [--completed <completed jobs>] \
        --work <writable folder> --expect '<json of the gate/protocol/plan hashes>' [--torch 2.15.0]

It refuses to start (exit 1) unless:
- every bundle file matches its manifest (SHA-256), with no extra file;
- the gate, protocol and plan hashes match their records, the manifest and the --expect values
  (taken from the owner's machine when the kernel was generated);
- no data file in either bundle holds a date on or after the holdout start (2023-12-05).
Then it copies the completed jobs into <work>/runs/m5a (existing files are kept), so the runner skips them.
Installing uses requirements-lock.txt and the CPU build of torch, as CI does. No key is needed or read.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
MIN_PYTHON = (3, 11)


def install(bundle: Path, torch_version: str) -> None:
    """pip install the lock file, the pinned CPU torch build, and nothing else."""
    pip = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    subprocess.run([*pip, "-r", str(bundle / "requirements-lock.txt")], check=True)
    subprocess.run([*pip, f"torch=={torch_version}", "--index-url", TORCH_INDEX], check=True)


def verify(bundle: Path, completed: Path | None, expect: dict[str, str]) -> dict[str, object]:
    """Checks both bundles; raises cloud.BundleError on any problem. Returns the dev manifest."""
    sys.dont_write_bytecode = True  # leave the bundle exactly as listed in its manifest
    sys.path.insert(0, str(bundle))
    import pandas as pd  # noqa: PLC0415 (after install and with the bundle on the path)

    from atu2.experiments import cloud  # noqa: PLC0415 (the bundle's own copy)

    manifest = cloud.verify_bundle(bundle, expect)
    if completed is not None:
        done = cloud.read_manifest(completed)
        if done.get("kind") != "completed-jobs":
            raise cloud.BundleError(f"{completed} is not a completed-jobs bundle")
        cloud.verify_files(completed, done)
        cloud.check_no_late_dates(completed, pd.Timestamp(manifest["holdout_start"]))
    return manifest


def stage(completed: Path, work: Path) -> int:
    """Copies completed runs/m5a files into work/runs/m5a without replacing any; returns files copied."""
    n = 0
    for src in sorted((completed / "m5a").rglob("*")):
        dest = work / "runs" / "m5a" / src.relative_to(completed / "m5a")
        if src.is_file() and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, help="dev bundle folder (has manifest.json)")
    parser.add_argument("--completed", help="completed-jobs bundle folder")
    parser.add_argument("--work", required=True, help="writable folder; runs go to <work>/runs")
    parser.add_argument("--expect", required=True, help="JSON: pinned gate, protocol and plan hashes")
    parser.add_argument("--torch", default="2.15.0", help="torch version (CPU build)")
    parser.add_argument("--skip-install", action="store_true", help="dependencies already installed (tests)")
    args = parser.parse_args(argv)
    if sys.version_info[:2] < MIN_PYTHON:
        print(f"REFUSED: Python {sys.version.split()[0]} < {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")
        return 1
    bundle, work = Path(args.bundle).resolve(), Path(args.work).resolve()
    completed = Path(args.completed).resolve() if args.completed else None
    expect = json.loads(args.expect)
    if not {"gate", "protocol", "plan"} <= set(expect):
        print("REFUSED: --expect needs the gate, protocol and plan hashes")
        return 1
    if not args.skip_install:
        install(bundle, args.torch)
    try:
        manifest = verify(bundle, completed, expect)
    except Exception as e:  # any failed check refuses the run
        print(f"REFUSED: {e}")
        return 1
    copied = stage(completed, work) if completed is not None else 0
    print(
        f"bundle verified: {len(manifest['files'])} files (git {str(manifest['git_sha'])[:12]}), bars to "
        f"{manifest['last_date']}, no holdout row; frozen hashes match; {copied} completed-job files staged"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
