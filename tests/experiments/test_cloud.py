"""Cloud training support (ADR 0021): dev bundle without holdout rows, completed-job export, the
budgeted resumable cloud runner, merge checks (hashes, duplicates, missing jobs, trial cap) and drift.
All on synthetic markets; nothing touches the network."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atu2 import cli
from atu2.cli import main
from atu2.data.settings import load_data_config
from atu2.experiments import cloud, m5a
from atu2.experiments.runner import load_experiment
from tests.experiments.test_m5a import _cli_args, _tiny_plan
from tests.synthetic.frames import write_cache
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
HOLDOUT_START = pd.Timestamp("2023-12-05")
LAST_DEV_DAY = pd.Timestamp("2023-12-04")


def _market(tmp_path: Path, n_days: int) -> None:
    market = planted_trend(n_assets=4, n_days=n_days, seed=5, start="2016-01-04")
    market = replace(market, prices=market.prices.rename(columns={"A00": "SPY"}))
    write_cache(market, tmp_path / "cache", seed=5)


def _all_dates(root: Path) -> list[pd.Timestamp]:
    """Every date of every Parquet row and .npz date array in a folder."""
    out: list[pd.Timestamp] = []
    for p in root.rglob("*.parquet"):
        df = pd.read_parquet(p)
        idx = df["date"] if "date" in df.columns else df.index
        out += list(pd.DatetimeIndex(idx))
    for p in root.rglob("*.npz"):
        with np.load(p, allow_pickle=False) as z:
            out += list(pd.DatetimeIndex(z["dates"]))
    return out


# ----------------------------------------------------------------------------- dev bundle
def test_dev_bundle_holds_no_date_after_the_development_end(tmp_path, capsys):
    """T-LEAK (bundle): the source cache reaches into the holdout; the bundle stops at 2023-12-04."""
    _market(tmp_path, n_days=2150)  # 2016-01-04 .. 2024: the cache itself holds holdout rows
    source_dates = _all_dates(tmp_path / "cache")
    assert max(source_dates) >= HOLDOUT_START
    bundle = tmp_path / "bundle"
    args = ["--data-dir", str(tmp_path / "cache"), "--all-cached", "--kronos-cache", str(tmp_path / "none.npz")]
    assert main(["export-dev-bundle", "--out", str(bundle), "--repo", str(REPO), *args]) == 0, capsys.readouterr().out
    dates = _all_dates(bundle)
    assert dates and max(dates) <= LAST_DEV_DAY
    assert not [d for d in dates if d > LAST_DEV_DAY]
    assert cloud.scan_for_late_dates(bundle, HOLDOUT_START) == []
    manifest = cloud.verify_bundle(bundle)
    assert manifest["last_date"] <= "2023-12-04" and manifest["holdout_start"] == "2023-12-05"
    assert manifest["frozen"] == cloud.recorded_hashes(REPO)
    files = set(manifest["files"])
    assert {"configs/gate.yaml", "configs/gate.sha256", "docs/experiment_plan.md", "requirements-lock.txt"} <= files
    assert "atu2/experiments/cloud.py" in files and not any("__pycache__" in f for f in files)
    # refuses a non-empty target
    assert main(["export-dev-bundle", "--out", str(bundle), "--repo", str(REPO), *args]) == 1


def test_scan_finds_a_holdout_date_in_every_data_format(tmp_path):
    ok = pd.DataFrame({"date": pd.bdate_range("2023-11-01", "2023-12-04"), "x": 1.0})
    ok.to_parquet(tmp_path / "ok.parquet")
    assert cloud.scan_for_late_dates(tmp_path, HOLDOUT_START) == []
    planted = {
        "a.parquet": lambda p: pd.DataFrame(
            {"date": pd.to_datetime(["2023-12-04", "2023-12-05"]), "x": 1.0}
        ).to_parquet(p),
        "b.parquet": lambda p: pd.DataFrame({"x": [1.0]}, index=pd.to_datetime(["2024-01-02"])).to_parquet(p),
        "c.npz": lambda p: np.savez(p, dates=np.array(["2023-12-01", "2023-12-06"])),
        "d.npz": lambda p: np.savez(p, t=np.array(["2024-07-01"], dtype="datetime64[D]")),
        "e.json": lambda p: p.write_text(json.dumps({"last": "2024-03-28"}), encoding="utf-8"),
        "f.log": lambda p: p.write_text("development data to 2023-12-29\n", encoding="utf-8"),
    }
    for name, write in planted.items():
        folder = tmp_path / name.replace(".", "_")
        folder.mkdir()
        write(folder / name)
        late = cloud.scan_for_late_dates(folder, HOLDOUT_START)
        assert len(late) == 1 and late[0].startswith(name), (name, late)
        with pytest.raises(cloud.BundleError):
            cloud.check_no_late_dates(folder, HOLDOUT_START)


def test_verify_bundle_refuses_a_changed_config_an_extra_file_or_a_late_row(tmp_path, capsys):
    _market(tmp_path, n_days=2150)
    bundle = tmp_path / "bundle"
    args = ["--data-dir", str(tmp_path / "cache"), "--all-cached", "--kronos-cache", str(tmp_path / "none.npz")]
    assert main(["export-dev-bundle", "--out", str(bundle), "--repo", str(REPO), *args]) == 0
    pinned = cloud.recorded_hashes(REPO)
    cloud.verify_bundle(bundle, pinned)
    with pytest.raises(cloud.BundleError, match="pinned"):
        cloud.verify_bundle(bundle, {**pinned, "gate": "0" * 64})
    for tamper in ("config", "extra", "late"):
        copy = tmp_path / f"t_{tamper}"
        shutil.copytree(bundle, copy)
        if tamper == "config":
            gate = copy / "configs" / "gate.yaml"
            gate.write_text(gate.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
        elif tamper == "extra":
            (copy / "notes.txt").write_text("x", encoding="utf-8")
        else:
            p = next((copy / "data" / "raw").rglob("*.parquet"))
            df = pd.read_parquet(p)
            pd.concat([df, df.tail(1).assign(date=HOLDOUT_START)]).to_parquet(p, index=False)
        with pytest.raises(cloud.BundleError):
            cloud.verify_bundle(copy)


# ----------------------------------------------------------------------------- jobs, runner, merge
@pytest.fixture
def phase1_done(tmp_path, capsys):
    """Phase 1 of the tiny plan trained locally (1 seed): the 'already finished' jobs."""
    _market(tmp_path, n_days=2000)
    plan, record = _tiny_plan(tmp_path, cap=100)
    local = _cli_args(tmp_path, plan, record, "runs")
    assert main(["train", "--phase", "1", *local]) == 0, capsys.readouterr().out
    adopted = json.loads((tmp_path / "runs" / "m5a" / "phase1.json").read_text(encoding="utf-8"))["adopted"]
    plain = [a for a in local if a not in ("--workers", "1")]  # merge and drift take no --workers
    return {"plan": plan, "record": record, "local": local, "plain": plain, "adopted": adopted}


def _cloud_args(tmp_path: Path, setup: dict, runs: str) -> list[str]:
    return [a for a in _cli_args(tmp_path, setup["plan"], setup["record"], runs) if a not in ("--workers", "1")]


def _no_training(*a, **k):
    raise AssertionError("a finished job was trained again")


def test_completed_jobs_export_cloud_run_resume_budget_and_merge(tmp_path, capsys, monkeypatch, phase1_done):
    s = phase1_done
    runs = tmp_path / "runs"
    exported = tmp_path / "completed"
    assert main(["export-completed-jobs", "--out", str(exported), "--runs-dir", str(runs)]) == 0
    manifest = cloud.read_manifest(exported)
    assert len(manifest["jobs"]) == 5 * 3  # 5 feature sets x 1 seed x 3 folds
    assert (exported / "m5a" / "phase1.json").exists() and cloud.scan_for_late_dates(exported, HOLDOUT_START) == []

    # the kernel starts from the exported jobs
    cloud_runs = tmp_path / "kernel" / "runs"
    shutil.copytree(exported / "m5a", cloud_runs / "m5a")
    keys = [f"momentum_transformer-s-{s['adopted']}", f"cross_sectional_net-s-{s['adopted']}"]
    cargs = _cloud_args(tmp_path, s, "kernel/runs")
    # a budget too small for one job starts nothing
    assert main(["cloud-train", "--configs", *keys, "--budget-hours", "0.0001", *cargs]) == 0
    progress = json.loads((cloud_runs / "m5a" / "progress.json").read_text(encoding="utf-8"))
    assert progress["done"] == [] and len(progress["not_started"]) == 6
    assert main(["cloud-train", "--configs", *keys, *cargs]) == 0
    records = sorted((cloud_runs / "m5a").rglob("*.job.json"))
    assert len(records) == 6
    rec = json.loads(records[0].read_text(encoding="utf-8"))
    assert rec["status"] == "ok" and rec["checkpoint_sha256"] and rec["provenance"]["frozen"]["plan"]
    assert not (tmp_path / "kernel" / "runs" / "registry.jsonl").exists()  # the cloud never logs trials
    # a rerun skips every finished job
    monkeypatch.setattr(m5a, "train", _no_training)
    assert main(["cloud-train", "--configs", *keys, *cargs]) == 0
    assert "0 done, 6 skipped" in capsys.readouterr().out
    # unknown configurations are refused
    assert main(["cloud-train", "--configs", "lstm-xl-A", *cargs]) == 2
    assert "not pre-registered" in capsys.readouterr().out

    # merge: dry run copies nothing, --apply copies, then local phase 2 trains nothing
    trials_before = len({json.loads(x)["config_hash"] for x in (runs / "registry.jsonl").read_text().splitlines()})
    src = str(tmp_path / "kernel")
    assert main(["merge-cloud-results", src, *s["plain"]]) == 0
    out = capsys.readouterr().out
    assert "6 new jobs" in out and "dry run" in out
    assert not (runs / "m5a" / "candidates" / keys[0]).exists()
    assert main(["merge-cloud-results", src, "--apply", *s["plain"]]) == 0
    assert (runs / "m5a" / "candidates" / keys[0] / "seed_1" / "V1.pt").exists()
    assert (runs / "m5a" / "candidates" / keys[0] / "seed_1" / "V1.cloud.json").exists()
    assert main(["train", "--phase", "2", *s["local"]]) == 0, capsys.readouterr().out
    entries = [json.loads(x) for x in (runs / "registry.jsonl").read_text().splitlines()]
    assert len({e["config_hash"] for e in entries}) == trials_before + 2 * 2  # 2 new configs x 2 directions
    # merging again: everything is already here
    assert main(["merge-cloud-results", src, *s["plain"]]) == 0
    assert "0 new jobs, 6 already here" in capsys.readouterr().out


def test_merge_refuses_duplicates_changed_frozen_configs_and_the_trial_cap(tmp_path, capsys, phase1_done):
    s = phase1_done
    key = f"momentum_transformer-s-{s['adopted']}"
    cloud_runs = tmp_path / "kernel" / "runs"
    shutil.copytree(tmp_path / "runs" / "m5a", cloud_runs / "m5a")
    assert main(["cloud-train", "--configs", key, *_cloud_args(tmp_path, s, "kernel/runs")]) == 0
    capsys.readouterr()
    # the same job from two kernels is a duplicate
    shutil.copytree(tmp_path / "kernel", tmp_path / "kernel2")
    assert main(["merge-cloud-results", str(tmp_path / "kernel"), str(tmp_path / "kernel2"), *s["plain"]]) == 1
    assert "appears twice" in capsys.readouterr().out
    # a record from a run with another gate is refused
    rec_path = next(cloud_runs.rglob("*.job.json"))
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["provenance"]["frozen"]["gate"] = "0" * 64
    bad = tmp_path / "bad" / rec_path.relative_to(tmp_path / "kernel")
    bad.parent.mkdir(parents=True)
    bad.write_text(json.dumps(rec), encoding="utf-8")
    assert main(["merge-cloud-results", str(tmp_path / "bad"), *s["plain"]]) == 1
    assert "different frozen configs" in capsys.readouterr().out
    # a checkpoint that does not match its record is refused
    tampered = tmp_path / "tampered"
    shutil.copytree(tmp_path / "kernel", tampered)
    rec_of_job = next(tampered.rglob("*.job.json"))  # a checkpoint the merge reads (it has a cloud record)
    rec_of_job.with_name(rec_of_job.name.replace(".job.json", ".pt")).write_bytes(b"not a checkpoint")
    assert main(["merge-cloud-results", str(tampered), *s["plain"]]) == 1
    # the trial cap: with a cap at the current count, two new trials are refused
    args = cli.build_parser().parse_args(["merge-cloud-results", "x", *s["plain"]])
    cfg = load_data_config(args.data_config)
    ctx = cli._m5a_context(args, cli._development_prices(args, cfg, load_experiment(args.config)))
    capped = replace(ctx, plan=replace(ctx.plan, trials=replace(ctx.plan.trials, cap=ctx.registry.trial_count() + 1)))
    with pytest.raises(m5a.TrialCapError):
        cloud.merge_plan(capped, [tmp_path / "kernel"], cli._frozen_hashes(args))


def test_a_failed_cloud_job_is_recorded_and_merged_into_the_registry(tmp_path, capsys, monkeypatch, phase1_done):
    s = phase1_done
    key = f"cross_sectional_net-s-{s['adopted']}"
    cloud_runs = tmp_path / "kernel" / "runs"
    shutil.copytree(tmp_path / "runs" / "m5a", cloud_runs / "m5a")

    def broken(job):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(m5a, "run_job", broken)
    assert main(["cloud-train", "--configs", key, *_cloud_args(tmp_path, s, "kernel/runs")]) == 1
    failed = list(cloud_runs.rglob("*.failed.json"))
    assert len(failed) == 1  # the run stops at the first failure
    assert main(["merge-cloud-results", str(tmp_path / "kernel"), "--apply", *s["plain"]]) == 0
    entries = [json.loads(x) for x in (tmp_path / "runs" / "registry.jsonl").read_text().splitlines()]
    assert entries[-1]["status"] == "failed" and entries[-1]["details"]["where"] == "cloud"


def test_drift_of_one_job_retrained_on_the_same_machine_is_zero(tmp_path, capsys, phase1_done):
    s = phase1_done
    assert (
        main(
            [
                "cloud-train",
                "--configs",
                "lstm-m-A",
                "--seeds",
                "1",
                "--folds",
                "V1",
                *_cloud_args(tmp_path, s, "drift/runs"),
            ]
        )
        == 0
    )
    cloud_m5a = tmp_path / "drift" / "runs" / "m5a"
    rec = json.loads((cloud_m5a / "candidates" / "lstm-m-A" / "seed_1" / "V1.job.json").read_text(encoding="utf-8"))
    assert rec["resumed_from_checkpoint"] is False  # trained from scratch
    args = ["cloud-drift", "--cloud-m5a", str(cloud_m5a), "--job-config", "lstm-m-A", "--seed", "1", "--fold", "V1"]
    assert main([*args, *s["plain"]]) == 0
    result = json.loads((tmp_path / "runs" / "m5a" / "drift" / "lstm-m-A-seed1-V1.json").read_text(encoding="utf-8"))
    assert result["max_abs_weight_diff"] == 0.0 and result["max_abs_position_diff"] == 0.0
    assert result["sharpe_diff"] == 0.0 and result["bitwise_equal_weights"] is True
