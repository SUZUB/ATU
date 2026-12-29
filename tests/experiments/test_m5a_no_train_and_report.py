"""Phase 3 and the report from saved jobs only (no training), and the report's job inventory with the
missing jobs listed; tiny synthetic market (smoke budget, tests/training/test_smoke_budget.py)."""

import json
import shutil

import pytest

from atu2.cli import main
from atu2.evaluation.report import markdown_page
from atu2.experiments import m5a
from tests.experiments.test_m5a import _cached_market, _cli_args, _tiny_plan


def _no_training(*a, **k):
    raise AssertionError("training ran in a no-training run")


@pytest.fixture(scope="module")
def phases_1_2(tmp_path_factory) -> dict:
    """Phases 1 and 2 of the tiny plan (1 seed); phase 3 of that plan needs a second seed."""
    root = tmp_path_factory.mktemp("m5a_nt")
    _cached_market(root)
    plan, record = _tiny_plan(root, cap=100)
    args = _cli_args(root, plan, record, "runs")
    for phase in ("1", "2"):
        assert main(["train", "--phase", phase, *args]) == 0
    return {"root": root, "args": args}


def test_report_lists_phases_not_run_and_every_missing_job(phases_1_2, capsys):
    root, args = phases_1_2["root"], phases_1_2["args"]
    assert main(["train", "--phase", "0", *args]) == 0
    capsys.readouterr()
    out = root / "runs" / "m5a"
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "- phase 3: not run yet" in md and "## Status: phases and jobs" in md
    # phase 3 (seeds 1, 2) has not run: only its 2-3 members, chosen by the frozen rule, miss seed 2
    rows = [r for r in md.splitlines() if r.startswith("| ") and "/" in r.split("|")[2]]
    short = [r for r in rows if r.endswith("| seed_2/V1, seed_2/V2, seed_2/V3 |")]
    assert 2 <= len(short) <= 3 and all("| 3/6 | 1/2 |" in r for r in short)
    assert all(r.endswith("| none |") for r in rows if r not in short)
    assert f"Missing jobs in total: {3 * len(short)}." in md
    page = (out / "report.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "<table>" in page and "<h2>Status: phases and jobs</h2>" in page


def test_phase_3_without_training_refuses_and_lists_the_missing_jobs(phases_1_2, capsys, monkeypatch):
    root, args = phases_1_2["root"], phases_1_2["args"]
    monkeypatch.setattr(m5a, "train", _no_training)
    registry = (root / "runs" / "registry.jsonl").read_text(encoding="utf-8")
    assert main(["train", "--phase", "3", "--no-train", *args]) == 1
    out = capsys.readouterr().out
    assert "STOP:" in out and "training is off" in out and "seed_2/V1" in out
    assert not (root / "runs" / "m5a" / "phase3.json").exists()
    assert (root / "runs" / "registry.jsonl").read_text(encoding="utf-8") == registry  # nothing logged


def test_phase_3_from_saved_jobs_only_matches_the_trained_run(phases_1_2, capsys, monkeypatch, tmp_path):
    root, args = phases_1_2["root"], phases_1_2["args"]
    work = tmp_path / "copy"
    shutil.copytree(root, work)
    wargs = [a.replace(str(root), str(work)) for a in args]
    assert main(["train", "--phase", "3", *wargs]) == 0  # trains the second seed of the members
    first = json.loads((work / "runs" / "m5a" / "phase3.json").read_text(encoding="utf-8"))
    (work / "runs" / "m5a" / "phase3.json").unlink()
    for seed_dir in (work / "runs" / "m5a" / "candidates").glob("*/seed_2"):
        (seed_dir / "positions.parquet").unlink()  # only the checkpoints are left
    monkeypatch.setattr(m5a, "train", _no_training)
    assert main(["train", "--phase", "3", "--no-train", *wargs]) == 0, capsys.readouterr().out
    again = json.loads((work / "runs" / "m5a" / "phase3.json").read_text(encoding="utf-8"))
    assert again["members"] == first["members"]
    for d in m5a.DIRECTIONS:
        assert again[d]["sharpe"] == first[d]["sharpe"] and again[d]["fold_sharpe"] == first[d]["fold_sharpe"]


def test_markdown_page_escapes_everything():
    page = markdown_page("# T <b>\n\n| a | b |\n|---|---|\n| <script>x</script> | `c` |\n- **ok**\n", "t")
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "<code>c</code>" in page and "<b>ok</b>" in page and "<h1>T &lt;b&gt;</h1>" in page
