"""M8 final report from whatever exists (reads files only; nothing is run)."""

import json

from atu2.cli import main


def test_final_report_with_nothing_run_yet(tmp_path, capsys):
    runs = tmp_path / "runs"
    assert main(["final-report", "--runs-dir", str(runs), "--repo", str(tmp_path)]) == 0
    md = (runs / "final_report.md").read_text(encoding="utf-8")
    for text in (
        "phase 1 (feature sets): not run yet",
        "phase 3 (ensemble): not run yet",
        "the holdout is locked",
        "Paper trading",
        "not started",
        "gate hash `ffea7119",
        "trials used: 0 of the cap 100",
        "docs/cloud_training.md",
        "FAIL is the expected outcome",
    ):
        assert text in md, text
    assert (runs / "final_report.html").read_text(encoding="utf-8").startswith("<!doctype html>")
    capsys.readouterr()


def test_final_report_lists_existing_results(tmp_path, capsys):
    runs = tmp_path / "runs"
    m5a = runs / "m5a"
    m5a.mkdir(parents=True)
    res = {"long_short": {"sharpe": {"2": 0.31}}, "long_flat": {"sharpe": {"2": 0.45}}}
    (m5a / "phase1.json").write_text(json.dumps({"adopted": "A", "results": {"A": res}}), encoding="utf-8")
    (m5a / "phase2.json").write_text(json.dumps({"partial": True, "results": {"lstm-m-A": res}}), encoding="utf-8")
    (runs / "m5b").mkdir()
    check = {"passed": False, "reason": "deflated Sharpe probability 0.40 with 72 trial(s) (must be >= 0.95)"}
    (runs / "m5b" / "holdout.json").write_text(
        json.dumps({"verdict": "FAIL", "main_direction": "long_short", "long_short": {"gate": {"checks": [check]}}}),
        encoding="utf-8",
    )
    (runs / "paper").mkdir()
    (runs / "paper" / "journal.jsonl").write_text(
        json.dumps({"session": "2027-01-04", "send": False}) + "\n", encoding="utf-8"
    )
    assert main(["final-report", "--runs-dir", str(runs), "--repo", str(tmp_path)]) == 0
    md = (runs / "final_report.md").read_text(encoding="utf-8")
    assert "adopted set **A**" in md and "| A | 0.31 | 0.45 |" in md
    assert "phase 2 (models and settings): partial" in md and "| lstm-m-A | 0.31 | 0.45 |" in md
    assert "verdict on long_short: **FAIL**" in md and "FAIL: deflated Sharpe probability 0.40" in md
    assert "runs logged: 1 (0 with paper orders); last session 2027-01-04" in md
    assert "kill switch: not engaged" in md
    capsys.readouterr()
