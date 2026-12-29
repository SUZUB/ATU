"""M5b holdout evaluation (FR-18, ADR 0022): locked without the owner's unlock file, run once, Gate B as
configs/gate.yaml, nothing trained. Tiny synthetic market only; the unlock file is created in tmp_path,
never in the repository."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from atu2.cli import main
from atu2.core.errors import HoldoutAccessError
from atu2.data.cache import BarCache
from atu2.datasets.holdout_guard import HoldoutGuard
from atu2.datasets.loader import load_final
from atu2.experiments import m5a, m5b
from atu2.experiments.m5a import Candidate
from atu2.experiments.registry import Registry
from tests.experiments.test_m5a import _cli_args, _tiny_plan
from tests.synthetic.frames import write_cache
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]


def _market_with_holdout(root: Path) -> None:
    """2250 sessions from 2016-01-04: development data plus about 180 holdout sessions after 2023-12-05."""
    market = planted_trend(n_assets=4, n_days=2250, seed=5, start="2016-01-04")
    market = replace(market, prices=market.prices.rename(columns={"A00": "SPY"}))
    write_cache(market, root / "cache", seed=5)


def _no_data(*a, **k):
    raise AssertionError("data was read")


def test_the_repository_has_no_unlock_file():
    assert not (REPO / "holdout_unlock.txt").exists()


def test_final_evaluation_raises_without_the_unlock_file_before_reading_any_data(tmp_path, monkeypatch):
    monkeypatch.setattr(BarCache, "read", _no_data)
    plan, record = _tiny_plan(tmp_path, cap=100)
    with pytest.raises(HoldoutAccessError, match=r"holdout_unlock\.txt"):
        main(["evaluate", "--final", "--repo", str(tmp_path), *_cli_args(tmp_path, plan, record, "runs")[:-2]])


def test_final_loader_and_evaluation_refuse_a_closed_guard(tmp_path):
    closed = HoldoutGuard(pd.Timestamp("2023-12-05"))
    with pytest.raises(HoldoutAccessError):
        load_final(BarCache(tmp_path, "iex"), ["SPY"], closed, None, 0)  # type: ignore[arg-type]
    with pytest.raises(HoldoutAccessError):
        m5b.evaluate_holdout(SimpleNamespace(guard=closed), None, "", None, 0)  # type: ignore[arg-type]


def test_neighbours_replace_one_member_by_an_adjacent_setting():
    ctx = SimpleNamespace(plan=SimpleNamespace(models={"lstm": dict.fromkeys("sml"), "kronos_small": {"features": 0}}))
    members = [Candidate("lstm", "m", "A"), Candidate("kronos_small", "features", "kronos")]
    sets = m5b.neighbour_sets(ctx, members)  # type: ignore[arg-type]
    assert [label for label, _ in sets] == ["lstm-m-A -> lstm-s-A", "lstm-m-A -> lstm-l-A"]
    assert sets[0][1] == [Candidate("lstm", "s", "A"), members[1]]
    assert m5b.neighbour_settings(ctx, Candidate("lstm", "s", "A")) == ["m"]  # type: ignore[arg-type]


def test_kronos_slice_starts_at_the_first_session_on_or_after_the_cutoff_slice_date():
    ctx = SimpleNamespace(plan=SimpleNamespace(m5b=SimpleNamespace(kronos_post_cutoff_slice_start="2024-07-01")))
    dates = pd.bdate_range("2024-06-25", "2024-07-10").drop(pd.Timestamp("2024-07-01"))
    assert m5b._slice_start(ctx, dates) == pd.Timestamp("2024-07-02")  # type: ignore[arg-type]
    assert m5b._slice_start(ctx, dates[:3]) is None  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def phase3_done(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("m5b")
    _market_with_holdout(root)
    plan, record = _tiny_plan(root, cap=100)
    args = _cli_args(root, plan, record, "runs")
    for phase in ("1", "2", "3"):
        assert main(["train", "--phase", phase, *args]) == 0
    return {"root": root, "args": args}


def _final(root: Path, args: list[str]) -> int:
    return main(["evaluate", "--final", "--repo", str(root), *args[:-2]])  # no --workers


def test_holdout_evaluation_end_to_end_from_checkpoints_only(phase3_done, tmp_path, capsys, monkeypatch):
    src = phase3_done["root"]
    root = tmp_path / "w"
    shutil.copytree(src, root)
    args = [a.replace(str(src), str(root)) for a in phase3_done["args"]]
    registry = Registry(root / "runs" / "registry.jsonl")
    trials = registry.trial_count()
    (root / "holdout_unlock.txt").write_text("owner unlock (test only)\n", encoding="utf-8")
    monkeypatch.setattr(m5a, "train", _no_data)  # nothing is trained
    assert _final(root, args) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "M5b ensemble:" in out
    r = json.loads((root / "runs" / "m5b" / "holdout.json").read_text(encoding="utf-8"))
    assert r["first"] >= "2023-12-05" and r["sessions"] > 100 and r["verdict"] in ("PASS", "FAIL")
    assert r["trial_count"] == trials and registry.trial_count() == trials  # logged without a new trial
    assert len(r["reproduced_validation_positions"]) == 2 * len(r["members"])  # seeds 1 and 2 of each member
    checks = {c["name"]: c for c in r["long_short"]["gate"]["checks"]}
    assert set(checks) == {
        "net_sharpe_at_central_cost",
        "deflated_sharpe_probability",
        "breakeven_cost_multiple",
        "placebo_p_value",
        "neighbour_sharpe_retention",
    }
    placebo = checks["placebo_p_value"]
    assert placebo["threshold"] == 0.10 and placebo["passed"] == (placebo["value"] > 0.10)  # gate.yaml wording
    assert not checks["neighbour_sharpe_retention"]["passed"]  # the tiny plan has one setting per model
    assert "kronos_post_cutoff" not in r["long_short"]
    assert set(r["long_short"]["metrics"]["sharpe"]) == {"0", "1", "2", "3", "5"}
    md = (root / "runs" / "m5b" / "report.md").read_text(encoding="utf-8")
    assert "ABOVE the threshold" in md and (root / "runs" / "m5b" / "report.html").exists()
    logged = [e for e in registry.entries() if e["details"].get("experiment") == "m5b"]
    assert [e["status"] for e in logged] == ["holdout", "holdout"]
    # run once: a second evaluation refuses and changes nothing
    before = (root / "runs" / "m5b" / "holdout.json").read_bytes()
    assert _final(root, args) == 1
    assert "already evaluated" in capsys.readouterr().out
    assert (root / "runs" / "m5b" / "holdout.json").read_bytes() == before


def test_holdout_evaluation_stops_on_missing_checkpoints(phase3_done, tmp_path, capsys):
    src = phase3_done["root"]
    root = tmp_path / "w"
    shutil.copytree(src, root)
    args = [a.replace(str(src), str(root)) for a in phase3_done["args"]]
    member = json.loads((root / "runs" / "m5a" / "phase3.json").read_text(encoding="utf-8"))["members"][0]
    (root / "runs" / "m5a" / "candidates" / member / "seed_2" / "V3.pt").unlink()
    (root / "holdout_unlock.txt").write_text("owner unlock (test only)\n", encoding="utf-8")
    assert _final(root, args) == 1
    assert f"{member}/seed_2/V3" in capsys.readouterr().out
    assert not (root / "runs" / "m5b").exists()


def test_paper_dry_run_with_the_frozen_ensemble_after_a_passed_gate(phase3_done, tmp_path, capsys, monkeypatch):
    """The ensemble signal from saved checkpoints only (no training), in a dry run without network."""
    src = phase3_done["root"]
    root = tmp_path / "w"
    shutil.copytree(src, root)
    args = [a.replace(str(src), str(root)) for a in phase3_done["args"]][:-2]
    (root / "holdout_unlock.txt").write_text("owner unlock (test only)\n", encoding="utf-8")
    (root / "runs" / "m5b").mkdir(parents=True)
    (root / "runs" / "m5b" / "holdout.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
    monkeypatch.setattr(m5a, "train", _no_data)
    last = planted_trend(n_assets=4, n_days=2250, seed=5, start="2016-01-04").prices.index[-1]
    now = pd.Timestamp(f"{last.date()} 21:00", tz="America/New_York").isoformat()
    code = main(["paper", "run", "--repo", str(root), "--now", now, *args])
    out = capsys.readouterr().out
    assert code in (0, 5), out
    assert "DRY RUN" in out and "frozen ensemble" in out and "invalid model output" not in out
    run = json.loads((root / "runs" / "paper" / str(last.date()) / "run-dry-run.json").read_text(encoding="utf-8"))
    assert run["mode"] == "trade" and run["signal"]["name"] == "ensemble"
