"""M5a runner: the frozen plan, selection rules, stop rules and an end-to-end run of the three
phases on a synthetic market through the command line (T-E2E-1 for `atu2 train`)."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from atu2.cli import main
from atu2.core.errors import ConfigTypeError, HashMismatchError
from atu2.core.plan import load_plan, plan_hash, worst_case_new_trials
from atu2.experiments import m5a
from tests.synthetic.frames import write_cache
from tests.synthetic.generators import planted_trend

REPO = Path(__file__).resolve().parents[2]
PLAN_PATH = REPO / "configs" / "experiment_plan.yaml"


def test_plan_is_frozen_and_within_the_trial_cap(tmp_path):
    plan = load_plan(PLAN_PATH, REPO / "configs" / "experiment_plan.sha256")
    assert worst_case_new_trials(plan) == plan.trials.worst_case_new == 32
    assert 40 + plan.trials.worst_case_new <= plan.trials.cap == 100
    # amendment 1 (ADR 0020): 9 seeds everywhere, stop rule on seed medians, Kronos cutoff and M5b slice
    assert plan.version == 2
    assert plan.phases.phase1.seeds == plan.phases.phase2.seeds == plan.phases.phase3.seeds == tuple(range(1, 10))
    assert plan.stop_rules.max_plausible_net_sharpe == 2.0
    assert set(plan.stop_rules.applies_to) == {"per_fold_seed_median", "stitched_seed_median"}
    assert plan.kronos.pretraining_data_cutoff == "2024-06-30" and plan.kronos.pretraining_includes_us_etfs
    assert plan.m5b.kronos_post_cutoff_slice_start == "2024-07-01"
    assert plan.trials.identity_plan_hash.startswith("792be19f")
    assert all(len(s) <= 3 for s in plan.models.values())
    assert plan.folds.embargo_sessions == 21 and plan.loss.cost_bps == 2.0 and plan.loss.max_gross_exposure == 2.0
    (tmp_path / "configs").mkdir()
    (tmp_path / "docs").mkdir()
    shutil.copy(PLAN_PATH, tmp_path / "configs" / "p.yaml")
    shutil.copy(REPO / "docs" / "experiment_plan.md", tmp_path / "docs" / "experiment_plan.md")
    assert plan_hash(tmp_path / "configs" / "p.yaml") == plan_hash(PLAN_PATH)
    doc = tmp_path / "docs" / "experiment_plan.md"
    doc.write_text(doc.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    with pytest.raises(HashMismatchError):
        load_plan(tmp_path / "configs" / "p.yaml", REPO / "configs" / "experiment_plan.sha256")
    data = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    data["models"]["lstm"]["xl"] = {"hidden": 128, "dropout": 0.3}
    (tmp_path / "configs" / "p.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigTypeError):
        load_plan(tmp_path / "configs" / "p.yaml")
    data = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    data["m5b"]["kronos_post_cutoff_slice_start"] = "2024-06-01"  # inside the pretraining period
    (tmp_path / "configs" / "p.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigTypeError):
        load_plan(tmp_path / "configs" / "p.yaml")


def _res(model, sharpe, folds):
    return {
        "candidate": {"model": model, "setting": "s", "feature_set": "B"},
        "long_short": {"sharpe": {"2": sharpe}, "fold_sharpe": dict(zip(["V1", "V2", "V3"], folds, strict=True))},
    }


def _ctx_for_selection():
    plan = load_plan(PLAN_PATH)
    return type("C", (), {"plan": plan, "central_bps": 2.0})()


def test_selection_rules_and_the_kronos_entry_rule():
    assert m5a.wins({"V1": 1, "V2": 0, "V3": 2}, {"V1": 0.5, "V2": 0, "V3": 3}) == 1  # ties are not wins
    p2 = {
        "results": {
            "l": _res("lstm", 0.5, [0.4, 0.6, 0.5]),
            "t": _res("momentum_transformer", 0.4, [0.3, 0.5, 0.4]),
            "x": _res("cross_sectional_net", 0.2, [0.1, 0.2, 0.3]),
            "k": _res("kronos_small", 0.9, [0.9, 0.9, 0.2]),
        },
        "best_setting": {"lstm": "l", "momentum_transformer": "t", "cross_sectional_net": "x", "kronos_small": "k"},
    }
    members, reasons = m5a.choose_members(_ctx_for_selection(), p2)
    assert members == ["l", "t", "x"]  # Kronos does not beat everyone in V3; the third is positive
    assert any("does not beat" in r for r in reasons)
    p2["results"]["x"] = _res("cross_sectional_net", -0.1, [0, 0, 0])
    p2["results"]["k"] = _res("kronos_small", 0.9, [0.9, 0.9, 0.9])
    members, _ = m5a.choose_members(_ctx_for_selection(), p2)
    assert members == ["k", "l", "t"]


def test_stop_rule_and_trial_cap():
    ctx = type("C", (), {"plan": load_plan(PLAN_PATH), "central_bps": 2.0})()
    ok = {"sharpe": {"2": 1.9}, "fold_sharpe": {"V1": 1.0, "V2": 1.9, "V3": 0.1}}
    m5a._check_plausible(ctx, "x", ok)
    with pytest.raises(m5a.ImplausibleResultError):
        m5a._check_plausible(ctx, "x", {**ok, "fold_sharpe": {"V1": 2.5, "V2": 0, "V3": 0}})
    with pytest.raises(m5a.ImplausibleResultError):
        m5a._check_plausible(ctx, "x", {**ok, "sharpe": {"2": 2.01}})

    # ADR 0020: one seed above the limit is a flag, not a stop; the medians decide
    def seed_metrics(stitched, v1):
        block = {"sharpe": v1, "ann_return": 0.1, "ann_vol": 0.1, "gross": 0.5}
        return {"sharpe": {"2": stitched}, "fold_sharpe": {"V1": v1, "V2": 0.1, "V3": 0.2}, "folds": {"V1": block}}

    per_seed = {1: seed_metrics(0.9, 2.09), 2: seed_metrics(0.1, 1.1), 3: seed_metrics(0.5, 1.3)}
    assert m5a._above(ctx, per_seed[1]) == ["V1"] and m5a._above(ctx, per_seed[2]) == []
    summary = m5a.summarise(per_seed, seed_metrics(0.6, 1.5))
    assert summary["fold_sharpe"]["V1"] == 1.3 and summary["sharpe"]["2"] == 0.5
    assert summary["mean"]["fold_sharpe"]["V1"] == pytest.approx((2.09 + 1.1 + 1.3) / 3)
    assert summary["sharpe_spread"]["2"] == [0.1, 0.9] and summary["seed_averaged"]["sharpe"]["2"] == 0.6
    m5a._check_plausible(ctx, "x", summary)
    per_seed[2] = seed_metrics(0.1, 2.2)
    with pytest.raises(m5a.ImplausibleResultError):
        m5a._check_plausible(ctx, "x", m5a.summarise(per_seed, seed_metrics(0.6, 1.5)))
    frames = [pd.DataFrame([[1.0, np.nan]]), pd.DataFrame([[3.0, 1.0]])]
    assert m5a.mean_frames(frames).iloc[0, 0] == 2.0 and np.isnan(m5a.mean_frames(frames).iloc[0, 1])


class _Registry:
    def __init__(self, entries):
        self._e = entries

    def entries(self):
        return self._e


def test_projected_trial_count_counts_directions_and_stops_above_the_cap():
    plan = load_plan(PLAN_PATH)
    said = []
    base = [{"config_hash": f"b{i}", "details": {"experiment": "m2"}} for i in range(40)]
    done = [{"config_hash": f"m{i}", "details": {"experiment": "m5a"}} for i in range(5)]
    seeds = [{"config_hash": "m0", "details": {"experiment": "m5a"}}] * 8  # seeds do not add trials
    ctx = type("C", (), {"plan": plan, "registry": _Registry(base + done + seeds), "say": said.append})()
    p = m5a.check_projection(ctx)
    assert p == {"outside_m5a": 40, "m5a_logged": 5, "m5a_planned": 32, "projected_total": 72, "cap": 100}
    assert "72" in said[0]
    ctx.registry = _Registry(base + [{"config_hash": f"x{i}", "details": {}} for i in range(30)])
    with pytest.raises(m5a.TrialCapError):
        m5a.check_projection(ctx)


def _tiny_plan(tmp_path: Path, cap: int, limit: float = 99.0, seeds: tuple[int, ...] = (1,)) -> tuple[Path, Path]:
    data = yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8"))
    data["training"].update(window_days=5, block_days=21, blocks_per_step=2, max_epochs=2, patience=1, torch_threads=1)
    data["models"] = {
        "lstm": {"m": {"hidden": 4, "dropout": 0.1}},
        "momentum_transformer": {"s": {"hidden": 4, "heads": 2, "dropout": 0.1}},
        "cross_sectional_net": {"s": {"hidden": 4, "heads": 2, "layers": 1, "dropout": 0.1}},
    }
    data["phases"]["phase1"]["seeds"] = list(seeds)
    data["phases"]["phase2"].update(
        seeds=[1], candidates={"lstm": ["m"], "momentum_transformer": ["s"], "cross_sectional_net": ["s"]}
    )
    data["phases"]["phase3"]["seeds"] = [1, 2]
    data["trials"].update(cap=cap, worst_case_new=2 * (5 + 2 + 1))
    data["stop_rules"]["max_plausible_net_sharpe"] = limit  # synthetic trends are allowed to be strong
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "docs" / "experiment_plan.md", tmp_path / "docs" / "experiment_plan.md")
    plan = tmp_path / "configs" / "plan.yaml"
    plan.write_text(yaml.safe_dump(data), encoding="utf-8")
    record = tmp_path / "configs" / "plan.sha256"
    record.write_text(plan_hash(plan) + "  plan.yaml\n", encoding="utf-8")
    return plan, record


def test_t_e2e_three_phases_on_a_synthetic_market(tmp_path, capsys):
    market = planted_trend(n_assets=4, n_days=2000, seed=5, start="2016-01-04")
    market = replace(market, prices=market.prices.rename(columns={"A00": "SPY"}))
    write_cache(market, tmp_path / "cache", seed=5)
    plan, record = _tiny_plan(tmp_path, cap=100)
    common = [
        "--data-dir",
        str(tmp_path / "cache"),
        "--all-cached",
        "--plan",
        str(plan),
        "--plan-record",
        str(record),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--workers",
        "1",
    ]
    for phase in ("1", "2", "3"):
        assert main(["train", "--phase", phase, *common]) == 0, capsys.readouterr().out
    assert main(["train", "--phase", "0", *common]) == 0
    out = tmp_path / "runs" / "m5a"
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Phase 1" in report and "proposed ensemble" in report and "tsmom/long_short" in report
    assert "seed-avg" in report and "Baselines per fold" in report and "ann vol" in report
    p1 = json.loads((out / "phase1.json").read_text(encoding="utf-8"))
    assert p1["adopted_base"] in ("A", "B", "C") and set(p1["results"]) == {"A", "B", "C", "F", "P"}
    assert p1["decisions"][-1]["challenger"] == "F" and "vs_placebo_fold_wins" in p1["decisions"][-1]
    assert set(p1["baselines"]["tsmom/long_short"]["folds"]) == {"V1", "V2", "V3"}
    a = p1["results"]["A"]["long_short"]
    assert {"median", "mean", "seed_averaged"} <= set(a) and {"ann_return", "ann_vol", "gross"} <= set(a["folds"]["V1"])
    p3 = json.loads((out / "phase3.json").read_text(encoding="utf-8"))
    assert 2 <= len(p3["members"]) <= 3 and set(p3["baselines"]) >= {"tsmom/long_short", "macd/long_flat"}
    assert p3["long_short"]["last"] <= "2023-12-04" and p3["long_short"]["first"] >= "2020-01-02"
    entries = [
        json.loads(line) for line in (tmp_path / "runs" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len({e["config_hash"] for e in entries}) == p3["trial_count"] <= 16
    # resumable: re-running phase 1 trains nothing new and adds no trial
    before = p3["trial_count"]
    assert main(["train", "--phase", "1", *common]) == 0
    assert "training" not in capsys.readouterr().out.split("phase 1:")[-1]
    entries = [
        json.loads(line) for line in (tmp_path / "runs" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len({e["config_hash"] for e in entries}) == before
    # trial cap: a fresh runs folder with a cap of 3 stops before the second configuration
    plan2, record2 = _tiny_plan(tmp_path / "capped", cap=3)
    capped = [
        *common[:3],
        "--plan",
        str(plan2),
        "--plan-record",
        str(record2),
        "--runs-dir",
        str(tmp_path / "r2"),
        "--workers",
        "1",
    ]
    assert main(["train", "--phase", "1", *capped]) == 4


def _cli_args(tmp_path: Path, plan: Path, record: Path, runs: str) -> list[str]:
    return [
        "--data-dir",
        str(tmp_path / "cache"),
        "--all-cached",
        "--plan",
        str(plan),
        "--plan-record",
        str(record),
        "--runs-dir",
        str(tmp_path / runs),
        "--workers",
        "1",
    ]


def _cached_market(tmp_path: Path) -> None:
    market = planted_trend(n_assets=4, n_days=2000, seed=5, start="2016-01-04")
    market = replace(market, prices=market.prices.rename(columns={"A00": "SPY"}))
    write_cache(market, tmp_path / "cache", seed=5)


def test_flagged_seeds_get_a_leakage_recheck_and_the_median_stop_is_logged(tmp_path, capsys):
    """ADR 0020: a seed above the limit triggers the re-check (passes on clean inputs); the medians stop."""
    _cached_market(tmp_path)
    plan, record = _tiny_plan(tmp_path, cap=100, limit=-99.0, seeds=(1, 2))
    assert main(["train", "--phase", "1", *_cli_args(tmp_path, plan, record, "runs")]) == 3
    out = capsys.readouterr().out
    assert "FLAG lstm-m-A" in out and "leakage re-check passed" in out and "STOP:" in out
    entries = (tmp_path / "runs" / "registry.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(entries) == 2  # both seeds of long/short are logged before the stop (they count as a trial)


def test_leakage_recheck_catches_look_ahead_inputs(tmp_path, capsys, monkeypatch):
    """A planted look-ahead input (tomorrow's close) fails the re-check and stops the run."""
    _cached_market(tmp_path)
    plan, record = _tiny_plan(tmp_path, cap=100, limit=-99.0)
    clean = m5a.raw_inputs

    def leaky(ctx, cand):
        x = clean(ctx, cand)
        ahead = ctx.prices.adj_close.pct_change().shift(-1).to_numpy(dtype=np.float32)
        return np.concatenate([x, ahead[:, :, None]], axis=-1)

    monkeypatch.setattr(m5a, "raw_inputs", leaky)
    assert main(["train", "--phase", "1", *_cli_args(tmp_path, plan, record, "runs")]) == 3
    out = capsys.readouterr().out
    assert "leakage re-check FAILED" in out and "STOP:" in out


def test_interrupted_configuration_resumes_from_checkpoints_without_training(tmp_path, capsys, monkeypatch):
    """A pause mid-configuration: finished jobs are rebuilt from their checkpoints, bitwise, untrained."""
    _cached_market(tmp_path)
    plan, record = _tiny_plan(tmp_path, cap=100, seeds=(1, 2))
    args = _cli_args(tmp_path, plan, record, "runs")
    assert main(["train", "--phase", "1", *args]) == 0
    seed_dir = tmp_path / "runs" / "m5a" / "candidates" / "lstm-m-A" / "seed_2"
    before = pd.read_parquet(seed_dir / "positions.parquet")
    trials = (tmp_path / "runs" / "registry.jsonl").read_text(encoding="utf-8")
    # simulate the pause: the seed's positions were never written, only its fold checkpoints
    (seed_dir / "positions.parquet").unlink()
    (seed_dir / "training.json").unlink()
    assert sorted(p.name for p in seed_dir.iterdir()) == ["V1.pt", "V2.pt", "V3.pt"]

    def no_training(*a, **k):
        raise AssertionError("a job with a checkpoint was trained again")

    monkeypatch.setattr(m5a, "train", no_training)
    assert main(["train", "--phase", "1", *args]) == 0
    pd.testing.assert_frame_equal(pd.read_parquet(seed_dir / "positions.parquet"), before, check_exact=True)
    summary = json.loads((seed_dir / "training.json").read_text(encoding="utf-8"))
    assert all(r["resumed_from_checkpoint"] for r in summary) and len(summary) == 3
    entries = [json.loads(x) for x in (tmp_path / "runs" / "registry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({e["config_hash"] for e in entries}) == len({json.loads(x)["config_hash"] for x in trials.splitlines()})
    assert not list((tmp_path / "runs").rglob("*.tmp"))
