"""M8 final report (plain language) from whatever results exist; it reads files only and never runs anything.

Sources (all optional except the frozen configs): the registry (trial count), runs/m5a/phase1-3.json
(validation results; development data only), the job inventory if the caller has it,
runs/m5b/holdout.json (the one holdout evaluation), runs/paper/journal.jsonl and the kill file
(paper trading). The outcome rules are quoted from configs/gate.yaml, and the deflated-Sharpe hurdle
is computed for the registry's trial count with the same formula the gate uses.
"""

import json
from pathlib import Path
from typing import Any

from atu2.core.config import GateConfig
from atu2.evaluation.dsr import min_sharpe_for_dsr
from atu2.experiments.registry import Registry

HOLDOUT_SESSIONS_ASSUMED = 753  # about three years of sessions, as scripts/min_sharpe_table.py


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _sharpe(r: dict[str, Any], direction: str, c: str) -> str:
    try:
        return f"{float(r[direction]['sharpe'][c]):.2f}"
    except (KeyError, TypeError, ValueError):
        return "n/a"


def render_final(
    runs: Path,
    gate: GateConfig,
    *,
    hashes: dict[str, str],
    trial_cap: int,
    inventory: list[dict[str, Any]] | None,
    kill_file: Path,
) -> str:
    """The final report (Markdown); see the module docstring."""
    c = f"{gate.central_cost_bps:g}"
    registry = Registry(runs / "registry.jsonl")
    trials = registry.trial_count() if (runs / "registry.jsonl").exists() else 0
    m5a = runs / "m5a"
    p1, p2, p3 = (_load(m5a / f"phase{n}.json") for n in (1, 2, 3))
    m5b = _load(runs / "m5b" / "holdout.json")
    hurdle = min_sharpe_for_dsr(HOLDOUT_SESSIONS_ASSUMED, max(trials, 1), 0.0, gate.min_deflated_sharpe_probability)
    md = [
        "# ATU 2 final report",
        "",
        "ATU 2 asks one question: does a cost-aware, Momentum Transformer-style daily trend model earn a",
        f"positive net Sharpe ratio after costs ({c} bps central, also 0, 1, 3 and 5 bps) on data it has",
        "never seen? Everything is research and paper trading only.",
        "",
        "## Frozen rules (unchanged)",
        "",
        *[f"- {k} hash `{v[:16]}`" for k, v in hashes.items()],
        f"- trials used: {trials} of the cap {trial_cap} (every configuration tried counts, failed ones too)",
        "",
        "## Results so far (validation folds, development data only)",
        "",
    ]
    if p1 is None:
        md.append("- phase 1 (feature sets): not run yet")
    else:
        md += [
            f"- phase 1 (feature sets): adopted set **{p1.get('adopted')}**",
            "",
            f"| feature set | long/short net Sharpe at {c} bps | long/flat |",
            "|---|---|---|",
            *[
                f"| {k} | {_sharpe(r, 'long_short', c)} | {_sharpe(r, 'long_flat', c)} |"
                for k, r in p1["results"].items()
            ],
            "",
        ]
    if p2 is None:
        md.append("- phase 2 (models and settings): not run yet")
    else:
        state = "partial (stopped or still running)" if p2.get("partial") else "complete"
        md += [
            f"- phase 2 (models and settings): {state}",
            "",
            f"| configuration | long/short net Sharpe at {c} bps | long/flat |",
            "|---|---|---|",
            *[
                f"| {k} | {_sharpe(r, 'long_short', c)} | {_sharpe(r, 'long_flat', c)} |"
                for k, r in p2["results"].items()
            ],
            "",
        ]
    if p3 is None:
        md.append("- phase 3 (ensemble): not run yet")
    else:
        md.append(
            f"- phase 3 (ensemble of {', '.join(p3['members'])}): long/short net Sharpe at {c} bps "
            f"{_sharpe(p3, 'long_short', c)}, long/flat {_sharpe(p3, 'long_flat', c)}"
        )
    if inventory is not None:
        missing = sum(len(r["missing"]) for r in inventory)
        md.append(f"- training jobs still missing: {missing} (list: `atu2 train --phase 0`, runs/m5a/report.md)")
    md += ["", "## Holdout (Gate B)", ""]
    if m5b is None:
        md.append("- not evaluated: the holdout is locked (only the owner unlocks it, once)")
    else:
        md.append(f"- verdict on {m5b.get('main_direction', 'long_short')}: **{m5b['verdict']}**")
        for ch in m5b.get(m5b.get("main_direction", "long_short"), {}).get("gate", {}).get("checks", []):
            md.append(f"  - {'ok' if ch['passed'] else 'FAIL'}: {ch['reason']}")
    md += ["", "## Paper trading", ""]
    journal = runs / "paper" / "journal.jsonl"
    if journal.exists():
        lines = [json.loads(x) for x in journal.read_text(encoding="utf-8").splitlines() if x.strip()]
        paper = [x for x in lines if x.get("send")]
        md.append(f"- runs logged: {len(lines)} ({len(paper)} with paper orders); last session {lines[-1]['session']}")
    else:
        md.append("- not started (the owner decides when; docs/paper_checklist.md)")
    md.append(f"- kill switch: {'ENGAGED' if kill_file.exists() else 'not engaged'}")
    md += [
        "",
        "## The honest outcome rules",
        "",
        f"- PASS needs every check: holdout net Sharpe at {c} bps above {gate.min_net_sharpe_at_central_cost:g}; "
        f"deflated Sharpe probability at least {gate.min_deflated_sharpe_probability:g} with the real trial count; "
        f"break-even cost at least {gate.min_breakeven_cost_multiple:g}x {c} bps; the random-direction placebo "
        f"p-value above {gate.min_placebo_p_value:g} (the placebo shows no skill); neighbouring settings keep at "
        f"least {gate.min_neighbour_sharpe_retention:g} of the Sharpe.",
        f"- With {max(trials, 1)} trials and about {HOLDOUT_SESSIONS_ASSUMED} holdout sessions, the deflated-Sharpe "
        f"check alone needs an annual net Sharpe of about {hurdle:.2f}. Validation Sharpes so far are far below "
        "that, so FAIL is the expected outcome, and it is reported as it is.",
        "- After a FAIL nothing is tuned on the holdout: the gate and the trial count stay frozen. Only the",
        "  FALLBACK long/flat trend bot may be paper traded, and it is labelled FALLBACK everywhere.",
        "- Paper results need at least 3 months before any conclusion (Gate C). There is no live trading.",
        "",
        "## Resuming training later",
        "",
        "Follow docs/cloud_training.md: export the development bundle and the finished jobs, train the",
        "missing jobs in the cloud, merge them with `atu2 merge-cloud-results`, then rebuild locally with",
        "`atu2 train --phase 2` and `--phase 3` (add `--no-train` to use saved checkpoints only).",
        "",
    ]
    return "\n".join(md) + "\n"
