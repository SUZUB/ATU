"""Minimum annual net Sharpe needed for a deflated Sharpe probability >= 0.95 (Gate B, configs/gate.yaml).

python scripts/min_sharpe_table.py                       # registry: runs/real/registry.jsonl
python scripts/min_sharpe_table.py --registry runs/registry.jsonl --sessions 753

Rows: trial counts 40, 72, 100, 150. Columns: the cross-trial spread of annual Sharpe ratios. The
first column is measured from the registry when it exists (std of one median Sharpe per trial; the
registry is only read), the others are assumed values for comparison. Assumes normal returns (skew 0,
kurtosis 3) over the holdout's sessions; the formula is atu2.evaluation.dsr.deflated_sharpe's.
"""

import argparse
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atu2.evaluation.dsr import min_sharpe_for_dsr  # noqa: E402
from atu2.experiments.registry import Registry, trial_sharpes  # noqa: E402

TRIALS = (40, 72, 100, 150)
ASSUMED_STD = (0.2, 0.3, 0.5)


def measured_std(registry: Path) -> tuple[float, int] | None:
    """(std of per-trial Sharpes, number of trials with a Sharpe), or None without a registry."""
    if not registry.exists():
        return None
    values = list(trial_sharpes(Registry(registry).entries()).values())
    return (statistics.stdev(values), len(values)) if len(values) >= 2 else None


def table(sessions: int, stds: list[float], level: float = 0.95) -> list[list[float]]:
    """Rows of minimum Sharpes per trial count, one column per std."""
    return [[min_sharpe_for_dsr(sessions, n, s, level) for s in stds] for n in TRIALS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", default="runs/real/registry.jsonl")
    parser.add_argument("--sessions", type=int, default=753, help="holdout sessions (2023-12-05 .. 2026-12-04)")
    args = parser.parse_args(argv)
    measured = measured_std(Path(args.registry))
    stds = ([measured[0]] if measured else []) + list(ASSUMED_STD)
    heads = ([f"registry std {measured[0]:.2f} ({measured[1]} trials)"] if measured else []) + [
        f"std {s:g}" for s in ASSUMED_STD
    ]
    print(f"minimum annual net Sharpe for DSR >= 0.95; {args.sessions} sessions; normal returns")
    print("trials | " + " | ".join(heads))
    for n, row in zip(TRIALS, table(args.sessions, stds), strict=True):
        print(f"{n:>6} | " + " | ".join(f"{v:.2f}".rjust(len(h)) for v, h in zip(row, heads, strict=True)))
    if not measured:
        print(f"(no registry at {args.registry}: assumed spreads only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
