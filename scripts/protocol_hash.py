"""Prints the content hashes of the frozen research configs and checks them against their records.

Frozen files (each with a <name>.sha256 record next to it):
- configs/protocol.yaml   the owner's research decisions (ADRs 0010-0016)
- configs/universe.yaml   the confirmed universe (ADR 0005)
- configs/experiment_plan.yaml  the pre-registered M4/M5a plan, with docs/experiment_plan.md
(configs/gate.yaml has its own script, scripts/gate_hash.py.)

python scripts/protocol_hash.py                     # print hashes, exit 1 if any differs from its record
python scripts/protocol_hash.py --record protocol   # write one record (only when an ADR approves a change)
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from atu2.core.plan import load_plan, plan_hash  # noqa: E402
from atu2.core.protocol import load_protocol, protocol_hash  # noqa: E402
from atu2.data.settings import load_universe, universe_hash  # noqa: E402

FROZEN: dict[str, tuple[Callable[[Path], Any], Callable[[Path], str]]] = {
    "protocol": (load_protocol, protocol_hash),
    "universe": (load_universe, universe_hash),
    "experiment_plan": (load_plan, plan_hash),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", choices=sorted(FROZEN), help="write configs/<name>.sha256")
    args = parser.parse_args()
    ok = True
    for name, (load, digest_of) in FROZEN.items():
        path = REPO / "configs" / f"{name}.yaml"
        record = REPO / "configs" / f"{name}.sha256"
        load(path)  # schema check
        digest = digest_of(path)
        print(f"{digest}  configs/{name}.yaml")
        if args.record == name:
            record.write_text(f"{digest}  configs/{name}.yaml\n", encoding="utf-8", newline="\n")
            print(f"recorded in configs/{name}.sha256")
            continue
        if not record.exists():
            print(f"no recorded hash (configs/{name}.sha256 missing)")
            ok = False
        elif record.read_text(encoding="utf-8").split()[0] != digest:
            print(f"MISMATCH: configs/{name}.yaml differs from its record")
            ok = False
        else:
            print("matches the recorded hash")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
