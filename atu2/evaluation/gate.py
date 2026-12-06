"""PASS or FAIL against the frozen gate (configs/gate.yaml, ADR 0008), FR-15 and FR-18.

Checks, all on the net returns at the gate's central cost (flat one-way bps):
1. net Sharpe (annualised)          > min_net_sharpe_at_central_cost
2. deflated Sharpe probability      >= min_deflated_sharpe_probability  (N = registry trial count)
3. break-even cost / central cost   >= min_breakeven_cost_multiple
4. placebo p-value                  > min_placebo_p_value  (random-direction placebo shows no skill)
5. neighbouring settings            min(neighbour net Sharpe) / net Sharpe >= min_neighbour_sharpe_retention
The thresholds are read only from the GateConfig; the gate hash goes into the result.
"""

from collections.abc import Sequence

from atu2.backtest.engine import with_flat_cost
from atu2.core.config import GateConfig
from atu2.core.metrics import sharpe_ratio
from atu2.core.types import GateCheck, GateResult, ReturnSeries
from atu2.evaluation.dsr import deflated_sharpe
from atu2.evaluation.metrics import breakeven_bps


def evaluate_gate(
    rs: ReturnSeries,
    gate: GateConfig,
    gate_hash: str,
    *,
    n_trials: int,
    placebo_p: float,
    neighbour_net_sharpes: Sequence[float],
    borrow_bps_per_year: float = 0.0,
) -> GateResult:
    """GateResult for one strategy (see module docstring). `neighbour_net_sharpes` at the central cost."""
    c = gate.central_cost_bps
    central = with_flat_cost(rs, c, borrow_bps_per_year)
    net = central.net.to_numpy(dtype=float)
    sr = sharpe_ratio(net)
    dsr = deflated_sharpe(net, n_trials=n_trials)
    be = breakeven_bps(central)
    multiple = be / c
    checks = [
        GateCheck(
            "net_sharpe_at_central_cost",
            sr,
            gate.min_net_sharpe_at_central_cost,
            sr > gate.min_net_sharpe_at_central_cost,
            f"net Sharpe at {c:g} bps is {sr:.3f} (must be > {gate.min_net_sharpe_at_central_cost:g})",
        ),
        GateCheck(
            "deflated_sharpe_probability",
            dsr,
            gate.min_deflated_sharpe_probability,
            dsr >= gate.min_deflated_sharpe_probability,
            f"deflated Sharpe probability {dsr:.3f} with {n_trials} trial(s) "
            f"(must be >= {gate.min_deflated_sharpe_probability:g})",
        ),
        GateCheck(
            "breakeven_cost_multiple",
            multiple,
            gate.min_breakeven_cost_multiple,
            multiple >= gate.min_breakeven_cost_multiple,
            f"break-even cost {be:.2f} bps = {multiple:.2f}x the central {c:g} bps "
            f"(must be >= {gate.min_breakeven_cost_multiple:g}x)",
        ),
        GateCheck(
            "placebo_p_value",
            placebo_p,
            gate.min_placebo_p_value,
            placebo_p > gate.min_placebo_p_value,
            f"random-direction placebo p-value {placebo_p:.3f} "
            f"(must be > {gate.min_placebo_p_value:g}: placebo shows no skill)",
        ),
    ]
    if neighbour_net_sharpes:
        worst = min(neighbour_net_sharpes)
        retention = worst / sr if sr > 0 else float("-inf")
        checks.append(
            GateCheck(
                "neighbour_sharpe_retention",
                retention,
                gate.min_neighbour_sharpe_retention,
                sr > 0 and retention >= gate.min_neighbour_sharpe_retention,
                f"worst neighbouring setting keeps {retention:.2f} of the net Sharpe "
                f"(must be >= {gate.min_neighbour_sharpe_retention:g})",
            )
        )
    else:
        checks.append(
            GateCheck(
                "neighbour_sharpe_retention",
                float("nan"),
                gate.min_neighbour_sharpe_retention,
                False,
                "no neighbouring settings were evaluated",
            )
        )
    return GateResult(tuple(checks), gate_hash)
