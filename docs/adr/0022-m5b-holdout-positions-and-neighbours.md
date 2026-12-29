# ADR 0022: M5b holdout positions, ensemble neighbours, run-once rule (proposals for the owner)

Status: Proposed (2026-12-29, code-only session). Does not change `configs/experiment_plan.yaml`,
`docs/experiment_plan.md`, `configs/gate.yaml`, `configs/protocol.yaml` or their recorded hashes,
and adds no trial. Nothing has been run on the holdout; the code is tested on synthetic data only.

## Context
The frozen plan fixes what M5b reports (Gate B on the holdout, the deflated Sharpe with the
registry's trial count, the Kronos post-cutoff slice) but not two mechanics the code needs:
how the holdout positions of the trained models are produced, and what the "neighbouring
settings" of an ensemble are. The gate's placebo wording also needed reading carefully.

## Decision (proposed)
1. **Holdout positions without retraining.** Each phase-3 member's fold-V3 checkpoints (the last
   validation fold, fitted on the latest development dates) predict the holdout sessions. The
   phase-3 seeds are averaged, then the members get equal weight, exactly as phase 3 did on the
   validation folds. No model is fitted on any date after the V3 early-stopping window, so no
   holdout row influences any weight. Before predicting, every job predicts its own V3 validation
   dates on the full (development + holdout) data and must reproduce the saved validation
   positions to 1e-6; otherwise the run stops with a leakage error.
2. **Neighbours of an ensemble.** Each member in turn is replaced by an adjacent fixed setting of
   its model in the plan's order (s <-> m <-> l; for Kronos the other mode), averaged over the
   seeds whose V3 checkpoints exist (phase 2 trained every setting). Gate B's retention check uses
   the worst of these ensembles. A neighbour without checkpoints is listed as missing; with no
   neighbour at all the check fails, as `evaluate_gate` already does.
3. **Run once.** `atu2 evaluate --final` refuses before reading any data unless
   `holdout_unlock.txt` exists (created by the owner only), trains nothing, and never overwrites
   `runs/m5b/holdout.json`. It is logged in the registry under the ensemble's existing trial
   identity (status `holdout`), so the trial count does not change.
4. **Kronos.** A Kronos member needs a Kronos cache that covers the holdout dates; the code stops
   with a configuration error if the cache covers development dates only. Computing that cache
   is an M5b step for the owner (pinned model, one deterministic pass) and is not done here.

## The placebo wording
`configs/gate.yaml` says the placebo p-value "must be above this, i.e. the placebo shows no
skill". The code implements exactly that: the median one-sided bootstrap p-value of random-direction
placebo signals must exceed 0.10. That is not backwards for what it tests (the harness: random
signals must not look skilled, a correct harness gives about 0.5). It is a weaker test than the usual
"the strategy beats random directions" (p below a threshold). That test exists
(`random_direction_pvalue`) and is reported next to the gate as a diagnostic, but it is not gated.
Changing that would need a new gate version, which this ADR does not propose.

## Consequences
- On 753 holdout sessions the deflated-Sharpe check needs an annual net Sharpe of about 2.36 at
  72 trials and 2.43 at 100 (`scripts/min_sharpe_table.py`; the measured cross-trial spread, 0.20,
  is below the variance floor of the formula, so it does not change these). Validation Sharpes so
  far are far below that, so a FAIL is the expected outcome and will be reported as such.
- The owner confirms or amends points 1 and 2 before creating the unlock file.
