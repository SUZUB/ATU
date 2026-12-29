# Ideas parking lot

Ideas that are not in docs/BUILD_PLAN.md go here, not into code (CLAUDE.md rule 10).
Each needs a requirement in the plan before it can be built.

| Date | Idea | Why it might help | Status |
|---|---|---|---|

## From M2 (2026-12-06)
- Time-shift placebo as an extra diagnostic: shift each asset's positions by at least a year and
  compare. Tried during M2 and dropped from the gate, because residual trend autocorrelation at
  long lags makes it flag real trend strategies (p about 0.1 to 0.2 on the planted trend).
- Borrow-cost schedule per fund from the `atu2 data spreads` flags, instead of one carry figure.

## From the code-complete session (2026-12-29)
- Training cost scale 0.5 (cost term at half the backtest cost during training) and a SoftMin
  worst-window term in the loss, both from the reference papers. Built as options that are OFF
  (`LossWeights.cost_scale`, `softmin_weight`; plan defaults `train_cost_scale: 1.0`,
  `softmin_window_weight: 0.0`, absent from the frozen YAML). Using either changes the plan hash and
  costs a trial; not used.
- Paper bot: feature-drift monitor and the weekly paper-vs-backtest comparison from the runbook.
- A Kronos cache that covers the holdout and paper dates (needed by Kronos members and the Kronos
  shadow source); the pinned-model computation is an owner step at M5b.
