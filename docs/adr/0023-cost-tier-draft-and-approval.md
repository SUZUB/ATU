# ADR 0023: Cost-tier draft and owner approval (mechanics of ADR 0012)

Status: Accepted (2026-12-29, code-only session). Changes no frozen file and adds no trial.

## Decision
- `atu2 data spreads` writes its calibration table and a DRAFT tier table,
  `data/reports/cost_tiers_draft_<run>.yaml`, with `approved: false`. Drafts are never overwritten.
- The owner reviews the draft, copies it to `configs/cost_tiers.yaml` and sets `approved: true`.
  No code sets that flag, and no code writes `configs/cost_tiers.yaml`.
- `load_cost_tiers` refuses a missing or unapproved table. It re-checks the rule: tiers are thirds by
  median dollar volume, and each tier's bps equals the protocol's `tier_bps` (1, 2, 5). It also
  refuses a ticker that is missing from the table.
- `atu2 cost-sensitivity --run ID` reports the Sharpe at the flat levels next to the tiered costs, with
  turnover per tier and the short exposure on funds flagged hard to borrow. Shorts pay the 50 bps a
  year placeholder (`configs/backtest.yaml`).
- Gate B is unchanged: a flat 2 bps (`configs/gate.yaml`). The tiered result is a sensitivity only.
