# ADR 0012: Costs. Flat 2 bps for the gate; tiered sensitivity after calibration

Status: Accepted (owner decision 3, 2026-12-06) · Frozen in `configs/protocol.yaml` `costs`.
Amends ADR 0006.

## Decision
- Gate cost: a flat 2 bps one-way per unit of position change, for every asset. It is the same
  value as `configs/gate.yaml` central_cost_bps, and a test checks the two agree.
- Every result is still reported at 0, 1, 2, 3 and 5 bps flat.
- Tiered sensitivity (reported, never used by the gate):
  - Assets are ranked by median dollar volume and split into thirds.
  - Most liquid third: 1 bp. Middle third: 2 bps. Thinnest third: 5 bps.
  - Rule: tier = 1 + floor(3 x rank / n), with rank 0 = most liquid.
- Calibration: `atu2 data spreads` (needs the owner's keys) samples Alpaca historical quotes.
  - Sampling: 3 one-minute windows (10:30, 12:30 and 15:30 New York time) on every 3rd
    session of the last 60.
  - Measure: the median quoted half-spread in bps, (ask - bid) / (ask + bid) x 10 000.
  - Output: the table, plus a per-tier check that the tier's bps covers its median half-spread.
- Hard to borrow: the same command reads Alpaca's asset flags. A fund is flagged when it is
  not `shortable` or not `easy_to_borrow`.
- Nothing is applied automatically. Tiers are used only after the owner approves the table
  into `configs/cost_tiers.yaml` (not created yet).

## Liquidity exception to the holdout rule (owner-directed)
The calibration window is the latest ~60 sessions, which fall in the holdout. This is allowed
only under these limits:
- the command reads only quotes and daily dollar volume (`BarCache.read_dollar_volume`, the
  audited path in ADR 0010), never prices or returns;
- no feature, backtest or model uses these values;
- the output is a cost assumption for a sensitivity table, not a result.

The owner can veto this and ask for a window ending 2023-12-04 instead.

## Short borrow (owner decision, 2026-12-06)
- Until the borrow flags are approved, every fund pays **50 bps a year on short notional**
  (`configs/backtest.yaml` borrow_bps_per_year). It is charged daily as 50 / 10 000 / 252 x
  sum of the short weights.
- Long/short results are reported with this carry (the main figure) and without it
  (the `noBorrow` column), at the central cost.
- Once the flags are approved, funds flagged as hard to borrow get their own rate in a
  follow-up ADR.
