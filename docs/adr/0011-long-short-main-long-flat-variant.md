# ADR 0011: Long/short is the main run; long/flat is always reported

Status: Accepted (owner decision 2, 2026-12-06) · Frozen in `configs/protocol.yaml` `direction`.

## Decision
- Every strategy's main run is long/short: positions in [-1, 1] before sizing.
- A long/flat variant, max(z, 0), is reported next to it in every table.
- The gate judges the main run (configs/backtest.yaml `directions` must contain it; the CLI
  checks this). The long/flat numbers are reported for comparison.
- Short positions can pay a borrow carry (`borrow_bps_per_year`). It is 0 until the borrow
  check in ADR 0012 is approved; see that ADR.
