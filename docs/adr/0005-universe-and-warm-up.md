# ADR 0005: Universe rule and warm-up rule

Status: Draft (M0), awaiting review · Date: 2026-11-26

## Context
A universe picked after seeing performance is selection bias (R10).

## Decision (recommended default, to confirm in M1)
- About 40 liquid ETFs with at least 12 years of history and high daily volume, spread over
  equities, bonds, credit, gold, oil, commodities, real estate and currencies.
- The rule and the candidate list live in `configs/universe.yaml` and are committed before any backtest runs.
- An asset becomes tradable only after 252 trading days of history; the warm-up rows are
  dropped explicitly, never filled with zeros.

## Confirmation (owner, 2026-12-06)
- `configs/universe.yaml` status is **confirmed**, with 37 tickers. The rule, as of
  2026-11-26, excluded three funds on median dollar volume: FXE ($9.9M), FXY ($9.7M) and
  FXB ($1.5M). UUP is therefore the only currency fund.
- The file is frozen: its content hash is in `configs/universe.sha256`, and
  `scripts/protocol_hash.py` and the tests check it. `atu2 backtest` trades the confirmed
  list by default.

## Consequences
- Changing the universe after the holdout is opened is not allowed (change control).
