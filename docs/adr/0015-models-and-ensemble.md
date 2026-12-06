# ADR 0015: Model candidates, identical folds, final ensemble

Status: Accepted (owner decision 6, 2026-12-06) · Frozen in `configs/protocol.yaml` `models`.
Extends FR-09 (adds the cross-sectional net and Kronos).

## Decision
- **Candidates:**
  - the baselines;
  - LSTM;
  - Momentum Transformer (decoder-only TFT-style);
  - a cross-sectional network;
  - Kronos (small, frozen; ADR 0016).
- **Training data:** every candidate trains on all development data with identical folds.
  The holdout is never loaded.
- **Final ensemble:**
  - the equal-weight average of the positions of the top 2 or 3 candidates by validation net
    Sharpe;
  - each candidate is averaged over 5 seeds;
  - the gate judges the ensemble at 2 bps.
- **Trials:** every candidate, seed and setting tried counts in the registry.
