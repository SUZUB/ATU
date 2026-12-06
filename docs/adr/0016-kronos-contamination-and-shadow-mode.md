# ADR 0016: Kronos. Contamination label and shadow mode

Status: Accepted (owner decision 7, 2026-12-06) · Frozen in `configs/protocol.yaml` `kronos`.

## Decision
- **Model:** Kronos-small with frozen weights, used two ways:
  - as features;
  - as a zero-shot forecast fed into the same position head and loss.
- **Labelling:** every Kronos result is labelled "possible pretraining contamination". The model
  card's pretraining data cutoff is checked and reported when Kronos is first used (M4). Not
  checked yet.
- **Ensemble entry:** Kronos may join the ensemble only if it clearly beats the others on
  validation. Made mechanical: it must beat every other candidate's validation net Sharpe in
  every fold. This reading of "clearly" is a proposal for the owner to confirm before M4.
- **Paper trading:** if it does join, it runs in shadow mode with zero weight until it earns
  weight on data newer than its pretraining cutoff and newer than the holdout.
