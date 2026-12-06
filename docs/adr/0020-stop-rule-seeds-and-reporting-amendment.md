# ADR 0020: Amendment 1 to the experiment plan. Stop rule on seed medians, 9 seeds, reporting, Kronos cutoff

Status: Accepted (owner, 2026-12-06). Plan version 2: `configs/experiment_plan.yaml` and
`docs/experiment_plan.md` ("Amendment 1"), new hash in `configs/experiment_plan.sha256`.
`configs/gate.yaml`, `configs/protocol.yaml` and their hashes are unchanged.

## Decided after the stop was triggered
This amendment was decided **after** the phase-1 stop rule fired and after the 3-seed results
of sets A, B and C had been seen. It is not a pre-registered rule. The record below lets a
reader judge it with that in mind.

### Trigger case
- Phase 1, LSTM setting m, **set C, seed 1, fold V1**: validation net Sharpe at 2 bps **2.09**,
  above the limit of 2 (v1 rule: any seed and fold).
- Mean gross exposure **0.21** (the 2x cap allows 2.0); mean |z| 0.11; turnover 0.023 per
  day. A small, low-turnover book: a high Sharpe at low volatility, not a large return.
- Same set, other seeds, V1: 1.10 (seed 2) and 1.30 (seed 3). Stitched: 0.06 and 0.51.
  Baselines in V1: tsmom 0.42, MACD 1.00, long-only 0.73, equal-vol 0.76.
- V1 without March 2020 gives 2.86, so a single crash month does not explain the value.
- **Leakage re-check, done before this amendment and passed.** Set C's inputs were rebuilt
  from prices truncated at 2020-03-16, 2020-06-30 and 2021-01-04. They were identical to the
  full build up to each cut. The fold dates, the embargo and the early-stopping split matched
  ADR 0018. No holdout date was read.

## Decision
1. **Stop rule.** The limit stays at 2 on the validation net Sharpe at 2 bps. It applies to
   the median across seeds in each fold, and to the median across seeds of the stitched
   series. The ensemble is one series, so the rule applies to its folds and stitched series.
   A single seed (or the seed-averaged positions) above 2 is a **flag**, not a stop. A flag
   triggers an automatic leakage re-check, recorded with the results:
   - truncation at the 25/50/75 % dates of each flagged fold (all folds when the stitched
     series is flagged);
   - the inputs and the volatility scaling compared with the full build;
   - for Kronos, the frozen model recomputed on the truncated prices.

   A failed re-check stops the run (exit 3). The set C, seed 1 case has already been
   re-checked and counts as a flag.
2. **Seeds.** 9 seeds (1 to 9) for every configuration in every phase. A, B and C are re-run
   with 9 seeds, and adoption uses only the 9-seed medians. The 3-seed results are discarded
   for decisions. Seeds 1 to 3 are reused as trained. Training is deterministic per
   (configuration, seed, fold) on CPU with fixed threads (T-DET-1). A retrain of C, seed 1,
   fold V1 was retrained from scratch on 2026-12-06. It matched the saved positions bitwise
   (377 dates x 37 assets, max abs difference 0.0). The ensemble's 9
   seeds exceed the protocol minimum of 5, so `protocol.yaml` is not edited.
3. **Trials.** Seeds do not count as trials. A configuration's identity hash uses the plan
   version that defined the configurations (`trials.identity_plan_hash`, v1). So set C keeps
   its trial number, and the registry total is unchanged by the amendment. Every seed run is
   still logged.
4. **Reporting.** Every Sharpe comes with the annualised return, the annualised volatility and
   the mean gross exposure. Models are shown with the seed mean, the seed median (with
   [min, max]) and the Sharpe of the seed-averaged positions. Every baseline is shown on V1,
   V2, V3 and stitched, next to the models on the same folds.
5. **Kronos pretraining cutoff**, read directly in arXiv 2508.02739v1:
   - Appendix D, "Forecasting Task Setup": "The pre-training data for Kronos extends up to June
     2024. Consequently, our test period for all tasks begins in July 2024 to ensure a strict
     temporal separation between training and evaluation."
   - Appendix H, Table 13: "Nasdaq Stock Exchange | Stock, ETF | T, 5T, 15T, 30T, H, D, W |
     8,725 | 2,478,662,459 | 2000/1/1" and "New York Stock Exchange | Stock, ETF | ... | 7,073 |
     2,133,143,549 | 2000/1/1".
   - The model card (Hugging Face) and the GitHub README state no cutoff.
   - **Recorded:** cutoff 2024-06-30 (month precision). US ETFs are included. NYSE Arca is not
     named separately, so it is treated as included. Several of our ETFs list there.
6. **M5b, pre-registered now.** Any candidate that involves Kronos (alone or in an ensemble)
   is also reported on the holdout slice after the cutoff alone. The slice runs from the first
   session on or after 2024-07-01 to the holdout end. The full-holdout result is still
   reported, with the contamination label. This changes no gate threshold.
7. **Trial projection.** Before each phase, the runner prints the projected total for the
   full plan, counting directions separately: outside M5a (40 baselines) plus the plan's
   worst case (32 = 16 configurations x 2 directions) = 72. It stops (exit 4) if the
   projection exceeds the cap of 100.

## Consequences
- Training takes about 3 times longer (9 seeds instead of 3).
- Inference rests on seed medians and seed-averaged positions, which damp the lucky-seed
  effect that triggered the stop.
- The amendment loosens the stop rule after seeing a result. To limit that, the threshold is
  unchanged, the single-seed case still forces a re-check, and this ADR records the trigger.
