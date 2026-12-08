# ADR 0021: Remaining M5a training on cloud CPUs (Kaggle); jobs after the resume ran on different hardware

Status: Accepted (owner request, 2026-12-09). Does not change `configs/experiment_plan.yaml`,
`docs/experiment_plan.md`, `configs/gate.yaml`, `configs/protocol.yaml` or their recorded hashes.

## Context
Phase 2 of M5a was paused on 2026-12-07 when the machine shut down during Momentum Transformer l
(18 of its 27 jobs checkpointed). 144 jobs of phase 2 remain (Transformer l: 9; cross-sectional
net s, m, l: 81; Kronos features and zero-shot: 54); phase 3 reuses the phase-2 seeds and trains
nothing new. The owner wants the remaining training moved to free cloud compute.

## Decision
1. **What leaves this machine.** Only a development bundle (`atu2 export-dev-bundle`): bars dated
   before the holdout start (read with the holdout guard's Parquet row filter, so holdout rows are
   never loaded), the Kronos development cache, the frozen configs with their hash records, the
   plan document, the code and the lock file. A test plants holdout rows in the source cache and
   checks that no date after 2023-12-04 reaches the bundle; every Parquet and .npz row and every
   date in a JSON, CSV or log file is scanned again before the manifest is written, by the
   bootstrap on the cloud machine, and before staging for upload. Finished jobs travel separately
   (`atu2 export-completed-jobs`) so they are not trained again.
2. **Same pre-registered work.** The cloud runner (`atu2 cloud-train`) only trains configurations
   the plan lists, with the plan's seeds, folds, settings and `torch_threads`, on CPU (GPU and TPU
   are refused by the packaging). It writes no registry entry; it stops starting jobs before a
   time budget ends, so a kernel limit loses no finished job (at most the one in flight if a
   kernel is killed early).
3. **The trial counter stays local.** `atu2 merge-cloud-results` checks file hashes, the gate,
   protocol and plan hashes each job ran with, duplicates (a job from two kernels, or a cloud job
   that would replace a different local checkpoint), missing jobs and the trial cap (100; seeds are
   not trials) before it copies checkpoints. The local `atu2 train --phase 2` then rebuilds the
   positions from those checkpoints and logs every seed in the registry, failed cloud jobs included.
4. **Hardware drift is reported, not hidden.** Training is bitwise deterministic per
   (configuration, seed, fold) on one machine (T-DET-1; ADR 0020 re-trained C, seed 1, V1 with
   max difference 0.0). Jobs trained after the resume run on different CPUs, BLAS builds and
   possibly a different Python, so bit-identity with this machine is **not guaranteed**. Before
   any merged result is used, one finished job (LSTM m, set A, seed 1, fold V1) is retrained on
   the cloud machine from scratch and compared with the local result (`atu2 cloud-drift`): largest
   weight difference, largest position difference and the fold's net Sharpe difference.

## Drift measured
- Same machine, through the full cloud path (real dev bundle, bootstrap, `cloud-train`, then
  `cloud-drift`): see "Measurements" below.
- Kaggle CPU: **pending**. It is measured by the `drift` kernel (docs/cloud_training.md, step 4)
  and recorded here before any cloud-trained job is merged.

## Measurements
Values copied from runs/real/m5a/drift/*.json.

| Date | Where | Job | Max weight diff | Max position diff | Fold net Sharpe @2 bps (local / other) |
|---|---|---|---|---|---|
| 2026-12-09 | This machine, full cloud path (real dev bundle, bootstrap, `cloud-train`) | lstm-m-A, seed 1, V1 | 0.0 | 0.0 | 0.8605 / 0.8605 (best epoch 6 / 6) |
| pending | Kaggle CPU kernel `drift` | lstm-m-A, seed 1, V1 | pending | pending | pending |

The first row shows the bundle and the runner reproduce the original training bitwise; it says
nothing about other hardware. The Kaggle row is the number this ADR is about.

## Consequences
- Cloud-trained seeds may differ from what this machine would have produced by the measured drift.
  Seed medians and seed-averaged positions (ADR 0020) damp seed-level noise of this kind; the
  drift is reported next to the results so a reader can judge it.
- Every cloud job records where it ran (platform, CPU count, Python, torch, NumPy) and the
  frozen hashes; merged checkpoints keep that record next to them (`<fold>.cloud.json`).
- If the measured drift moves a fold Sharpe by more than seed-to-seed noise, the owner decides
  whether the remaining jobs run locally instead; that decision is recorded in a new ADR.
