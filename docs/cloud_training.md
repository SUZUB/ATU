# Cloud training runbook (Kaggle, ADR 0021)

The remaining M5a phase-2 jobs train on private Kaggle CPU kernels. Only development data
(before 2023-12-04 inclusive) leaves this machine, the trial counter stays local, and nothing
frozen changes. Every command below runs from the repository root in the project virtual
environment. No command prints, logs or asks for a key.

## Remaining work (2026-12-09)
| Kernel name | Configuration | Jobs left |
|---|---|---|
| transformer-l | momentum_transformer-l-A | 9 (18 of 27 already checkpointed) |
| csn-s | cross_sectional_net-s-A | 27 |
| csn-m | cross_sectional_net-m-A | 27 |
| csn-l | cross_sectional_net-l-A | 27 |
| kronos-features | kronos_small-features-kronos | 27 |
| kronos-zero | kronos_small-zero_shot-kronos | 27 |
| drift | lstm-m-A, seed 1, fold V1 (retrained from scratch, compared with the local result) | 1 |

A kernel has a 12-hour limit. Each kernel stops starting jobs after 11 hours (`--budget-hours`),
so a configuration that does not finish in one session continues in the next round (step 6).

## One-time setup (owner)
1. Install the Kaggle CLI in the virtual environment: `.venv/Scripts/pip install kaggle`.
2. Kaggle, Settings, API, "Create New Token": save the file as `%USERPROFILE%\.kaggle\kaggle.json`
   yourself. Do not paste it anywhere; the CLI reads it, our scripts never open it.
3. Kernels need internet to `pip install` the lock file: Kaggle asks for phone verification once.
4. Set your user name for the helper (not a secret): `set KAGGLE_USERNAME=<your user name>`
   (PowerShell: `$env:KAGGLE_USERNAME = "<your user name>"`).

## 1. Export (local, nothing uploaded)
```
atu2 export-dev-bundle --out runs/cloud/dev_bundle
atu2 export-completed-jobs --out runs/cloud/completed_jobs --runs-dir runs/real
```
The first checks that the bundle reloads to the same development data hash; both scan every data
file for holdout dates and write a manifest with the SHA-256 of every file.

## 2. Stage and create the private datasets
```
python scripts/kaggle_jobs.py stage-dataset --bundle runs/cloud/dev_bundle --slug atu2-dev-bundle --out runs/cloud/stage/dev
python scripts/kaggle_jobs.py stage-dataset --bundle runs/cloud/completed_jobs --slug atu2-completed-jobs --out runs/cloud/stage/completed
python scripts/kaggle_jobs.py datasets-create runs/cloud/stage/dev
python scripts/kaggle_jobs.py datasets-create runs/cloud/stage/completed
```
Datasets are created private (the helper never passes `--public` and refuses metadata that is not
private). Check once on kaggle.com that both show "Private".

## 3. Stage and push the kernels
```
python scripts/kaggle_jobs.py stage-kernel --name transformer-l --configs momentum_transformer-l-A --out runs/cloud/kernels/transformer-l
python scripts/kaggle_jobs.py stage-kernel --name csn-s --configs cross_sectional_net-s-A --out runs/cloud/kernels/csn-s
python scripts/kaggle_jobs.py stage-kernel --name csn-m --configs cross_sectional_net-m-A --out runs/cloud/kernels/csn-m
python scripts/kaggle_jobs.py stage-kernel --name csn-l --configs cross_sectional_net-l-A --out runs/cloud/kernels/csn-l
python scripts/kaggle_jobs.py stage-kernel --name kronos-features --configs kronos_small-features-kronos --out runs/cloud/kernels/kronos-features
python scripts/kaggle_jobs.py stage-kernel --name kronos-zero --configs kronos_small-zero_shot-kronos --out runs/cloud/kernels/kronos-zero
python scripts/kaggle_jobs.py stage-kernel --name drift --configs lstm-m-A --seeds 1 --folds V1 --completed-dataset none --out runs/cloud/kernels/drift

python scripts/kaggle_jobs.py push runs/cloud/kernels/drift
python scripts/kaggle_jobs.py push runs/cloud/kernels/transformer-l
python scripts/kaggle_jobs.py push runs/cloud/kernels/csn-s
python scripts/kaggle_jobs.py push runs/cloud/kernels/csn-m
python scripts/kaggle_jobs.py push runs/cloud/kernels/csn-l
python scripts/kaggle_jobs.py push runs/cloud/kernels/kronos-features
python scripts/kaggle_jobs.py push runs/cloud/kernels/kronos-zero
```
Kernels are private, CPU only (the plan trains on CPU with fixed threads), with internet for pip.
`push` refuses anything else. Kaggle limits how many sessions run at once; extra pushes queue or
are refused, so push the drift kernel and a few others first and the rest when those finish.

Each kernel: finds the bundles, runs `scripts/cloud_bootstrap.py` (installs requirements-lock.txt
and the CPU torch build, verifies every file hash, the gate/protocol/plan hashes against the values
pinned from this machine, and the holdout scan; refuses to start otherwise), then
`atu2 cloud-train` for its configuration. It writes no registry entry.

## 4. Status, outputs and the drift check
```
python scripts/kaggle_jobs.py status <user>/atu2-m5a-drift
python scripts/kaggle_jobs.py output <user>/atu2-m5a-drift --out runs/cloud/outputs/drift
atu2 cloud-drift --cloud-m5a runs/cloud/outputs/drift/runs/m5a --job-config lstm-m-A --seed 1 --fold V1 --runs-dir runs/real
```
Record the printed differences in ADR 0021 before merging anything. Never pass the drift output to
`merge-cloud-results` (it would be refused: it differs from the local checkpoint of the same job).

## 5. Merge (local trial counter)
```
python scripts/kaggle_jobs.py output <user>/atu2-m5a-transformer-l --out runs/cloud/outputs/transformer-l
(... the same for csn-s, csn-m, csn-l, kronos-features, kronos-zero)
atu2 merge-cloud-results runs/cloud/outputs/transformer-l runs/cloud/outputs/csn-s runs/cloud/outputs/csn-m runs/cloud/outputs/csn-l runs/cloud/outputs/kronos-features runs/cloud/outputs/kronos-zero --runs-dir runs/real
atu2 merge-cloud-results <the same folders> --runs-dir runs/real --apply
```
The dry run lists new jobs, jobs already here, failed jobs, missing jobs per configuration and the
trial count before and after (cap 100). It stops on a hash mismatch, a duplicate job, a job that
would replace a different local checkpoint, or the cap.

## 6. Next round (only if jobs are missing)
```
atu2 export-completed-jobs --out runs/cloud/completed_jobs_2 --runs-dir runs/real
python scripts/kaggle_jobs.py stage-dataset --bundle runs/cloud/completed_jobs_2 --slug atu2-completed-jobs --out runs/cloud/stage/completed
python scripts/kaggle_jobs.py datasets-version runs/cloud/stage/completed -m "after merge 1"
python scripts/kaggle_jobs.py push runs/cloud/kernels/<name>     # only for configurations with missing jobs
```

## 7. Finish M5a locally
```
atu2 train --phase 2 --runs-dir runs/real     # rebuilds positions from the merged checkpoints, logs every seed
atu2 train --phase 3 --runs-dir runs/real     # ensemble: reuses the phase-2 seeds, trains nothing
atu2 train --phase 0 --runs-dir runs/real     # the report
```
Do not merge PR #5 while a run is active.
