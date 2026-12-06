# Pre-registered experiment plan (M4 and M5a)

Status: frozen 2026-12-06, before any training. Machine-readable twin: `configs/experiment_plan.yaml`.
Both files are hashed in `configs/experiment_plan.sha256` and checked by `scripts/protocol_hash.py`
and the tests. Nothing here changes after a result has been seen. Decisions: owner messages of
2026-12-06; ADRs 0010 to 0019.

## Data and folds (ADR 0018)
- Development data only: 37 confirmed tickers, bars before 2023-12-05. The holdout is never loaded.
- Expanding training from 2016-01-04. Embargo: 21 sessions strictly between the last training
  date and the first validation date (labels span 2 sessions, so the embargo covers them).

| Fold | Validation | Sessions | Training ends | Training sessions (before warm-up) |
|---|---|---|---|---|
| V1 | 2020-01-02 to 2021-06-30 | 377 | 2019-11-29 | 985 |
| V2 | 2021-07-01 to 2022-12-30 | 379 | 2021-06-01 | 1,362 |
| V3 | 2023-01-03 to 2023-12-04 | 232 | 2022-11-30 | 1,741 |

- Inside each training window, the last 15 % of usable dates (after a further 21-session
  embargo) is the early-stopping split. The validation fold is never used for stopping or tuning
  within the fold; it is used only for the selection steps listed below.
- The validation folds are contiguous, so a candidate's out-of-sample positions are stitched
  into one series from 2020-01-02 to the last labelled date (2023-11-30); trading costs at fold
  boundaries are charged.

## Training (identical for every model)
- Loss = -(annualised net Sharpe after 2 bps one-way and 50 bps a year short borrow)
  + 0.1 x mean|z_t - z_t-1| + 0.1 x |corr(r_portfolio, r_long_only)|.
- Positions z in [-1, 1]; weights w = z x min(15 % / vol, 10) / N_t; portfolio gross cap 2x;
  signal at the close of t, traded at the open of t+1, earning open t+1 to open t+2.
- Long/short is the main run. The long/flat report clips the same positions at 0 (no separate
  training) and counts as its own trial.
- Windows of 63 days; steps of 4 blocks of 63 contiguous dates (all assets); Adam, lr 1e-3,
  weight decay 1e-5, gradient clip 1.0; at most 40 epochs, patience 5 on the early-stopping
  split's net Sharpe at 2 bps. Standardisation fitted on training rows only, clipped at 5.

## Phase 1: feature sets (LSTM, setting m, seeds 1, 2, 3)
1. A, B and C. Nested adoption: B replaces A only if its validation net Sharpe (median over
   seeds) is higher in at least 2 of 3 folds; then C against the adopted one. Ties go to the
   simpler set.
2. F and P on the adopted base. F is adopted only if it beats the base and also beats P under
   the same rule (ADR 0014 overlap note). P is never adopted (placebo).

## Phase 2: models on the adopted set (seeds 1, 2, 3)
| Model | Settings (fixed now) |
|---|---|
| LSTM | s: hidden 16, dropout 0.1; m: 32, 0.2; l: 64, 0.3 |
| Momentum Transformer (decoder-only TFT-style: variable selection, LSTM, causal attention, gated residual) | s: 16, 4 heads, 0.1; m: 32, 4, 0.2; l: 64, 4, 0.3 |
| Cross-sectional net (per-asset encoder, attention across assets at each date) | s: 16, 4 heads, 2 layers, 0.1; m: 32; l: 64 (dropout 0.1 / 0.2 / 0.3) |
| Kronos-small, frozen (ADR 0016) | features: last-token embedding into a linear tanh head; zero_shot: greedy one-step forecast return / vol into the same head type |

- Kronos uses its own inputs (the last 64 sessions of adjusted OHLCV), pinned weights and code.
  Every Kronos result carries the label "possible pretraining contamination". Its pretraining data
  reportedly runs to June 2024 and includes NYSE and Nasdaq ETFs. So every development date
  is inside its pretraining period, and its validation results are not out-of-sample.
- Per model, the best setting is chosen by stitched validation net Sharpe (median over seeds).

## Phase 3: ensemble
- Candidates = the best setting of each model. Rank by stitched validation net Sharpe.
- Members: the top 2; a third joins only if its stitched validation net Sharpe is above 0.
  Kronos may join only if it beats every other candidate in every fold (ADR 0016).
- Equal-weight average of the members' positions, each averaged over seeds 1 to 5.

## Trials
- One trial = one configuration (model, setting, feature set, direction); seeds do not add trials.
- Registry `runs/real/registry.jsonl` already holds 40 baseline trials. Worst case adds 32
  (16 configurations x long/short and long/flat), 72 in total, under the hard cap of 100. The
  runner refuses to start a configuration that would take the count above 100.

## Stop rules
- Any validation net Sharpe at 2 bps above 2 (per fold, per seed, stitched or ensemble): stop,
  treat as a bug.
- Any code path that touches holdout dates; a test that cannot be fixed without weakening it;
  the trial cap being hit.
- M3 is skipped (no Nasdaq key). M5b and `holdout_unlock.txt` are out of scope.

## Reported at the end of M5a
Validation table for every candidate and the baselines on the same dates (net Sharpe at 0 to 5
bps, max drawdown, Calmar, turnover, break-even cost), the feature-set ablation including F
against P, the Kronos result with its contamination flag, and the proposed final ensemble.
