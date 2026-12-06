# ADR 0019: Models, loss and training for M4/M5a

Status: Accepted (owner instructions, 2026-12-06) · Frozen in `configs/experiment_plan.yaml`.
Fills in FR-09 to FR-11 and ADR 0015. No reference repository was reproduced (M3 skipped), so
the settings below come from the plan and are fixed in advance, at most 3 per model.

## Decision
- **Positions and weights:**
  - every model outputs z in [-1, 1] (tanh) for each asset after the close of t;
  - weights are as in the backtest: w = z x min(15 % / vol, 10) / N_t, then the 2x gross cap;
  - long/flat clips z at 0.
- **Loss:** minus the annualised Sharpe of net portfolio returns, plus two penalties:
  - net returns are after 2 bps one-way and 50 bps a year of short borrow;
  - 0.1 x mean|z_t - z_t-1|;
  - 0.1 x |corr(portfolio, long-only)|.
  - The penalties are fixed, not tuned.
- **Batches:** 4 blocks of 63 contiguous dates. Each block covers all assets. Sequence models see
  the 63-day window ending at each date and output its last step, which is how they are used
  at prediction time.
- **Models:**
  - **LSTM:** one layer and a tanh head.
  - **Momentum Transformer:** decoder-only TFT-style. Per-feature gated variable selection, an
    LSTM, causal multi-head attention with a gated residual, a gated residual network and a
    tanh head.
  - **Cross-sectional net:** a per-asset encoder of the features at t, then transformer layers
    across the assets tradable at t (masked), then a tanh head.
  - **Kronos-small (frozen):** one deterministic pass over the last 64 sessions of adjusted
    OHLCV (the Kronos predictor's own window normalisation; timestamps from the dates).
    - *features* mode: the last-token context vector (512) into a linear tanh head.
    - *zero_shot* mode: a greedy one-step forecast of the close, as a return divided by daily
      vol, into the same head type.
    - Weights and code are pinned by revision and commit. They are downloaded to `data/external/`
      and are not in the repository.
- **Training:**
  - Adam (lr 1e-3, weight decay 1e-5), gradient clip 1;
  - at most 40 epochs, patience 5 on the early-stopping split's net Sharpe;
  - standardisation fitted on training rows only, clipped at 5;
  - seeded, deterministic on CPU with a fixed thread count.
- **Dependencies:** PyTorch (CPU) is a core research dependency. einops, huggingface_hub and
  safetensors are needed only to compute the Kronos cache, and the tests do not need them.

## Kronos pretraining cutoff (checked in M4)
- The model card states no cutoff.
- The paper (arXiv 2508.02739v1, Appendix D, verbatim; ADR 0020): "The pre-training data for Kronos
  extends up to June 2024." Table 13: Nasdaq and NYSE, "Stock, ETF", from 2000/1/1. Cutoff 2024-06-30.
- So every development date, and the first half of 2024, is inside its pretraining period. Its
  validation results cannot be read as out-of-sample. Every Kronos result is labelled
  "possible pretraining contamination", and the ensemble rule in ADR 0016 applies.
