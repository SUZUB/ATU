# Next steps: what only the owner can do, in order

Every step below needs your keys, your accounts or your decision, so no tool does them for you. The code
for all of them exists and is tested on synthetic data. Keys go only into environment variables or
hidden prompts. Never put them in files, commands you paste into chat, or logs.

## 1. Kaggle setup and the drift run
- [ ] Do the one-time Kaggle setup in docs/cloud_training.md ("One-time setup"): put the API token
      in the Kaggle config folder, never in the repository.
- [ ] Export the bundle and finished jobs, then stage and create the two private datasets (sections 1 and 2).
- [ ] Push only the `drift` kernel first (section 3). When it finishes, run
      `atu2 cloud-drift ... --runs-dir runs/real` (section 4).
      Copy the result into ADR 0021's "Measurements" table. Drift is reported, not passed or failed,
      but stop and look if the positions differ by more than rounding.

## 2. The remaining 144 training jobs
- [ ] Push the six kernels: transformer-l, csn-s, csn-m, csn-l, kronos-features and kronos-zero
      (section 3). Check them with `python scripts/kaggle_jobs.py status ...`.
- [ ] If jobs are still missing afterwards, run the next round (section 6).
      `atu2 train --phase 0 --runs-dir runs/real` lists every missing job.

## 3. merge-cloud-results
- [ ] Download the outputs and run a dry run first:
      `atu2 merge-cloud-results <folders> --runs-dir runs/real`.
      Read it: file hashes, frozen hashes, duplicates, missing jobs, trial cap.
- [ ] Apply it with `--apply`, then run `atu2 train --phase 2`, `--phase 3` and `--phase 0` with
      `--runs-dir runs/real`. Add `--no-train` to phase 3 to make sure nothing trains.
      Every seed is logged in the registry, and the cap stays 100.

## 4. Cost tiers (`atu2 data spreads`) and approval
- [ ] With the Alpaca keys in your shell, run `atu2 data spreads`. It writes the calibration report
      and a draft `data/reports/cost_tiers_draft_<run>.yaml` with `approved: false`.
- [ ] Review the draft:
      - each tier's bps should cover the median quoted half-spread (the printed `bps>=median` column);
      - check the hard-to-borrow flags.
      Then copy it to `configs/cost_tiers.yaml` and set `approved: true` yourself.
- [ ] Run `atu2 cost-sensitivity --run <baseline run id> --runs-dir runs/real`. It is a sensitivity only:
      Gate B stays at a flat 2 bps.

## 5. Merging the pull requests
- [ ] Review and merge PR #6 (cloud training) and then PR #7 (code complete). Check that CI is green
      first. The paper-bot workflow can only be dispatched once it is on `main`.

## 6. Holdout unlock (once)
- [ ] Confirm or amend ADR 0022 first:
      - holdout positions come from the fold-V3 checkpoints, with seeds averaged;
      - the "neighbours" definition;
      - the placebo wording note.
- [ ] If the ensemble has a Kronos member, compute a Kronos cache that covers the holdout first
      (pinned model; see ADR 0022 point 4).
- [ ] Create `holdout_unlock.txt` in the repository root yourself. Then run once:
      `atu2 evaluate --final --runs-dir runs/real`. It refuses to run a second time.
      Expect a FAIL: the deflated-Sharpe check needs a holdout Sharpe of about 2.4.

## 7. Paper dry run
- [ ] Follow docs/paper_checklist.md, "Dry run by hand": `atu2 paper run`, or
      `atu2 paper run --signal fallback` after a Gate B FAIL. Tick every item in the checklist.
- [ ] Choose where the bot runs: a self-hosted runner or a private artifact (see the checklist).

## 8. Paper start
- [ ] Set the paper keys as repository secrets (`gh secret set ...`, hidden prompt).
      Do one manual `atu2 paper run --send` inside the order window and check the Alpaca paper dashboard.
- [ ] Set the repository variable `PAPER_BOT_ENABLED=enabled`, then set up the external cron that
      calls the dispatch API at 20:30 New York time (docs/bot_hosting.md).
- [ ] Note the start date. The paper window is at least 3 months, with only logged bug fixes.

## 9. The final fork
- [ ] Run `atu2 final-report --runs-dir runs/real` and read it.
- [ ] Then decide:
      - **Stop.** Gate B failed, or the paper results fall outside the backtest band. Write it up and keep
        everything frozen.
      - **FALLBACK bot.** Paper trade only the labelled FALLBACK long/flat trend bot as a baseline;
        there are no claims about the models.
      - **After Gate B PASS and 3 months of paper (Gate C).** Anything beyond paper needs the written
        review in docs/BUILD_PLAN.md ("Exit from paper to anything real"). This plan includes no
        live trading.
