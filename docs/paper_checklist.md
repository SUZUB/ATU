# Paper bot: dry-run checklist, enabling, halt rules

Paper money only (NFR-12, locked decision D9). The owner decides when paper trading starts; nothing
here is enabled. Milestone names: the owner's "M6 paper bot" is the BUILD_PLAN's M7 build, and the
owner's "M7 scheduling" is its scheduler part. The 3-month paper period is Gate C.

## What the bot needs before any run
1. The M5b result `runs/m5b/holdout.json` (from `atu2 evaluate --final`, run once by the owner).
   Paper dates are after the holdout start, so the bot also needs the owner's `holdout_unlock.txt`
   (git-ignored; tooling never creates it).
2. Gate B PASS for the frozen ensemble. After a FAIL only `--signal fallback` runs, and every
   report says "FALLBACK long/flat trend (not the gated model)".
3. The frozen model files: `runs/m5a/phase2.json`, `phase3.json`, and the phase-3 members'
   `candidates/<key>/seed_<n>/V3.pt` and `positions.parquet` files. The bot predicts from the V3
   checkpoints and checks every day that they still reproduce the saved validation positions.
4. Kronos stays in shadow mode (`configs/paper.yaml` `shadow: [kronos]`): its positions are logged
   and never traded. It needs a Kronos cache covering the latest dates; without one, the shadow
   entry logs the error and the run goes on.

## Dry run by hand (no network, no keys, no orders)
```
atu2 data download                  # needs keys in the environment; skip to dry-run on the cache as is
atu2 paper run                      # frozen ensemble (Gate B PASS only)
atu2 paper run --signal fallback    # FALLBACK trend bot
```
Check, in `runs/paper/<session>/report-dry-run.md`:
- [ ] "DRY RUN: nothing was sent" and broker "offline (dry run)"
- [ ] the signal label (ensemble members and seeds, or FALLBACK)
- [ ] the target weights: no |w| above 0.25, gross at most 2.0 (`configs/paper.yaml` caps)
- [ ] the orders: whole shares, `opg`, ids `atu2-YYYYMMDD-SYMBOL-side`, for the next session
- [ ] alerts: none, or each one explained (stale data, drift, invalid output, turnover cap)
- [ ] a second dry run on the same day lists the same orders (the ids repeat)
- [ ] exit code 0 (5 = the run finished with alerts; 1 = it stopped before trading)

## First paper run (only when the owner decides)
1. Paper keys as repository secrets, from a hidden prompt (docs/bot_hosting.md):
   `gh secret set APCA_API_KEY_ID`, `gh secret set APCA_API_SECRET_KEY`.
2. Locally, inside the OPG window (19:00 to 09:28 New York time), with the keys in the shell only:
   `atu2 paper run --send`. Check the orders in the Alpaca paper dashboard.
3. The next evening's run reconciles the positions and measures slippage against the open.

## Enabling the schedule (owner only)
- The workflow `.github/workflows/paper-bot.yml` does nothing but print the trigger until the
  repository variable `PAPER_BOT_ENABLED` is `enabled`. `mode: dry-run` (default) never sends.
- A hosted GitHub runner has neither the model files nor `holdout_unlock.txt`, so the bot stops
  there by design. The owner picks one of these (not decided here):
  (a) a self-hosted runner on the machine that holds `runs/` and the unlock file
  (`runs-on: self-hosted`), or (b) a private artifact with the frozen files, plus an owner
  decision on how the unlock is represented on the runner.
- External cron: cron-job.org calls the dispatch API at 20:30 New York time on trading days
  (docs/bot_hosting.md). The `schedule` block stays a fallback behind `PAPER_BOT_SCHEDULE`.

## Halt rules (`configs/paper.yaml` `halt`, `kill_switch`)
- Paper window: at least 3 months (`min_paper_window_months: 3`). No Gate C conclusion and no
  model change before then; only logged bug fixes.
- Kill switch: the file `runs/paper/KILL`. The bot engages it when equity falls 20% below its
  peak, or after 3 consecutive runs with alerts. `atu2 paper kill --reason "..."` engages it by
  hand. While it exists the bot only sends the orders that flatten every position. Only the
  owner deletes it (manual restart), after a short written post-mortem.
- Turnover: above 1.0 of equity in one run, no order is sent. If the backtest's mean daily
  turnover is known, more than 2x that is alerted.
- Stale or invalid data: no trading, positions kept. Invalid model output: flat for that run.
- A rejected order is retried once, then alerted. It is reconciled the next day.

## Not built (honest list)
- Feature-drift monitoring and the weekly backtest comparison (runbook) are not automated yet.
- Alerts are the exit code (5) and the report. A failed workflow run emails the repository
  owner. There is no other channel.
