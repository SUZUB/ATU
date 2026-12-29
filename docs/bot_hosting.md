# Paper-bot hosting plan (nothing is enabled)

Status: the bot exists (`atu2 paper run`, atu2/paper/, docs/paper_checklist.md). The workflow
`.github/workflows/paper-bot.yml` only prints the trigger until the repository variable
`PAPER_BOT_ENABLED` is `enabled`. No secret is set, no schedule is enabled, and no order is sent.
Paper trading only (NFR-12): the bot hard-codes Alpaca's paper endpoint.

## Why an external cron
GitHub's own `schedule` trigger runs late or not at all under load, and stops after 60 days
without repository activity. The daily job has a hard deadline (orders for the next open), so an
external scheduler calls the `workflow_dispatch` API instead. The `schedule` block stays in the
workflow as a fallback, but its job is skipped unless the repository variable
`PAPER_BOT_SCHEDULE` is `enabled` (not set).

## Daily timeline (New York time)
| When | What |
|---|---|
| 20:00 | Bars for the day count as final (configs/data.yaml `settle_time`) |
| 20:30 Mon-Fri | cron-job.org calls the dispatch API (time zone America/New_York, so daylight saving is handled) |
| 20:30-20:50 | The workflow: pull bars, validate, features, frozen model (loaded by hash), 2x gross cap, targets |
| by 21:00 | Market-on-open orders (`time_in_force: opg`) queued for the next session. Alpaca accepts OPG orders from 19:00 ET the evening before until 09:28 ET; orders sent 09:28-19:00 are rejected |
| 09:30 next day | Orders fill in the opening auction |
| after the close | The next run reconciles fills, positions and P&L against the broker before computing anything |

## The dispatch call (configured by the owner on cron-job.org)
- URL: `https://api.github.com/repos/<owner>/<repo>/actions/workflows/paper-bot.yml/dispatches`
- Method `POST`; headers `Accept: application/vnd.github+json`, `X-GitHub-Api-Version: 2022-11-28`,
  `Authorization: Bearer <token>`.
- Body: `{"ref": "main", "inputs": {"mode": "dry-run"}}`. A successful call returns HTTP 204.
- Token: a fine-grained personal access token limited to this one repository with only
  "Actions: read and write". It lives only in cron-job.org; never in the repository, a log or a chat.
- `workflow_dispatch` works only for a workflow file on the default branch, so the dispatch test
  below needs this workflow on `main`.

## Alpaca paper keys (when the owner starts paper trading)
Set as repository secrets from a hidden prompt, never typed into a command line or file:
```
gh secret set APCA_API_KEY_ID          # gh prompts; the value is not echoed
gh secret set APCA_API_SECRET_KEY
```
The workflow passes them to the bot as environment variables (the only place ATU 2 reads keys).
GitHub masks secret values in logs; the bot never prints them (T-SEC). Not done yet.

## Test run proving dispatch works on this private repository
1. With the workflow on `main`: `gh workflow run paper-bot.yml --ref main -f mode=dry-run`.
2. `gh run list --workflow paper-bot.yml --limit 1`, then `gh run view <id> --log`: the log shows
   `paper-bot: event=workflow_dispatch mode=dry-run` and "nothing is traded".
3. The same through the API (what cron-job.org will do):
   `gh api -X POST repos/<owner>/<repo>/actions/workflows/paper-bot.yml/dispatches -f ref=main -f inputs[mode]=dry-run`.
4. `-f mode=paper` must fail with "REFUSED" while `PAPER_BOT_ENABLED` is not set.

Private repositories on the free plan get 2,000 Actions minutes a month; one run takes about a
minute now and is expected to take under 10 with the bot, about 220 minutes a month.
