# ADR 0009: Cross-check source unavailable; replacement for Stooq

Status: Proposed, awaiting review · Date: 2026-12-06 · Amends: ADR 0004 (second source) · Requirement: FR-02

## Context
ADR 0004 says a second free daily-price source cross-checks Alpaca closes. The adapter
(`DailyPriceSource`, `atu2/data/cross_check.py`) shipped with Stooq's CSV endpoint
(`https://stooq.com/q/d/l/?s=<ticker>.us&i=d`), tested only against recorded fixtures.

First real download (2026-12-06, 40 tickers, SIP feed):
- Stooq answered **HTTP 404 for every ticker**, SPY included.
- One manual request from the development machine (no retry) got **HTTP 200,
  `text/html`**: a JavaScript "verify your browser" page, not CSV.

Stooq now blocks scripted clients, so it cannot serve as an automated source. Before this
change the CLI reported each 404 as `FAIL` and counted all 40 tickers as failed. That
mixed up two different statements:
- "the second source disagrees with our data", which is evidence the data is wrong;
- "the second source could not be asked", which says nothing about the data.

## Decision (implemented on this branch)
1. A new named error, `SourceUnavailableError` (a subclass of `DataSourceError`). A
   source raises it when it cannot be reached (non-200) or does not serve a price CSV.
   `CrossCheckError` stays reserved for real disagreement (mismatch share or too little overlap).
2. `atu2 data download` records such tickers as `source unavailable`. They are **not**
   counted in `failed` and do not change the exit code. They are listed separately under
   `cross_check_unavailable` in the download report, and one NOTE line says how many
   tickers were not cross-checked.
3. After the first unavailable answer, the source is not asked again in the same run
   (no request per ticker to a source that is down).
4. Validation failures still fail the run, whatever the cross-check status.

Consequence: until a replacement source is chosen, **FR-02's second-source check is not
being performed.** This is a known gap. Every download report and NOTE line shows it, so
the gap cannot pass silently.

## Proposed replacement (decision needed; not implemented)
Rules: no new key from the owner, no network calls in tests (recorded fixtures), behind the
existing `DailyPriceSource` adapter, compared on daily returns.

| Option | Independent of Alpaca? | Key | Stability / terms | Notes |
|---|---|---|---|---|
| A. Alpaca IEX vs SIP raw closes | Partly: different trade prints (IEX venue only vs consolidated tape), same vendor and same corporate-action file | existing Alpaca keys | official API | Catches bad prints and missing days. Cannot catch a wrong split or dividend factor, because both feeds share it. The IEX close is the last IEX trade, not the closing auction, so low-volume funds (FXB, FXY, FXE, DBC, DBA) will disagree by more than 0.5 % on some days: tolerance per liquidity bucket, or liquid tickers only. |
| B. Yahoo Finance chart JSON (`query1.finance.yahoo.com/v8/finance/chart/<T>`) | Yes | none | Unofficial, undocumented, rate-limited; terms forbid automated use for some purposes; may block like Stooq | Same failure mode as Stooq. Not recommended as a build dependency. |
| C. Nasdaq.com historical endpoint (`api.nasdaq.com/api/quote/<T>/historical`) | Yes | none | Unofficial; needs browser-like headers; raw (unadjusted) closes only | Fragile, and raw closes need our own split handling to compare returns. |
| D. Internal corporate-action consistency check (no second source) | n/a | none | Offline, deterministic | Wherever `adj_close / close` steps by more than a threshold, require a matching raw-close jump (split) or a size consistent with a distribution. Catches adjustment errors, which option A cannot. |

**Recommendation: A + D together.**
- A gives an independent read of *prices*, using only the keys we already have and the
  official API.
- D covers the *adjustment* factors, which A cannot see.
- Run on the real data (2026-12-06), a D-style scan found 14 factor steps over 5 %, all
  explained:
  - EWJ 2016-11-07 (1:4 reverse split);
  - UNG 2018-01-05 and 2024-01-24 (reverse splits);
  - USO 2020-04-29 (1:8 reverse split);
  - XLB, XLE, XLK, XLU and XLY 2025-12-05 (splits);
  - DBC, EWZ (twice) and UUP (large year-end distributions).
- It found no case where the adjusted series itself jumps by more than 25 % across a
  factor change.

B and C are kept out because they depend on unofficial endpoints that can block scripted
clients at any time, which is what happened to Stooq.

If accepted, this would be implemented as:
- `AlpacaFeedSource` (an IEX-feed `AlpacaDailyClient` behind `DailyPriceSource`);
- a `corporate_action_findings` validator;
- config in `configs/data.yaml` `cross_check` (source `alpaca_iex`, tolerance buckets);
- recorded fixtures.

The `stooq` setting would be retired.

## Consequences
- Download runs no longer report a false 40/40 failure when the second source is down.
- Until the replacement lands, the cross-check part of FR-02 is open. M2 can start on the
  validated cache, but this gap stays listed in the M1 stop report.
