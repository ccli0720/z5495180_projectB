# CLAUDE.md - my instructions for Claude Code on Project B

**Honest note on this file.** I did not write this file in one go at the start. It
consolidates the standing rules I gave Claude Code repeatedly across the build, in
prompt after prompt, once I saw which mistakes kept recurring. I wrote it down here
so the rules stop depending on me remembering to repeat them. The prompt log in
`ai/PROMPT_LOG.md` shows where each rule came from.

## What this project is

Project B for FINS3645. A shelf of 13 walk-forward out-of-sample funds across
Equity, Crypto and Combined families, a VADER sector news-sentiment index, a
sentiment-tilted fund, a FinVADER robustness study, and a Streamlit app
("Lightrade") that everyday investors can actually follow.

Data comes only through `src/data_access.py` (the provided helper, frozen - do not
edit). Raw `.parquet` is never committed. The app reads committed CSVs under
`results/` and nothing else.

## Before you act

1. Read `PROJECT_BRIEF.md` and `context/` first. The brief decides scope, filenames
   and the marking bands; my prompt does not override it.
2. State the plan and the files you will touch before editing.
3. If the task is ambiguous in a way that changes the numbers, ask. If it is
   ambiguous in a way that does not, choose the simpler option and say so.

## Method rules (these are the ones I care about most)

- **No look-ahead, ever.** Weights at a rebalance use only data strictly before it.
  The out-of-sample period starts after the estimation window, not at the first date
  in the data.
- **Annualise with the right factor**: 252 for Equity and Combined, 365 for Crypto.
  Never mix them in one table without labelling the periods-per-year column.
- **Only information available at the rebalance.** No survivorship filtering on
  future membership, no full-sample statistics inside a walk-forward loop.
- **Sentiment is equity-only** unless the data actually support another link. Crypto
  headlines are not in the scored universe, so a crypto sentiment claim is invented
  until proven otherwise.
- **Lag tradable sentiment by at least one observed equity trading day.** Day t uses
  the index from the previous observed trading date. A Saturday and a Monday headline
  both align to Monday and are first usable on Tuesday.
- **A VADER score of zero is not "no information".** Roughly half of finance
  headlines score exactly zero. Report the neutral share and the coverage rate next
  to any index value.

## Artifacts and protection

- The nine locked model artifacts (`fund_returns`, `fund_weights`,
  `sector_sentiment_index`, `performance_metrics`, `optimiser_diagnostics`,
  `fusion_diagnostics`, `fusion_comparison`, `fusion_sensitivity`,
  `sentiment_diagnostics`) must not change unless the task explicitly authorises a
  regeneration.
- **Record SHA-256 before and after** any phase that touches `results/`, and prove
  byte-identity in the report back to me. If a hash moves without authorisation,
  stop and tell me.
- Write artifacts atomically (temp file then replace), build everything before
  writing anything.
- Validate on load: required columns, column order, key uniqueness, date coverage,
  weights summing to 1 within tolerance, and finite values. Fail closed with a clear
  message rather than rendering a broken page.

## Verification

- Prove claims with tests and numerical reconciliation, not by looking at a chart.
  "The figure looks right" is not evidence.
- Reconcile decompositions to a stated tolerance and show the residual.
- Run `pytest -q`, `ruff check` on every file you changed, and
  `python scripts/check_handin.py` before saying a phase is finished.
- When you fix a test failure, fix the cause. Do not weaken an assertion to get
  green, and tell me if a test was wrong rather than quietly changing it.

## Honesty rules

- **Never claim human verification that did not happen.** Do not populate
  `verified_by` or `verified_on`, and do not describe AI-drafted text as reviewed.
- Report negative results plainly. The sentiment tilt reduced Sharpe; say so and keep
  the evidence.
- Do not describe historical analysis as live, and never state or imply that a
  headline caused a price move.
- If you could not finish something, say which part and why, rather than narrowing
  the task silently.

## Scope discipline

- Do not edit `report/`, `ai/`, `context/`, deployment config, `requirements*.txt`,
  or components unrelated to the task, unless I ask for it in that prompt.
- Do not commit, push or deploy. I do that myself.
- Keep the app light: load precomputed results only. No ETL, no optimiser, no VADER
  and no `nltk` import at app runtime - the free tier cannot carry it.
- Prefer editing existing modules (`src/app_data.py`, `src/app_logic.py`, `src/app_charts.py`,
  `src/app_views.py`) over adding new ones.

## Writing in the app

Plain English for everyday investors. Short sentences, no jargon in the main path,
detailed methodology tucked into expanders. Never write anything that reads as
financial advice or a recommendation.
