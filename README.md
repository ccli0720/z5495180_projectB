# Lightrade - FinTech Project Part B

Part B: funds, sentiment, and the app (DFF Stations 3-4). This folder is also the
public GitHub repository; the app entrypoint is `streamlit_app.py` at the root.
It continues the **Lightrade** product built in Project A.

**Lightrade** helps everyday investors compare systematic equity, crypto, and
combined funds on a transparent, auditable evidence base, inspect current
holdings, build an illustrative allocation, and read the sector news-sentiment
diagnostic — in plain English by default, with the detailed evidence and controls
a step away for experienced investors.

**Thirteen funds**: four allocation methods (Equal Weight, Minimum Variance, Risk
Parity, Maximum Sharpe) across three asset families, plus one sentiment-tilted
equity fund — 4 Combined, 5 Equity, 4 Crypto.

## Continuity with Project A

Project A built the data foundation and selected **Calendar-Aware Crypto Risk
Annualisation for the Equity-Calendar Combined Panel** as its innovation: a
coin-specific volatility factor `k = 252 + 113 x rho`, estimated for crypto risk
measured from the equity-calendar-restricted combined panel and validated
leave-one-year-out. It scales volatility only; it does not forecast returns.

**That factor is not used in the Part B results.** The crypto-only funds here are
backtested on the complete seven-day crypto calendar and keep the standard
365-period convention; the combined funds are evaluated on the equity return
calendar and report 252 periods. `k` was not applied to the covariance estimates,
the optimisers, the fund weights, the walk-forward backtests, or any fact-sheet
value. Folding a coin-specific `k` into the combined-fund risk model is a
limitation of this build and a possible future extension.

Headline lineage carried forward from Project A: **146,836** cleaned and
deduplicated headlines, of which **146,830** were aligned to an equity trading day
and scored in Part B; the remaining **6** fall after the last available trading
date and were not used.

## How to run

    pip install -r requirements.txt -r requirements-dev.txt   # dev adds nltk (VADER) + statsmodels
    python scripts/run_part_b.py            # builds the model artifacts (slow, once)
    python scripts/build_figures.py         # builds the figures and fact-sheet tables
    python scripts/run_finvader_study.py    # the FinVADER robustness study
    streamlit run streamlit_app.py          # runs the app locally
    python -m pytest -q                     # the full test suite

Every step runs on the repository's Python 3.13 interpreter with no extra installs and
no `--ignore-requires-python`.

Raw data loads through `src/data_access.py` (see `context/DATA_GUIDE.md`) during the
build only; never commit raw data. The precomputed artifacts under `results/` ARE
committed - the app reads them.

## The app

`streamlit_app.py` is a thin entrypoint. The logic lives in four local modules:

| Module | Responsibility |
|---|---|
| `src/app_data.py` | Loads and validates the artifacts; defines the product name |
| `src/app_logic.py` | Pure functions: filtering, fact sheets, allocation, sentiment stats |
| `src/app_charts.py` | Interactive Plotly charts in the project's visual language |
| `src/app_views.py` | The views, the four-stage journey, the advanced explorer, and the styling |

Seven routes, each URL-shareable via `?view=` (plus `?fund=` on the fact sheet and
`?lens=` on the advanced explorer): `overview`, `compare`, `factsheet`, `allocate`,
`sentiment`, `method`, `advanced`.

The user sees those routes as a **four-stage journey** — *Start here → Choose a
fund → Build my plan → Learn* — with `factsheet` and `method` as secondary links
under stage 2 and `method` under stage 4. Each screen leads with the plain-English
answer and one dominant next-step button; equations, full statistics, and the
FinVADER research study sit inside collapsed expanders, so nothing was removed,
only reordered.

**The advanced explorer** (`?view=advanced`) is the optional second layer for
experienced investors: rank all thirteen funds by one of three separate historical
lenses — higher return, higher Sharpe, or larger swings — filter by family and
method, and open the Maximum Sharpe diagnostics. It is a secondary destination
under *Choose a fund*, never a fifth journey stage, and the everyday journey is
unchanged. The lens is shareable: `?view=advanced&lens=sharpe` (also `return` and
`volatility`; anything else falls back to the default).

**The app reads precomputed CSVs only.** It never re-runs the ETL, the optimisers,
the walk-forward backtests, VADER, or the sentiment fusion - those run once in
`scripts/run_part_b.py`. Its inputs are `results/data/fund_returns.csv`,
`results/data/sector_sentiment_index.csv`, and the client-facing tables under
`results/tables/` (`fund_fact_sheet_summary.csv`, `current_fund_holdings.csv`,
`latest_fund_allocations.csv`, `fusion_comparison.csv`, `fusion_sensitivity.csv`).
Deployment entrypoint: `streamlit_app.py` at the repository root.

## VADER vs FinVADER: a robustness study, not a replacement

FinVADER is VADER plus two finance word lists, SentiBigNomics (7,295
terms, scaled by 0.1) and Henry's list (189 terms). This project runs it as a **separately
labelled research comparison**.

**Which results actually use a sentiment model.** VADER remains the published sentiment
baseline: the standalone sector sentiment index
(`results/data/sector_sentiment_index.csv`) and the published `Equity Risk Parity +
Sentiment` fund use it. The other **twelve funds are return-only** portfolio strategies
and use neither sentiment model. Every published artifact is unchanged by this study,
and the FinVADER tilt is **not** on the investable shelf.

**What the comparison found**, over the same 146,830 aligned headlines:

| | VADER (published) | FinVADER (research) |
|---|---|---|
| Scored exactly zero | 48.85% | 16.86% |
| Mean compound score | 0.1056 | 0.0692 |

The two models correlate at 0.60; 80.2% of scores change; 32.8% of all headlines move
from an exact zero to a non-zero score. Signs disagree on **5.28% of all 146,830 aligned
headlines** (7,752 headlines), which is **10.48% of the 73,994 headlines where both models
produce a non-zero score**. Both denominators are published, as
`sign_flips_both_nonzero_pct_of_all_rows` and `sign_flips_pct_of_both_nonzero`, because
quoting one figure with the other's wording misstates the disagreement.

**What that does and does not establish.** Fewer exact zeros means more terms matched the
lexicon. The distinction matters: an absent term contributes nothing, which is
a coverage gap, not a finding that the term is neutral. It is **not** evidence that
FinVADER is more accurate - none of these headlines carries a human sentiment label, so
neither model's accuracy is testable here. 77.7% of the newly scored headlines land within
0.05 of zero anyway, close to the neutral reading they replaced.

**The portfolio conclusion did not change.** Applying the same declared 25% multiplicative
tilt and 20-day signal window to the FinVADER index, on the same Equity Risk Parity base
and the same dates, gives a Sharpe ratio of 0.685 against 0.672 for the published VADER
tilt - better, but still below the untilted base fund's 0.723, and at 7.68% average
turnover against the base fund's 3.18%. The tilt strength was **not** re-chosen after
seeing this result.

### Python 3.13 compatibility, and the vendored lexicons

`finvader` 1.0.4 declares `requires_python >=3.8, <3.12`; this repository runs Python
3.13.5. The package is therefore **not installed** and appears in no requirements file.
Its two lexicons are plain `term -> value` dictionaries, so they are vendored unmodified
under `src/vendor/finvader/` and merged onto NLTK's VADER in the package's own order
(VADER < SentiBigNomics x 0.1 < Henry) by `src/finvader_compat.py`. That build reproduces
the official model exactly: it yields an identical 13,324-term lexicon and identical
scores on the six published reference headlines.

**The vendored lexicons are third-party material, not my work.** They come from the
official Apache-2.0 source distribution `finvader-1.0.4.tar.gz`
(sha256 `4d1037dd…46cbc`, verified against PyPI), sourced from
<https://github.com/PetrKorab/FinVADER>. Full attribution, the extraction method, and the
licence are in `src/vendor/finvader/PROVENANCE.md`. Note that the upstream `LICENSE` file
is a 39-byte classifier stub, so the canonical Apache-2.0 text is supplied alongside it.

### Study artifacts

| File | What it holds |
|---|---|
| `results/data/sector_sentiment_index_finvader.csv` | The FinVADER sector index, built by the published aggregation code |
| `results/tables/sentiment_model_comparison.csv` | Model comparison, leakage audit, and licensing provenance |
| `results/tables/finvader_headline_examples.csv` | The six published reference headlines under both models |
| `results/tables/finvader_fusion_comparison.csv` | Base vs published VADER tilt vs FinVADER scenario |
| `results/figures/fig09_vader_vs_finvader.png` | The four-panel comparison figure |

Figure 9 is built by `scripts/run_finvader_study.py` rather than `scripts/build_figures.py`,
so the eight published figures are never regenerated by this study.

The 0-100 Fear and Greed rescaling is deliberately **not** included: it is a linear
transform of the compound score and answers a different question from the model comparison.
No full-sample standardisation is applied to any trading signal.

## What is here

- streamlit_app.py    the app entrypoint (repo root)
- .streamlit/         app config
- PROJECT_BRIEF.md    the full assignment brief for your course (read this first)
- src/                your code (data_access is provided; portfolios/sentiment/fusion are yours)
- scripts/            runnable scripts that reproduce your results
- src/app_*.py        the app modules (data, logic, charts, views)
- results/            outputs: figures in results/figures/, tables in results/tables/, app data in results/data/, app screenshots in results/app/
- context/            provided data guide and project context (do not edit)
- report/             your report - see report/OUTLINE.md (author in Word, submit report.pdf)
- ai/                 your prompt logs and AI notes
- requirements-dev.txt build/repro-only deps (nltk for the VADER sentiment model, statsmodels for the Newey-West mood study); keep them out of the deployed app
- AGENTS.md / CLAUDE.md   replace the stub for your tool (you need just one) with your own

## Deploy + hand in

This folder is its own GitHub repo, independent of fins-agent. Your AI agent can run
the check and push the repo; the browser deploy is yours (it needs your login). See
PROJECT_BRIEF.md Appendix D and docs/STUDENT_DEPLOY.md (in this folder). In short:

    python scripts/check_handin.py        # your agent can run this
    # commit your precomputed app artifacts under results/ (the app reads them)
    # git init in this folder, then push the contents to a NEW private GitHub repo

Then YOU connect the repo on share.streamlit.io (entrypoint streamlit_app.py). At
hand-in, make the repo PUBLIC, submit the live URL + repo link, and also zip this
whole folder and upload the zip to Moodle.
