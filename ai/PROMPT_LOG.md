# Prompt log - Project B (curated)

Twenty-seven curated entries covering the whole build, 30 July to 14 August 2026.
They are selected, not exhaustive: the Claude Code session for Project B holds 93
substantive prompts, and I have kept the ones where something went wrong, where a
product decision had to be made, or where a whole development stream turned.

**Where the prompts come from.** Every prompt below was recovered from my local
Claude Code session history for this project. Prompts are quoted, not reconstructed,
except where an entry is explicitly labelled otherwise. Because most of my prompts run
to several thousand characters, entries usually carry a *material verbatim excerpt*
rather than the whole thing; omissions inside an excerpt are marked
`[... omitted ...]`.

**How the three of us divided the work.** I set the direction, decided the scope of
each phase, tested the app myself, and decided whether a result was acceptable or
needed another pass. Codex independently audited Claude's replies against the files
and helped me turn a finding into a precisely scoped English correction prompt. Claude
Code wrote almost all of the code, tests and artifacts. Where a prompt below reads as a
tightly structured specification, that structure usually came out of that review loop
rather than from me writing it cold - the problem and the decision are mine, the
drafting of the instruction was often shared.

---

## 1. Starting Project B by migrating only what Part A had verified

**Date.** 30 July 2026.

**What I was trying to achieve.** Reuse the Part A data foundation without copying
Part A wholesale, and without inheriting anything I had not already checked.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> We are now starting FINS3645 Project B. [... omitted ...] Work only with my own
> Project A and Project B folders. You may read Project A, but you must not modify any
> Project A files. [... omitted ...] This task is Phase 1 only: migrate and verify the
> reusable Part A data foundation for Project B.
>
> 1. Do not blindly copy the whole Project A codebase. Identify the minimum reusable
> ETL and feature-engineering logic needed by Project B.
> [... omitted ...]
> 4. Do not treat the small CSV files in Project A results/data as the full modelling
> dataset. Project B must reproduce its data foundation from the hosted raw data
> through src/data_access.py.

**What Claude produced.** A `DataFoundation` layer rebuilt from the hosted data:
cleaned equity, crypto and headline panels, returns computed within ticker before
calendar alignment, an equity-calendar combined panel, and 36 passing tests.

**What was wrong, incomplete or risky.** Nothing structural at this point. The risk I
was managing was mine: it is very easy to let an assistant copy a whole prior codebase
and inherit assumptions you never re-checked, and to let small committed CSVs quietly
become the modelling dataset.

**How the issue was identified.** Pre-emptive scoping by me, informed by what the brief
warns about, rather than a defect found after the fact.

**What I decided or asked to change.** Build in reviewed phases rather than one large
generation, and forbid Part A edits outright so the two submissions cannot contaminate
each other.

**Verification.** 36 tests plus a real-data smoke check on the hosted bundle.

**Files.** `src/etl.py`, `src/features.py`, `src/foundation.py`,
`scripts/run_part_b.py`, `tests/test_etl.py`, `tests/test_features.py`,
`tests/test_foundation.py`.

---

## 2. Restoring the ticker-level missing-date audits

**Date.** 30 July 2026.

**What I was trying to achieve.** Keep the data-integrity auditing that Part A had, and
make sure gaps are reported rather than silently repaired.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> 1. Restore the ticker-level missing-date audits that existed in my own Project A data
> foundation.
>
> For equities:
> - define the observed equity calendar as the union of observed equity dates;
> - for each ticker, count dates in that observed calendar that are missing for that
> ticker; [... omitted ...]
> - distinguish these ticker-level gaps from common non-observed weekdays;
> - do not claim that generic weekday gaps are verified exchange holidays.
> [... omitted ...]
> These checks must only audit and report missing dates. Do not silently fill,
> interpolate, forward-fill, or delete observations.

**What Claude produced.** Separate equity and crypto missing-date audits with
per-ticker gap dictionaries, plus synthetic tests proving a planted gap is detected and
not repaired.

**What was wrong, incomplete or risky.** The migrated foundation had dropped the audits,
and there is a specific temptation here: describing ordinary non-trading weekdays as
verified holidays, which sounds like diligence and is not.

**How the issue was identified.** Codex's independent review of the Phase 1 reply
against the Part A implementation.

**What I decided or asked to change.** Audit only, never fill; and forbid the holiday
claim explicitly in the instruction.

**Verification.** 41 tests passing, and the real panel reported zero genuine ticker-date
gaps.

**Files.** `src/etl.py`, `src/foundation.py`, `tests/test_etl.py`.

---

## 3. The walk-forward out-of-sample engine

**Date.** 30 July 2026.

**What I was trying to achieve.** One backtest timeline that later methods could plug
into, with the no-look-ahead property built into the engine rather than promised in a
comment.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> This task is Phase 2 only: implement and validate one Combined Equal Weight
> walk-forward out-of-sample fund. [... omitted ...] The engine must:
> - accept a date-by-asset return panel;
> - accept a weight-estimation function that receives historical returns only;
> - use a 252-trading-day rolling estimation window for this combined fund;
> - rebalance monthly;
> - use only information dated strictly before the live return being calculated;
> - start the live out-of-sample period only after the initial estimation window;
> - explicitly record the first live date; [... omitted ...]
> - avoid all look-ahead bias;
> [... omitted ...] assume zero transaction costs in this baseline, but calculate and
> retain turnover so a later transaction-cost extension can use it.

**What Claude produced.** A reusable `walk_forward_backtest()` with a
first-observed-trading-day monthly rebalance, beginning-of-day weight application,
between-rebalance drift, and per-rebalance diagnostics.

**What was wrong, incomplete or risky.** The structural risk is that "no look-ahead" is
unverifiable from the outside once it is buried in a loop.

**How the issue was identified.** My own reading of the brief; I wanted the property
published rather than asserted.

**What I decided or asked to change.** Require the first live date and the window
boundaries to be recorded as data, so a reader can check the property in a CSV.

**Verification.** Focused engine tests plus the recorded live-start date in the
artifacts.

**Files.** `src/portfolios.py`, `scripts/run_part_b.py`, `tests/test_portfolios.py`.

---

## 4. Sharpe, drawdown, and refusing to fill a missing return with zero

**Date.** 30 July 2026.

**What I was trying to achieve.** Correct three metric-level defects before any further
method was built on top of them.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> 1. Correct the Sharpe-ratio definition. The fact-sheet annualised return must remain
> geometric [... omitted ...] However, the Sharpe ratio must use the conventional
> arithmetic-mean excess-return definition [... omitted ...]
>
> 2. Correct the drawdown high-water mark. [... omitted ...] drawdown must be measured
> relative to a high-water mark that includes the initial wealth of 1.0 [... omitted ...]
> A negative first live return must therefore produce a negative first-day drawdown
> rather than zero.
>
> 3. Do not silently replace missing live returns with zero for positively weighted
> assets. [... omitted ...] raise a clear ValueError containing the date and affected
> ticker names; do not fabricate a zero return.

**What Claude produced.** A geometric annualised return kept separate from an
arithmetic-mean Sharpe, a shared drawdown helper seeded at 1.0, and a fail-fast path for
a missing return on a held asset.

**What was wrong, incomplete or risky.** Mixing a geometric mean into a Sharpe ratio is
a quiet error that never raises. The drawdown bug hid a first-day loss. The zero-fill
would have silently invented a return for an asset the fund actually held.

**How the issue was identified.** Codex's independent audit of the Phase 2 reply.

**What I decided or asked to change.** Keep both return definitions but label their
different purposes; make the engine raise rather than fabricate; and require the
correction not to change the current results, since the real panel has no missing live
returns - that was the test of whether the fix was surgical.

**Verification.** Focused portfolio tests and regenerated
`results/tables/performance_metrics.csv`.

**Files.** `src/portfolios.py`, `results/tables/performance_metrics.csv`,
`tests/test_portfolios.py`.

---

## 5. Minimum Variance, Risk Parity, and the nine-fund shelf

**Date.** 30 July 2026.

**What I was trying to achieve.** Add two optimised methods, then extend all three
methods across Equity, Crypto and Combined - the shelf the brief asks for.

**Prompt sent to Claude Code.** *Material verbatim excerpts from two consecutive
original prompts.*

> The assignment warns that optimisers can appear to converge without changing weights
> when daily covariance values are too small. Use sensible scaling and explicitly test
> that the optimised methods are not silently returning the initial equal-weight vector
> unless equal weight is genuinely optimal.

> This phase should produce nine funds: [... omitted ...]
> Crypto:
> - data.crypto_returns_wide;
> - 10 cryptocurrencies;
> - full 7-day crypto calendar;
> - 365-observation rolling window;
> - 365 periods per year.
>
> Do not align the crypto-only fund to the equity calendar. Its weekend returns must
> remain part of its backtest. [... omitted ...]
> - Crypto optimised funds: maximum weight 0.25.
>
> The crypto cap cannot be 0.10 because ten assets at 10% each would force the only
> feasible portfolio to be equal weight, making optimisation meaningless.

**What Claude produced.** `minimum_variance()` and `risk_parity()` with covariance
preparation and solver validation, then the same three methods across all three families
- **nine funds** at this stage.

**What was wrong, incomplete or risky.** The failure mode the brief names: a solver that
reports success while returning the equal-weight vector it started from. And a cap that
is mathematically vacuous - ten crypto assets under a 10% cap have exactly one feasible
portfolio.

**How the issue was identified.** The stalled-solver risk came from the brief; the
crypto cap arithmetic I worked out myself when specifying the family constraints.

**What I decided or asked to change.** Family-specific caps (0.10 equity and combined,
0.25 crypto), a test that optimised weights genuinely differ from equal weight, and the
crypto fund kept on its own 7-day calendar with 365-period annualisation rather than
forced onto the equity calendar.

**Verification.** Per-rebalance records in `results/tables/optimiser_diagnostics.csv`
with solver status and the cap recorded per solve.

**Files.** `src/portfolios.py`, `results/tables/optimiser_diagnostics.csv`,
`tests/test_portfolios.py`.

---

## 6. The VADER sector index and the one-observed-trading-day lag

**Date.** 30 July 2026.

**What I was trying to achieve.** A standalone sector news-tone index that is
look-ahead safe and honest about how thin the underlying coverage is.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Preserve the raw title exactly: do not lowercase it, remove punctuation, strip
> stopwords, or otherwise preprocess it before VADER. [... omitted ...]
> - Keep a has_news indicator so a genuine VADER score of zero is distinguishable from a
> ticker-day with no headline.
> [... omitted ...] Do not call nltk.download during scoring or from Streamlit. If the
> lexicon is missing, raise a clear error that gives the exact one-time setup command.

**What Claude produced.** Headline scoring, ticker-day aggregation, a complete
ticker-by-trading-day grid, the equal-weighted sector index and its lagged counterpart,
plus a sentiment diagnostics table.

**What was wrong, incomplete or risky.** Two things I did not want taken on trust.
"Lagged" is easy to claim and easy to get wrong across a weekend. And filling a no-news
ticker-day with 0 makes a thinly covered sector look neutral rather than unknown - the
exact false comfort the brief warns about.

**How the issue was identified.** My own reading of the brief, then Codex checking the
produced artifact against the claim.

**What I decided or asked to change.** Publish the lag as an audited count rather than a
sentence, keep `has_news` so a real zero is distinguishable from silence, and keep
`nltk` out of the app entirely.

**Verification.** `results/tables/sentiment_diagnostics.csv` records
`lag_matches_previous_trading_date` = 10,060 with `lag_mismatches` = 0 and
`same_day_leaks` = 0, alongside 71,720 of 146,830 headlines scoring exactly zero
(**48.85%**) and a ticker-day coverage rate of 0.755.

**Files.** `src/sentiment.py`, `results/data/sector_sentiment_index.csv`,
`results/tables/sentiment_diagnostics.csv`.

---

## 7. The tenth fund - fusion, and keeping the negative result

**Date.** 30 July 2026.

**What I was trying to achieve.** Fold the equity sentiment into one equity fund and
measure the effect honestly, without fishing for a tilt strength that wins.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Objective
>
> Create a tenth fund:
>
>     Equity Risk Parity + Sentiment
>
> [... omitted ...] The purpose is to test whether the standalone VADER signal adds
> value. Do not tune the rule to maximise the realised 2021-2023 result. A negative
> result is acceptable and must be reported honestly.
> [... omitted ...]
> Use lagged_sentiment_index, never raw_sentiment_index, as the input available for a
> decision on date t. [... omitted ...] Important: headline_count, tickers_with_news,
> and coverage_rate in the current sentiment artifact describe the same date's raw news.
> Do not use those contemporaneous fields in the portfolio [decision].

**What Claude produced.** The tenth fund and a before-versus-after comparison. The tilt
**reduced** performance on every metric: annualised return 9.91% to 9.12%, Sharpe 0.723
to 0.672, max drawdown marginally worse, and average turnover more than doubled from
0.032 to 0.068.

**What was wrong, incomplete or risky.** The risk was mine rather than Claude's: the
obvious next move is to search for a strength that wins, which is fitting the answer to
the sample. A second, subtler risk is that the coverage fields describe the same day's
news and would leak if used in the decision.

**How the issue was identified.** My decision at the point of writing the specification,
before seeing any result.

**What I decided or asked to change.** Fix the tilt strength at 0.25, publish the losing
result as the headline outcome, and treat the sensitivity sweep as evidence rather than
a search - with the strength-zero case required to reproduce the base fund exactly.

**Verification.** `results/tables/fusion_comparison.csv` reports `fusion_effect` =
"reduced" on all six metrics over 753 live observations;
`results/tables/fusion_sensitivity.csv` shows a strength-zero residual of 6.939e-18,
i.e. floating-point noise.

**Files.** `src/fusion.py`, `results/tables/fusion_comparison.csv`,
`results/tables/fusion_sensitivity.csv`, `results/tables/fusion_diagnostics.csv`.

---

## 8. A turnover field that measured twice what it claimed

**Date.** 30 July 2026.

**What I was trying to achieve.** Make one diagnostic field consistent with the turnover
convention used everywhere else in the project.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Make one narrow correction to the reviewed fusion implementation.
>
> The fusion model, timing, weights, performance, sensitivity analysis, and negative
> conclusion have passed independent review. Do not redesign the signal, change
> TILT_STRENGTH, change any fund results, or start figures/app/report/AI-log work.
>
> Problem
>
> The project-wide turnover convention in src/portfolios.py is:
>
>     one-way turnover = 0.5 * sum(abs(new_weight - old_weight))
>
> However, src/fusion.py currently defines base_to_tilt_turnover as:
>
>     sum(abs(tilted_weight - base_weight))
>
> This is twice active share and is a gross two-sided traded-notional measure, not the
> project's stated one-way turnover. The field name therefore conflicts with every other
> turnover value in the project.
> [... omitted: the required correction, the six-point test list and the run list ...]

**What Claude produced.** The corrected definition, updated tests proving it equals
`0.5 * sum(abs(tilted - base))` and equals active share for fully invested portfolios,
and a regenerated `results/tables/fusion_diagnostics.csv`.

**What was wrong, incomplete or risky.** One field silently used a different convention
from every other turnover number in the project. Nothing failed; the number was simply
twice what its name implied, which is the kind of defect that survives into a report
table.

**How the issue was identified.** Codex's independent audit of the fusion reply against
`src/portfolios.py`.

**What I decided or asked to change.** Keep the field name, fix the definition, and
require proof that the ten funds' returns, weights and metrics were numerically
unchanged - so the correction could not quietly move a published result.

**Verification.** Focused fusion tests, the full suite, and a read-back check confirming
only the corrected diagnostic field changed.

**Files.** `src/fusion.py`, `results/tables/fusion_diagnostics.csv`,
`tests/test_fusion.py`.

---

## 9. Figures, comparison tables and the fact-sheet layer

**Date.** 30 July 2026.

**What I was trying to achieve.** Publication-quality exhibits built only from artifacts
already produced, with a coherent visual language of my own rather than the provided
style.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Build publication-quality, Word/A4-ready analytical exhibits and reusable fact-sheet
> tables from the existing precomputed artifacts.
> [... omitted ...]
> It must load only the existing files under results/data and results/tables. It must
> not download data, score VADER, solve portfolios, or rerun scripts/run_part_b.py.
> [... omitted ...] Create a small reusable module such as src/visuals.py [...] a
> colorblind-safe project palette; stable colors for Equal Weight, Minimum Variance,
> Risk Parity, and Risk Parity + Sentiment [... omitted ...] a minimum 300 DPI export
> standard.

**What Claude produced.** `scripts/build_figures.py`, a `src/visuals.py` design system,
eight figures and the client-facing exhibit tables.

**What was wrong, incomplete or risky.** The structural risk is a figure script that
quietly re-runs the model and produces exhibits that no longer match the published
artifacts.

**How the issue was identified.** My own scoping decision; the model layer was already
locked at that point and I wanted the separation enforced.

**What I decided or asked to change.** Hard separation - exhibits read artifacts and
never recompute - and one shared palette so the report, the figures and (later) the app
share a single visual language.

**Verification.** The exhibit build ran from the locked artifacts with the model
artifacts unchanged; 186 tests passing at that stage.

**Files.** `scripts/build_figures.py`, `src/visuals.py`,
`results/tables/figure_manifest.csv`, `results/figures/`.

---

## 10. Floating-point dust presented as real holdings

**Date.** 30 July 2026.

**What I was trying to achieve.** Stop the client-facing holdings tables from counting
optimiser residuals as positions.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> In scripts/build_figures.py, build_holdings_tables currently filters current holdings
> using:
>
>     target_weight > 0
>
> This incorrectly treats optimiser floating-point residuals around 1e-17 as genuine
> holdings. It inflates current_fund_holdings.csv and number_of_current_holdings in
> fund_fact_sheet_summary.csv.
> [... omitted ...]
> 3. Do not modify or renormalise the original model weights. This threshold is only for
> client-facing holdings, allocations, counts, rankings, and figures.

**What Claude produced.** A presentation-only `HOLDING_PRESENTATION_TOLERANCE = 1e-8`
with validation that the excluded mass is negligible, and regenerated exhibit tables. A
follow-up pass tightened the allocation-sum check to `np.allclose(..., rtol=0.0)`,
because NumPy's default relative tolerance made an absolute tolerance meaningless.

**What was wrong, incomplete or risky.** A fund would have been described to a user as
holding assets it does not meaningfully hold. The second defect was worse in kind: a
validation that looked strict and was not.

**How the issue was identified.** Codex's independent review of the exhibit layer,
including the check that `np.allclose([0.999995], 1.0, atol=1.1e-8)` returns `True`.

**What I decided or asked to change.** Threshold the presentation layer only - never the
model weights - and require the excluded mass to be proved negligible rather than
assumed.

**Verification.** Minimum-variance holding counts of 23, 22 and 8 confirmed on real
data; 343 published holdings; the nine model artifacts byte-identical.

**Files.** `scripts/build_figures.py`, `results/tables/current_fund_holdings.csv`,
`results/tables/latest_fund_allocations.csv`,
`results/tables/fund_fact_sheet_summary.csv`.

---

## 11. The first complete Streamlit app

**Date.** 31 July 2026.

**What I was trying to achieve.** A working investor journey over the locked artifacts,
structured so the deployed app never computes anything heavy.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> 3. Load only the precomputed CSV artifacts under results/. The deployed app must not
> rerun:
>    - ETL;
>    - optimisation;
>    - walk-forward backtests;
>    - VADER scoring;
>    - sentiment fusion.
> [... omitted ...]
> You may inspect the repository's shared fintools.apps helpers as design references,
> but do not make the standalone Project B deployment depend on importing fintools from
> outside z5495180_projectB. The Project B folder must work when it becomes its own
> repository.

**What Claude produced.** A thin `streamlit_app.py` over `src/app_data.py`,
`src/app_logic.py`, `src/app_charts.py` and `src/app_views.py`, with six routes and
deep links.

**What was wrong, incomplete or risky.** The correction pass that followed found real
product defects: clearing every asset-family filter returned all ten funds instead of
none; the sector palette had eight colours for ten sectors, so pairs of sectors were
visually identical; and the risk-return scatter's legend did not match what the markers
encoded. Separately, `scripts/check_handin.py` still hard-coded a Part A PDF filename.

**How the issue was identified.** A combination: I opened the running app and looked at
the sentiment chart with all ten sectors selected, and Codex audited the reply and the
hand-in script against the brief.

**What I decided or asked to change.** Make an empty filter mean "nothing selected"
rather than "no filter", give all ten sectors a unique colour-and-dash pair, fix the
legend to match the encoding, and make the hand-in check part-neutral.

**Verification.** 63 app tests and 282 full tests passing; the nine locked artifacts
byte-identical; the live app checked by me at a genuine 390x844 mobile viewport.

**Files.** `streamlit_app.py`, `src/app_data.py`, `src/app_logic.py`,
`src/app_charts.py`, `src/app_views.py`, `scripts/check_handin.py`,
`tests/test_app.py`.

---

## 12. Aligning Project B with the Project A product identity - without claiming credit for it

**Date.** 1 August 2026.

**What I was trying to achieve.** Make Project B continuous with the Lightrade identity
and audience established in Part A, without implying that Part A's innovation produced
Part B's numbers.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Do NOT retrofit Project A's calendar-aware annualisation factor into the Project B
> portfolio model in this pass.
>
> The nine Project B model artifacts are locked and already validated. Instead, fix the
> continuity issue through accurate disclosure:
> [... omitted ...]
> - That k factor was not applied to the current Project B portfolio covariance, fund
> weights, backtests, or fact-sheet metrics.
> - The app must state this honestly as a limitation and possible future extension. It
> must not imply that the Project A innovation generated the current Project B results.

**What Claude produced.** The Lightrade product name, audience and value proposition
carried into Project B, with an explicit disclosure that the Part A calendar-aware
factor is not applied to any Part B result.

**What was wrong, incomplete or risky.** The tempting move was to retrofit the Part A
innovation so the two parts look joined up. That would have meant regenerating locked
artifacts late, and any looser wording would have implied a link that does not exist.

**How the issue was identified.** My own product judgement, then a follow-up audit that
found the audience wording had dropped "but non-technical" from the Part A definition.

**What I decided or asked to change.** Continuity through honest disclosure rather than
retrofitting, and the exact Part A audience phrase - "financially literate but
non-technical retail investors" - used consistently.

**Verification.** App tests over the audience and tagline constants; the live app
checked by me on desktop and mobile.

**Files.** `src/app_data.py`, `src/app_views.py`, `README.md`, `tests/test_app.py`.

---

## 13. FinVADER: better coverage is not better accuracy

**Date.** 2-3 August 2026.

**What I was trying to achieve.** Test whether a finance-specific lexicon changes the
conclusion, as a labelled robustness study rather than a replacement.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> This is a research comparison, not a replacement of the existing VADER baseline and
> not an eleventh published fund.
> [... omitted ...]
> - do not claim that FinVADER is more accurate merely because it gives fewer zero
> scores.
> [... omitted ...]
> 5. include clear Apache-2.0 licensing, source URL, package version, and provenance for
> any vendored FinVADER lexicon resources;
> 6. do not describe vendored FinVADER material as original student work.

**What Claude produced.** A Python-3.13-compatible build-only analyser, a full comparison
over the same 146,830 aligned headlines, and a second fusion built on the FinVADER
index. The exact-zero share fell from 48.85% to 16.86%, correlation was about 0.60, and
roughly 80% of scores changed.

**What was wrong, incomplete or risky.** The framing. Nothing in this project measures
accuracy - there are no labelled headlines - so a lower neutral share is more *coverage*,
not more *correctness*. A follow-up audit also found the app copy implied that all ten
published funds used VADER, when nine are return-only.

**How the issue was identified.** The accuracy boundary was my instruction up front; the
app-copy overstatement was found by Codex auditing the app text against the actual
pipeline.

**What I decided or asked to change.** An explicit `accuracy_note` column in the
comparison artifact, vendored-lexicon provenance recorded with version, licence, source
URL and archive hash, the FinVADER fund labelled a non-investable research scenario, and
the app copy corrected to say that nine base funds use no sentiment at all.

**Verification.** `results/tables/sentiment_model_comparison.csv` carries the accuracy
note and provenance; `results/tables/finvader_fusion_comparison.csv` shows the FinVADER
tilt also failed to rescue the fusion.

**Files.** `src/finvader_study.py`, `src/finvader_compat.py`,
`results/data/sector_sentiment_index_finvader.csv`,
`results/tables/sentiment_model_comparison.csv`.

---

## 14. Rejecting my own app as too complicated for the user it was for

**Date.** 3 August 2026.

**What I was trying to achieve.** The app was technically complete and, when I used it,
it did not feel like a product an everyday investor would want to use.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Lightrade should help an everyday investor build an illustrative investment plan that
> they can understand and explain. The current app is technically complete but feels
> like an interactive academic report: it contains too much text, too many simultaneous
> research details, and formulas in the main user journey.
>
> Internally, treat the goal as a "beginner-first platform," but never describe users as
> stupid or use the phrase "idiot-proof" in visible copy.
> [... omitted ...]
> 1. Progressive disclosure:
>    - show the plain-English answer first;
>    - show supporting evidence second;
>    - place technical detail and formulas inside collapsed explainers.
>
> 2. One decision per screen [... omitted ...]

**What Claude produced.** A four-stage guided journey, plain-English answer cards,
collapsed explainers for methodology, and a warmer visual system - with the research
layer intact underneath.

**What was wrong, incomplete or risky.** Not a defect in the code. The product was wrong
for its stated audience, and no test would ever have told me that.

**How the issue was identified.** Me, using the app I had asked for.

**What I decided or asked to change.** Rebuild the app layer around progressive
disclosure and one decision per screen, while explicitly forbidding any change to
research methods, model outputs or locked artifacts.

**Verification.** Checksums recorded for the nine locked artifacts and Figures 1-9
before the redesign and confirmed unchanged afterwards; app tests re-run; I walked the
journey again myself.

**Files.** `src/app_views.py`, `src/app_logic.py`, `src/app_charts.py`,
`tests/test_app.py`.

---

## 15. The allocation workflow: carrying the shortlist, and letting one fund be a plan

**Date.** 4 and 10 August 2026.

**What I was trying to achieve.** Two product decisions on the same page: a button that
actually carries the funds you compared, and an allocation rule that does not force
diversification on a user who does not want it.

**Prompt sent to Claude Code.** *Material verbatim excerpts from two original prompts.*

> The "Build my plan with these" button currently opens the allocation route but does
> not carry the funds selected on the Compare page. [... omitted ...]
> - Do not silently replace a valid user selection with the first three funds.
> [... omitted ...]
> The "Understand my exposure" button currently navigates to Market mood, which is about
> news sentiment rather than allocation exposure. [... omitted ...] the button label must
> accurately describe its destination.

> 3. When exactly one fund is selected:
>    - automatically assign that fund a 100% weight;
>    - do not require the user to select another fund; [... omitted ...]
>
> 4. For a one-fund plan, show a short non-blocking explanation in plain English:
>
>    "Your plan uses one fund, so there is no diversification across Lightrade funds. The
>    fund itself may still hold many underlying assets."
>
> [... omitted ...] 6. Keep the five-fund maximum, but explain it near the selector in
> beginner-friendly language: "Choose up to five funds to keep your plan easy to
> understand. More funds do not always mean better diversification because some funds
> hold similar assets."

**What Claude produced.** Explicit plan-selection state carried from Compare and Fund
details into the allocation page, a truthful CTA label, lazy rendering for expensive
collapsed sections, and the 1-to-5-fund rule with a non-blocking single-fund
explanation.

**What was wrong, incomplete or risky.** The first version dropped the user's comparison
and silently substituted the first three funds - a small dishonesty in the interface.
Separately, requiring two funds implied that more funds is automatically better, which
is exactly the misconception the look-through exposure view exists to correct.

**How the issue was identified.** Both from me using the app: the button that lost my
selection, and the blocking message that would not let a single-fund plan through.

**What I decided or asked to change.** Carry the real selection or fall back visibly,
never invent funds the user did not choose; and make one fund a valid plan with an
honest note about what that does and does not mean.

**Verification.** App tests covering one, two-to-five and zero funds, single-fund 100%
weighting, and single-fund look-through exposure.

**Files.** `src/app_views.py`, `src/app_logic.py`, `tests/test_app.py`.

---

## 16. Deciding to serve experienced investors too: Maximum Sharpe

**Date.** 11 August 2026.

**What I was trying to achieve.** The guided journey served beginners well, but an
experienced investor had nothing to work with. I decided the platform should serve both,
which meant a return-seeking method and a way to rank the shelf.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original audit
prompt.*

> The intended future product change is:
>
> - Add `Combined Maximum Sharpe`
> - Add `Equity Maximum Sharpe`
> - Add `Crypto Maximum Sharpe`
> - Increase the investable shelf from 10 to 13 funds
> - Keep `Equity Risk Parity + Sentiment` as the only sentiment-based investable fund
> - Keep the existing guided experience for everyday investors
> - Add an optional advanced path for experienced investors
> - Let experienced investors separately explore higher historical return, higher
> historical volatility, and higher historical Sharpe ratio
>
> Do not treat higher risk, higher return, and higher Sharpe as the same objective.

**What Claude produced.** First a read-only audit, then a Maximum Sharpe optimiser built
in isolation with a deterministic multi-start policy - the design probe had found two
Combined windows where a single equal-weight start returned solver status 8.

**What was wrong, incomplete or risky.** Two defects in the first implementation. The
defensive fallback triggered on `mu.max() <= 0`, which only asks whether any single
asset has a positive mean - under a cap, every *feasible portfolio* can still have a
negative expected return while one asset is positive. And the normal path validated the
raw solver output, then clipped and renormalised the weights, which can push a weight
above the cap after validation has already passed.

**How the issue was identified.** Codex's independent audit of the optimiser reply,
including the counter-example that made the fallback bug concrete.

**What I decided or asked to change.** Base the fallback on whether a positive-return
portfolio is *feasible under the constraints*, keep the two diagnostics conceptually
separate, and re-validate candidates after cleaning rather than before. I also kept
Maximum Sharpe out of the official pipeline until it passed on its own.

**Verification.** A dedicated `tests/test_max_sharpe.py` covering the all-negative case,
the capped-but-positive-asset case, the exact zero boundary and determinism.

**Files.** `src/portfolios.py`, `tests/test_max_sharpe.py`.

---

## 17. Maximum Sharpe into the official pipeline - the 13-fund shelf

**Date.** 11 August 2026.

**What I was trying to achieve.** Promote the validated optimiser into the published
shelf only after proving it works on every historical rebalance.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> PHASE GATE - REAL-DATA PROBE
>
> Before editing the pipeline, run Maximum Sharpe in memory across every historical
> rebalance [... omitted ...]
> - the two previously identified Combined dates, 2022-11-01 and 2023-01-03, no longer
> fail the overall multi-start process;
> - no future information enters any weight calculation.
> [... omitted ...]
> If any window has no valid result, stop immediately. Do not add Maximum Sharpe to the
> official pipeline.
> [... omitted ...] The official shelf must become:
> - 4 Combined funds;
> - 5 Equity-labelled funds, including Equity Risk Parity + Sentiment;
> - 4 Crypto funds;
> - 13 investable funds in total.

**What Claude produced.** The probe passed, the three funds entered
`scripts/run_part_b.py`, and the artifacts were regenerated with the original ten funds'
rows compared row-by-row against a pre-change snapshot.

**What was wrong, incomplete or risky.** Regenerating the artifacts is the moment a
previously published result can silently move. Equity Maximum Sharpe also turned out to
be the weakest equity fund (Sharpe 0.667 against Risk Parity's 0.723).

**How the issue was identified.** My own scoping: I required a stop-the-line gate and a
snapshot comparison before any regeneration was allowed.

**What I decided or asked to change.** Keep Maximum Sharpe despite it underperforming -
comparison is the point of a shelf - and keep `Equity Risk Parity + Sentiment` as the
only sentiment-based investable fund, with no sentiment-tilted Maximum Sharpe.

**Verification.** 324 rows in `results/tables/optimiser_diagnostics.csv`, 108 of them
Maximum Sharpe (36 per family); the original ten funds' rows unchanged in the comparison
snapshot.

**Files.** `scripts/run_part_b.py`, `src/portfolios.py`,
`results/tables/optimiser_diagnostics.csv`,
`results/tables/fund_fact_sheet_summary.csv`.

---

## 18. The Advanced Fund Explorer

**Date.** 11 August 2026.

**What I was trying to achieve.** A place where an experienced investor can rank the
shelf on their own terms, without adding a fifth step to the beginner journey.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Provide three separate lenses:
>
> - Higher historical return;
> - Higher historical Sharpe;
> - Larger historical swings.
> [... omitted ...]
> Never call the first-ranked fund "best".
> [... omitted ...]
> When Crypto is ranked together with Equity or Combined, show a visible warning that:
> - Crypto uses 365 periods per year;
> - Equity and Combined use 252;
> - their live samples and calendars differ;
> - cross-family ranks are indicative rather than strictly like-for-like.

**What Claude produced.** A `?view=advanced` route mapped to the existing Choose-a-fund
stage, three lenses with explicit "does not mean" warnings, a cross-family comparability
warning, and a "the rankings disagree" panel.

**What was wrong, incomplete or risky.** The finished page leaked raw dataframe column
names - `annualised_return`, `sharpe_ratio`, `annualised_volatility` - straight into the
visible interface, and the nine-column ranking table forced horizontal scrolling at
390 px.

**How the issue was identified.** Me, opening the Advanced Explorer and reading it as a
user would.

**What I decided or asked to change.** Replace every raw identifier with an
investor-facing label and add tests that explicitly reject the raw identifiers for every
lens; add a compact mobile ranking presentation.

**Verification.** App tests asserting the human-readable labels and rejecting the three
raw identifiers; the four-stage beginner journey unchanged.

**Files.** `src/app_views.py`, `src/app_logic.py`, `tests/test_app.py`.

---

## 19. Auditing the report against what the code actually does

**Date.** 11 August 2026.

**What I was trying to achieve.** Find every place where the written report claimed
something the artifacts no longer supported.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Phase 5A - audit the report against the final Project B implementation.
>
> This is an audit-only phase. Do not edit, regenerate, rename, or delete any report
> file. [... omitted ...]

**What Claude produced.** An audit listing mismatches between the report text and the
implementation, including fund-count language left over from the ten-fund shelf.

**What was wrong, incomplete or risky.** Numbers that were true three phases earlier and
had since become false, while the prose around them still read fluently. The app copy
and the FinVADER metadata still described FinVADER as "an eleventh fund" after the shelf
had grown to 13.

**How the issue was identified.** The audit itself, which I deliberately ran as
read-only so a discrepancy could not be "fixed" by quietly rewording it.

**What I decided or asked to change.** Split audit from edit; then authorise a narrowly
scoped correction with the permitted files listed, requiring ordinal-neutral language -
"FinVADER is a non-investable research scenario, not an investable fund" - and proof of
numeric equality for the two regenerated FinVADER CSVs.

**Verification.** SHA-256 comparison of the two regenerated CSVs before and after; the
nine locked artifacts byte-identical.

**Files.** `src/app_views.py`, `src/finvader_study.py`,
`results/data/sector_sentiment_index_finvader.csv`,
`results/tables/finvader_fusion_comparison.csv`, `report/` (audited, not edited).

---

## 20. Connecting the whole shelf to sentiment - and refusing to invent a crypto link

**Date.** 11 August 2026.

**What I was trying to achieve.** I noticed that only one of thirteen funds had any
visible relationship to Market Mood, which made the sentiment work feel bolted on.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> The current product has 13 investable funds, but only Equity Risk Parity + Sentiment
> uses sentiment in portfolio construction. Market Mood therefore feels disconnected
> from the wider fund shelf.
>
> Design an evidence-based architecture in which every fund has an explicit and visible
> relationship with sentiment. Do not force equity-sector sentiment into a fund where
> the data or economic mechanism does not support it.
> [... omitted ...]
> C. Historical response connection
> The platform measures how the fund historically behaved after high or low lagged
> sentiment, without claiming that sentiment caused or predicts the return.

**What Claude produced.** A design classifying every fund into one of three connection
types, then an exposure-mapping layer over all 13 funds.

**What was wrong, incomplete or risky.** The first design let a fund be counted in more
than one class, which makes any "N funds are connected" statement meaningless. The
larger risk was crypto: the natural move is to give the four crypto funds *some*
sentiment story, but crypto headlines are not in the scored universe at all.

**How the issue was identified.** Codex's audit produced the accounting error; the
crypto question was my decision - I was not willing to publish a link the data cannot
support, however much tidier the shelf would look.

**What I decided or asked to change.** Mutually exclusive classes that add to 13
(1 direct, 8 exposure-linked, 4 crypto with historical analysis only), crypto funds
recorded as carrying no sentiment signal with the reason stated in the artifact, and
"Historical response" renamed to a mood-period comparison because "response" implies the
fund reacted.

**Verification.** `results/tables/sentiment_fund_links.csv` states for combined funds
that "the equity sleeve sits in scored sectors while the cryptocurrency sleeve carries
no sentiment signal".

**Files.** `src/sentiment_link.py`, `src/fusion.py`,
`results/tables/sentiment_fund_links.csv`,
`results/data/sentiment_fund_exposure_history.csv`.

---

## 21. Mood periods, Newey-West, and the stationary bootstrap

**Date.** 11 August 2026.

**What I was trying to achieve.** Describe how each fund behaved in high and low mood
periods without turning a description into a claim about predictive power.

**Prompt sent to Claude Code.** *Material verbatim excerpts from the S3B series of
original prompts.*

> Implement Phase S3B-1 only: construct historical market-mood states and align the 13
> published funds to them.

> Implement S3B-2B-1 only: a Newey-West HAC estimate of each fund's historical
> high-minus-low mood return contrast.

> Implement S3B-2B-2A only: a deterministic, memory-bounded stationary-bootstrap engine
> for the historical high-minus-low mood contrast.

**What Claude produced.** Expanding prior-only mood terciles with a 120-observation
warm-up, return alignment for all 13 funds, Newey-West HAC standard errors, and a
Politis-Romano stationary bootstrap producing confidence intervals.

**What was wrong, incomplete or risky.** Several real defects across the series: the
bootstrap drew 528 samples while declaring 516; a validator accepted full-sample
thresholds where the design required expanding prior-only ones; and a small-sample path
could divide by zero. The methodological risk was larger than any of them - the mood
signal is highly persistent, so the "periods" are close to a 2021-versus-2022/23 split
rather than independent episodes.

**How the issue was identified.** Codex's audits of each reply in the series, plus the
assertions Claude's own tests raised once the invariants were made explicit.

**What I decided or asked to change.** Correct each defect in a separately scoped pass,
and label the entire output as description rather than a test - the persistence
limitation stated wherever the numbers appear.

**Verification.** Every row of `results/tables/sentiment_mood_period_contrast.csv`
carries `analysis_status` = "exploratory description, not a test of predictive power".
The differences are mostly negative with intervals spanning zero - Equity Risk Parity at
-0.398 with a 95% interval of [-1.067, +0.144].

**Files.** `src/sentiment_link.py`, `src/sentiment_link_artifacts.py`,
`results/tables/sentiment_mood_period_summary.csv`,
`results/tables/sentiment_mood_period_contrast.csv`, `tests/test_sentiment_link.py`.

---

## 22. The Market Mood Briefing: my product idea, and the boundaries I put on it

**Date.** 11-12 August 2026.

**What I was trying to achieve.** A short spoken briefing that explains what news sat
behind a historical mood reading - my own product direction for making the sentiment
work usable rather than just another table.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original design
prompt.*

> A. Historical Market Mood Briefing
>
> Design an audio-first briefing inside the existing Market Mood experience.
> [... omitted ...]
> - The available evidence ends on 29 December 2023. Never describe the feature as live,
> current, real-time, today's market, or a continuously updating news service.
> [... omitted ...]
> - Do not say that a headline caused a price movement. Use association wording such as
> "reported alongside", "appeared during", or "was one of the market narratives on that
> date".
> - VADER measures news tone, not public opinion. Do not claim to measure investor
> reaction, public reaction, or what people believed.

**What Claude produced.** After a design correction pass, a pure briefing engine: date
selection, the exact 20-observation evidence window, an exact contribution
decomposition, and deterministic event selection - then a private authoring workspace
and a public projection that carries a SHA-256 of the headline instead of the headline.

**What was wrong, incomplete or risky.** The first design would have committed a 360-row
extract of original headline titles to a public repository, which is a source-data
extract however small. Later, in the verification layer, an early schema would have let
the private title column travel into the public output; and there is a
`verify_event_summaries()` function whose `verified_by` / `verified_on` fields it would
have been trivial to fill in to make the pipeline look finished.

**How the issue was identified.** The redistribution boundary came from Codex's audit of
the design against the brief; the private-column leak was caught by the test suite once
I required the public frame to refuse any input containing a title column.

**What I decided or asked to change.** No original headline text in the repository at
all; the evidence window matched to the same 20 observations the mood reading uses; and
a separate prototype publication path that never touches the human-verification fields.
Nothing in this project has been checked headline-by-headline by a person, and the
artifacts say so.

**Verification.** The contribution decomposition reconciles to the displayed mood with a
maximum error of 1.11e-16 across all 12 dates. Tests confirm no private headline appears
in the public CSV or any transcript, and that every row carries "AI-generated historical
prototype - not human verified".

**Files.** `src/briefing.py`, `tests/test_briefing.py`, `src/app_data.py`,
`results/data/market_mood_briefings.csv`.

---

## 23. The 72-event set that passed every check and was mostly wrong

**Date.** 12 August 2026.

**What I was trying to achieve.** Before publishing, look at whether the drafted
briefing events were actually about the companies they were attached to.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original prompt.*

> Begin phase I2D-2B: audit spoken-summary quality and ticker relevance across all 72
> rows.
> [... omitted ...]
> The first displayed batch showed that passing the existing mechanical diagnostics is
> not sufficient.
>
> The public transcript will combine:
> - the row's ticker;
> - the row's sector;
> - the candidate summary;
> - and, for narrated sector-tier events, the ticker's observed return.
>
> Therefore, a fluent summary that describes a different company is still unsafe, and a
> mechanically valid fragment that is difficult to understand aloud is not
> publication-ready.

**What Claude produced.** An audit of all 72 rows on two axes. The result was blunt:
**0 of 72** were fluent spoken English, **14** attached a headline about a completely
different company to a ticker, and **39** could not be shown from the headline alone to
relate to their ticker at all.

**What was wrong, incomplete or risky.** Everything had passed the mechanical gates -
shorter than the headline, no banned phrase, no verbatim copying. None of that says
anything about whether the content is true. Two of the mismatches were near-miss
collisions between similarly named issuers.

**How the issue was identified.** I asked for the first batch to be displayed to me row
by row and read them myself; that is what showed the mechanical gates were not enough,
and is why I commissioned the full audit.

**What I decided or asked to change.** I abandoned the fixed six-per-date structure and
moved to a quality-first variable count: at most three events per date, a date may
publish one or two, and a date with no eligible event is published as unavailable rather
than padded. Then I rewrote the surviving summaries into real sentences.

**Verification.** `results/data/market_mood_briefings.csv` holds **17** events across
**11** available dates; 2021-12-07 is published as unavailable with a stated reason.
Tests assert that every published headline hash is in the `clearly_aligned` set and that
no ambiguous or mismatched hash appears.

**Files.** `private/briefing_candidate_quality_audit.csv` (Git-ignored working
evidence), `results/data/market_mood_briefings.csv`,
`results/data/market_mood_briefing_dates.csv`, `tests/test_app_briefing_rewards.py`.

---

## 24. Choosing browser narration over generated audio

**Date.** 11-12 August 2026.

**What I was trying to achieve.** An audio option that costs nothing to run, needs no
key, and cannot break the deployed app - with the deadline in mind.

**Prompt sent to Claude Code.** *Material verbatim excerpts from the original design and
implementation prompts.*

> No external API, runtime LLM, paid text-to-speech service, API key, secret, or live
> news download may be required by the deployed app.
> [... omitted ...]
> Audio must never autoplay. Include play, pause, replay, speed control where feasible,
> and a transcript fallback.

> Implement a lightweight browser-generated playback option using the browser Speech
> Synthesis API if it can be done safely and quickly. [... omitted ...]
> - no MP3 generation
> - no external text-to-speech API
> - safely pass transcript text using JSON encoding or another escaping-safe method
> - never concatenate unescaped transcript or URL text into HTML or JavaScript

**What Claude produced.** Play, pause/stop and replay driven by the browser Speech
Synthesis API, with the transcript always visible and a friendly fallback where the
browser has no voice.

**What was wrong, incomplete or risky.** The transcript is injected into a `<script>`
block. `json.dumps` escapes quotes but leaves `</script>` intact, which would close the
tag early. The design feasibility work also showed voice availability is
device-dependent - `getVoices()` returns nothing at page load and a full list later.

**How the issue was identified.** The escaping gap was found by a test I required, which
checks that a hostile string cannot close the tag; the voice-availability behaviour came
out of the read-only feasibility probe.

**What I decided or asked to change.** Given the deadline, take the lightweight browser
prototype rather than build a stored-audio pipeline; harden the payload by escaping `</`
as well as the JSON quoting; and describe it in visible copy as browser-generated
narration whose voice depends on the device.

**Verification.** Tests assert the payload is JSON-encoded and cannot close the script
tag; the transcript renders on every date, available or not.

**Files.** `src/app_views.py`, `src/app_logic.py`,
`tests/test_app_briefing_rewards.py`.

---

## 25. Responsible Rewards: removing performance rewards, then removing self-certification

**Date.** 12 August 2026.

**What I was trying to achieve.** A retention feature that rewards responsible learning.
The idea was mine; so was the decision about what it must never reward.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the second original
prompt.*

> Replace the current manually claimable "Mark this learning step complete - demo"
> system with a verified learning-and-action challenge. A user must not receive points
> merely by clicking a completion button.
>
> Required design
>
> Each of the five milestones must have two gates:
>
> 1. The corresponding in-app activity was observed in session state.
> 2. The user answered its knowledge-check question correctly.
>
> Award 20 points only when both gates are satisfied. [... omitted ...]
> - A correct answer without the required observed activity earns no points.
> - Completing the activity without a correct answer earns no points.
> [... omitted ...]
> Do not claim that the prototype proves genuine learning.

**What Claude produced.** First a five-milestone page where each milestone had a button
you clicked to claim 20 points. Then, after this prompt, two gates per milestone: an
observed in-app activity plus a knowledge check, with retry allowed and the answer never
revealed before submission.

**What was wrong, incomplete or risky.** The first version was self-certification. A
button labelled "I did this" measures nothing, and presenting it as a *responsible
investor* reward is close to dishonest. An earlier concept had also scored users on
portfolio outcomes, which rewards profit and risk-taking in a product aimed at
beginners. Separately, the original bands paid the maximum 10% at 80 points, so a user
could skip a fifth of the content and still get everything.

**How the issue was identified.** Me, looking at the finished page and realising the
button created no threshold at all.

**What I decided or asked to change.** Drop the performance-based rewards entirely;
require observed activity *and* a correct answer; move the top band to 100 points only;
and state plainly that the feature verifies observed actions and quiz answers, not
learning.

**Verification.** 72 tests in `tests/test_app_briefing_rewards.py` prove that activity
alone earns 0, a correct answer without the activity earns 0, both together earn exactly
20, a milestone cannot pay twice, 10% is reachable only at exactly 100, and reset clears
activities, answers and points together. One test asserts no manual completion button
exists anywhere in `src/app_views.py`.

**Files.** `src/app_logic.py`, `src/app_views.py`,
`tests/test_app_briefing_rewards.py`.

---

## 26. Advice risk in the guided screener

**Date.** 3 August 2026 (the boundary was set in the redesign prompt); the complaint
scenario is my own framing.

**What I was trying to achieve.** Keep a guided shortlist genuinely useful without
letting it become an advice engine - the risk that would matter if this were a real
product.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the original UX redesign
prompt.*

> Important boundary
>
> This remains an educational historical-backtest tool. It must not:
>
> - execute trades;
> - claim to provide personalised financial advice;
> - guarantee that a fund suits a user;
> - imply future returns;
> - call a historical preference match a recommendation.
>
> It may provide a transparent educational shortlist based on user-selected preferences
> and clearly explain why each fund appears.

**The complaint scenario.** *Reconstructed summary - not a verbatim prompt.* Separately
from the session above, I worked through the case of a user who follows the guided
screener, loses money, and complains that the app told them what to buy. That
walkthrough does not appear in the Claude Code history; it shaped how I read the screens
afterwards rather than producing an implementation prompt of its own.

**What Claude produced.** A preference step framed around what the user is comfortable
with, the standing line "Educational tool, historical backtest, not financial advice" on
every screen, and an explanation of why each shortlisted fund appears.

**What was wrong, incomplete or risky.** A preference question that produces a shortlist
reads as "this fund suits you", and one disclaimer at the bottom of a page does not undo
that. No test catches this.

**How the issue was identified.** My own product judgement while walking the journey.

**What I decided or asked to change.** Never call a preference match a recommendation,
allow a single-fund plan so no option is withheld, and use the Responsible Rewards quiz
to teach directly that accepting bigger swings carries **no promise of a higher return** -
the misconception most likely to sit behind such a complaint.

**Verification.** Route-level app tests over all eight routes and the standing
disclosure line; I walked the journey myself rather than relying on the tests.

**Files.** `src/app_views.py`, `src/app_logic.py`, `tests/test_app.py`.

---

## 27. The report, the AI workflow pack, and finalisation

**Date.** 11-14 August 2026.

**What I was trying to achieve.** Finish the written report honestly, then produce the
AI workflow pack and get the project submitted and deployed.

**Prompt sent to Claude Code.** *Material verbatim excerpt from the AI-pack prompt.*

> Create an honest, curated AI workflow pack based only on work that actually occurred.
> [... omitted ...]
> Do not claim that this completed CLAUDE.md existed from the beginning. State honestly
> that it consolidates the working instructions repeatedly supplied during the project.
> [... omitted ...]
> Never invent a prompt, test result, human review, date, approval, file change or
> correction.
> [... omitted ...]
> 5. Remove ai/prompt_log_template.md after ai/PROMPT_LOG.md has been created and
> verified, because the file contains a provided example that must not be submitted as
> if it were the student's work.

**What Claude produced.** `CLAUDE.md` and `AGENTS.md` written from the standing rules I
had repeated all project, the first version of this log, and `ai/AI_NOTES.md`; the
provided template was deleted. A final finalisation step then covered submission
housekeeping and deployment to a public GitHub repository and Streamlit Community Cloud.

**How the report was actually produced.** AI assisted with structure, draft material,
language checking and factual review against the artifacts, and ran the read-only audit
in entry 19. I rewrote it with the assistance of AI, checked the figures and appendix
references, cut the word count to the limit, and verified the references. The economic
interpretation as submitted is my own writing, produced with that AI assistance in the
drafting stages - not written by AI and handed in unread, and not produced without AI
involvement either.

**What was wrong, incomplete or risky.** Two risks specific to writing a log at the end.
First, presenting the standing rules as though they had been written down on day one;
they were not, and `CLAUDE.md` says so in its opening lines. Second, presenting
reconstructed prompts as quotes - the first version of this log described five early
entries as reconstructions when the original session history still existed. This
revision replaced them with the real prompts. During deployment, a commit trailer also
attributed co-authorship in a public repository under my name without my agreement; I
had it removed and the history rewritten.

**How the issue was identified.** My own review of the first version of this log, and my
check of the repository after it was pushed.

**What I decided or asked to change.** Rebuild the log from the actual session history
rather than from summary memory; keep every reconstruction explicitly labelled; and
require the pack to be scanned for leaked headline text, keys and personal information
rather than assumed clean.

**Verification.** The nine locked artifacts confirmed byte-identical;
`scripts/check_handin.py` passing apart from items outside the AI pack; a scan
confirming no private headline, candidate summary, key, password or contact detail
appears in the pack.

**Files.** `CLAUDE.md`, `AGENTS.md`, `ai/PROMPT_LOG.md`, `ai/AI_NOTES.md`.

---

## What I take from these twenty-seven entries

The mechanical checks were never the hard part. Claude Code passed its own gates almost
every time; what it could not do was notice that 72 events passing every gate were
mostly about the wrong companies, that a claimable button measures nothing, that an app
can be complete and still be wrong for the person it is for, or that "better lexicon"
was a claim I had no data to make. Those came from a second tool auditing the first,
from opening the app and using it myself, and from insisting that evidence live in an
artifact rather than in a confident sentence in a reply.
