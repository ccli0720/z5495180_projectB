# Prompt log - Project B (curated)

Twelve entries, chosen because something went wrong or a judgement call had to be
made. Routine successes are not logged. Claude Code did the implementation; Codex
audited its replies and helped me find the defects before I sent the next prompt.

**On prompt wording.** Entries 6-11 come from a Claude Code session I still have, so
those prompts are quoted from what I actually sent. Entries 1-5 are from earlier
sessions I no longer hold in full; their prompts are reconstructions and are labelled
as such. Entry 12 condenses the whole finalisation stage into one summary rather than
quoting each instruction separately. Every *finding*, number, file and test result below is taken from the
artifacts and test output in this repository, not from memory.

---

## 1. Walk-forward out-of-sample fund construction

**What I wanted.** A walk-forward backtest with a rolling estimation window and
monthly rebalancing, where the live period starts after the window rather than at the
first date in the data.

**Prompt.** *Reconstructed from the conversation; not a verbatim transcript.*
"Build the walk-forward backtest: rolling estimation window, monthly rebalance,
weights from past data only. The out-of-sample period must start after the first
window closes. Equity annualises on 252, crypto on 365."

**What the assistant produced.** A working walk-forward loop with a per-rebalance
diagnostics record, which became `results/tables/optimiser_diagnostics.csv`
(324 rows - one per fund-rebalance).

**What was wrong, incomplete or risky.** My concern from the brief was the classic
failure: computing statistics on the whole sample and then slicing. The thing I could
not check by reading the code was whether the live start date was genuinely after the
window, so I asked for it to be published rather than asserted.

**What I changed or asked for.** I asked for `live_start_date`, `window_start`,
`window_end` and `n_window_observations` to be written into the artifacts, so the
no-look-ahead property is visible in a CSV instead of buried in a loop. Equity and
Combined funds start live on 2021-01-04 and Crypto on 2021-01-01; the crypto date
differs because crypto trades every day, which is the same reason the annualisation
factor differs.

**Verification.** `results/tables/fund_fact_sheet_summary.csv` carries
`live_start_date`, `estimation_window_days` and `periods_per_year` per fund, so 252
vs 365 is checkable per row rather than assumed. The diagnostics table records every
solve.

**Files.** `src/portfolios.py`, `scripts/run_part_b.py`,
`results/tables/optimiser_diagnostics.csv`, `results/tables/fund_fact_sheet_summary.csv`.

---

## 2. Optimisers, the 10% cap, and Maximum Sharpe

**What I wanted.** Four methods per family - Equal Weight, Minimum Variance, Risk
Parity and Maximum Sharpe - with a per-asset weight cap so no single name dominates.

**Prompt.** *Reconstructed from the conversation; not a verbatim transcript.*
"Add Maximum Sharpe to every family and apply a 10% per-asset cap. Show me the
diagnostics for whether the solver actually converged and whether the cap binds."

**What the assistant produced.** All four methods across Equity, Crypto and Combined -
13 funds in total once the sentiment-tilted fund is included.

**What was wrong, incomplete or risky.** The diagnostics showed the cap binding on
Minimum Variance and Maximum Sharpe at **every** rebalance, not occasionally. The
brief warns that optimisers on tiny daily covariances can stall below tolerance, so a
constraint that always binds is exactly the situation where I should not just accept
the weights. There was no declared rule for what happens to the weight that the cap
displaces.

**What I changed or asked for.** I made the redistribution rule explicit rather than
implicit in whatever the solver returned, and I kept the per-rebalance diagnostics as
a published artifact so a reader can see how often the constraint bound. I decided
not to drop Maximum Sharpe despite it being the weakest equity performer
(Sharpe 0.667 against Risk Parity's 0.723) - a method that underperforms is a result,
not a reason to hide it.

**Verification.** `results/tables/optimiser_diagnostics.csv`, 324 rows with
`solver_success` and `solver_algorithm` per rebalance. Sharpe ratios across all 13
funds are in `results/tables/fund_fact_sheet_summary.csv`.

**Files.** `src/portfolios.py`, `results/tables/optimiser_diagnostics.csv`.

---

## 3. VADER sector index and the one-trading-day lag

**What I wanted.** A sector news-tone index over the 10 equity sectors, with the lag
the brief requires and an honest treatment of ticker-days with no headlines.

**Prompt.** *Reconstructed from the conversation; not a verbatim transcript.*
"Score the headlines with VADER, average to ticker-day then to sector, and lag the
index by at least one observed equity trading day. Write a diagnostics table showing
the neutral share, the coverage rate and whether any same-day leak exists."

**What the assistant produced.** A sector index over 1,006 trading dates and
10,060 sector-day rows, plus `results/tables/sentiment_diagnostics.csv`.

**What was wrong, incomplete or risky.** Two things I had to force into the open.
First, the lag: "lagged" in code is easy to claim and easy to get wrong at weekends.
Second, the neutral treatment: filling a ticker-day with no headline as 0 makes a
thinly covered sector look neutral rather than unknown, which is precisely the false
comfort the brief warns about.

**What I changed or asked for.** I asked for the lag to be *audited*, not asserted -
a check that every lagged value equals the previous observed trading date's raw index,
with the mismatch and same-day-leak counts published. And I asked for the neutral-fill
choice to be written into the artifact as a sentence a reader will see, not a code
comment.

**Verification.** `results/tables/sentiment_diagnostics.csv` reports
`lag_matches_previous_trading_date` = 10,060 with `lag_mismatches` = 0 and
`same_day_leaks` = 0. It also reports 71,720 of 146,830 headlines scoring exactly zero
(**48.85%**) and a ticker-day coverage rate of 0.755, with an explicit note that a 0
must be read alongside `has_news` and `coverage_rate` and is not evidence of "no
information".

**Files.** `src/sentiment.py`, `results/data/sector_sentiment_index.csv`,
`results/tables/sentiment_diagnostics.csv`.

---

## 4. Sentiment fusion - keeping a negative result

**What I wanted.** Fold the equity sentiment into an equity fund and measure the
before-and-after effect honestly.

**Prompt.** *Reconstructed from the conversation; not a verbatim transcript.*
"Add a sentiment tilt to Equity Risk Parity at strength 0.25, keep it look-ahead
safe, and produce the before-vs-after comparison table. Do not tune the strength to
make it win."

**What the assistant produced.** `Equity Risk Parity + Sentiment` and a comparison
table. The tilt **reduced** performance on every metric: annualised return 9.91% to
9.12%, Sharpe 0.723 to 0.672, max drawdown slightly worse, and average turnover more
than doubled from 0.032 to 0.068.

**What was wrong, incomplete or risky.** The risk here was mine, not the assistant's:
the obvious next move is to search for a tilt strength that wins. That would be
fitting the answer to the sample. There was also a subtler issue - a sensitivity sweep
is only meaningful if the strength-zero case reproduces the base fund exactly.

**What I changed or asked for.** I kept strength fixed at 0.25 and published the
losing result as the headline outcome. I asked for a sensitivity sweep as evidence
rather than as a search, with the strength-zero case reconciling numerically to the
base fund - the residual in `results/tables/fusion_sensitivity.csv` is 6.939e-18, i.e. floating-point
noise, which tells me the overlay is genuinely doing nothing at zero.

**Verification.** `results/tables/fusion_comparison.csv` (six metrics, 753 live
observations, `fusion_effect` = "reduced" on every row) and
`results/tables/fusion_sensitivity.csv`.

**Files.** `src/fusion.py`, `results/tables/fusion_comparison.csv`,
`results/tables/fusion_sensitivity.csv`, `results/tables/fusion_diagnostics.csv`.

---

## 5. FinVADER - better coverage is not better accuracy

**What I wanted.** Test whether a finance-specific lexicon changes the conclusion.

**Prompt.** *Reconstructed from the conversation; not a verbatim transcript.*
"Re-score the headlines with FinVADER, compare against VADER, and rebuild the fusion
on the FinVADER index. Report what actually changes."

**What the assistant produced.** A full comparison and a second fusion. FinVADER cut
the exact-zero share substantially and changed a large share of scores.

**What was wrong, incomplete or risky.** The framing. It is tempting to write "the
better lexicon" - but nothing in this project measures accuracy. There are no labelled
headlines, so a lower neutral share means *more coverage*, not *more correctness*. If
I had let that slide it would have been a false claim in the report.

**What I changed or asked for.** I asked for an explicit `accuracy_note` column in the
comparison artifact stating that improved coverage is not evidence of improved
accuracy, and for the FinVADER fund to be labelled a research scenario that is not
investable or offered. The FinVADER-tilted fund also did not rescue the tilt.

**Verification.** `results/tables/sentiment_model_comparison.csv` carries the
`accuracy_note` plus the vendored lexicon provenance (version, licence, source URL and
archive SHA-256), and `results/tables/finvader_fusion_comparison.csv` carries the
second fusion result.

**Files.** `src/finvader_study.py`, `src/finvader_compat.py`,
`results/data/sector_sentiment_index_finvader.csv`,
`results/tables/sentiment_model_comparison.csv`.

---

## 6. Connecting funds to market mood - and refusing to invent a crypto link

**What I wanted.** Every one of the 13 funds to say something honest about its
relationship to the news-tone signal, including the funds that have no relationship.

**Prompt.** "Phase S1 - design a shelf-wide sentiment architecture. This is an
audit-and-design phase only." Followed by a correction prompt listing seven issues,
including "mutually exclusive counting" and replacing the phrase "Historical response"
with "Historical mood-period comparison".

**What the assistant produced.** A design classifying each fund's connection, then an
exposure-mapping layer and a mood-period comparison for all 13 funds.

**What was wrong, incomplete or risky.** The first design let a fund be counted in more
than one connection class, which makes any "N funds are connected" statement
meaningless. Worse, the natural move for crypto funds was to describe *some*
relationship to sentiment. Crypto headlines are not in the scored universe at all. I
was not prepared to publish a link that the data cannot support, however much it would
tidy up the shelf.

**What I changed or asked for.** I required mutually exclusive classes, and for crypto
funds to be recorded as carrying no sentiment signal with the reason stated in the
artifact. I also had "Historical response" renamed, because "response" implies the
fund reacted to the signal, which is exactly the causal claim I cannot make.

**Verification.** `results/tables/sentiment_fund_links.csv` states for combined funds
that "the equity sleeve sits in scored sectors while the cryptocurrency sleeve carries
no sentiment signal", and every row of
`results/tables/sentiment_mood_period_contrast.csv` carries
`analysis_status` = "exploratory description, not a test of predictive power". The
mood-period differences are mostly negative with bootstrap intervals spanning zero -
for example Equity Risk Parity at -0.398 with a 95% interval of [-1.067, +0.144] - so
describing them as an effect would have been wrong.

**Files.** `src/sentiment_link.py`, `results/tables/sentiment_fund_links.csv`,
`results/tables/sentiment_mood_period_summary.csv`,
`results/tables/sentiment_mood_period_contrast.csv`.

---

## 7. Market Mood Briefing - the audit that cut 72 events to 17

**What I wanted.** A short spoken briefing per quarter explaining what news sat behind
a historical mood reading.

**Prompt.** "Begin phase I2D-2B: audit spoken-summary quality and ticker relevance
across all 72 rows... a fluent summary that describes a different company is still
unsafe, and a mechanically valid fragment that is difficult to understand aloud is not
publication-ready."

**What the assistant produced.** Earlier phases had built 72 events (12 dates x 6) with
AI-drafted summaries that passed every mechanical check - shorter than the headline, no
banned phrase, no verbatim copying. The audit classified all 72 on two new axes.

**What was wrong, incomplete or risky.** The audit result was blunt: **0 of 72** were
fluent spoken English, **14** attached a headline about a completely different company
to a ticker, and **39** could not be shown from the headline alone to relate to their
ticker at all. Passing the mechanical gates had told me nothing about whether the
content was true or usable. Two of the mismatches were near-miss name collisions
between similarly named issuers, which is exactly the error a careless reader would
miss.

**What I changed or asked for.** I abandoned the fixed six-per-date structure. I kept
only the `clearly_aligned` rows, capped each date at three events, allowed a date to
publish one or two, and allowed a date to be **unavailable** rather than padded. I
rewrote the surviving summaries by hand into real sentences. One further event was
dropped at build time because its headline was a price forecast, and no faithful
summary of a forecast can avoid publishing a prediction.

**Verification.** `results/data/market_mood_briefings.csv` holds **17** events across
**11** available dates; 2021-12-07 is published as unavailable with a stated reason.
`tests/test_app_briefing_rewards.py` asserts that every published hash is in the
`clearly_aligned` set and that no ambiguous or mismatched hash appears.

**Files.** `private/briefing_candidate_quality_audit.csv` (working evidence, not
submitted), `results/data/market_mood_briefings.csv`,
`results/data/market_mood_briefing_dates.csv`.

---

## 8. Not publishing headline text, and not faking human review

**What I wanted.** A briefing that a user can check against the source, without me
redistributing the news provider's headlines in my repository.

**Prompt.** "The original title may exist only in the in-memory private selection
frame... Do not write it to disk and do not create a committed or public evidence
artifact in this phase." Later: "Do not fill or fabricate: verified_by, verified_on,
human_review_status, human_review_notes... These summaries are not human verified."

**What the assistant produced.** A verification layer with a private authoring
workspace and a public projection, where the public rows carry a SHA-256 of the
headline instead of the headline.

**What was wrong, incomplete or risky.** Two near-misses I caught through the review
loop. First, an early version of the public schema would have let a private column
travel outward; the fix was to refuse any input frame that even *contains* a title
column. Second, and more serious: there is a `verify_event_summaries()` function with
`verified_by`/`verified_on` fields, and it would have been trivially easy to fill them
in to make the pipeline look complete. Nothing in this project has been checked
headline-by-headline by a person.

**What I changed or asked for.** The published briefing goes out through a separate
prototype path that never touches the human-verification fields, and every row and
every transcript carries "AI-generated historical prototype - not human verified". The
human-verification path exists in `src/briefing.py` but is deliberately unused.

**Verification.** `tests/test_app_briefing_rewards.py` checks that no private headline
appears in the public CSV or in any transcript, that the public frame has no
`verified_by`/`verified_on` columns, and that every row carries the prototype
disclosure. Locked-artifact hashes are asserted in the same file.

**Files.** `src/briefing.py`, `src/app_data.py`,
`results/data/market_mood_briefings.csv`.

---

## 9. Responsible Rewards - from a button you click to a gate you have to pass

**What I wanted.** A rewards feature that encourages responsible learning without
rewarding trading, risk-taking or performance.

**Prompt.** "Replace the current manually claimable 'Mark this learning step
complete - demo' system with a verified learning-and-action challenge. A user must not
receive points merely by clicking a completion button."

**What the assistant produced.** The first version had five milestones, each with a
button the user clicked to claim 20 points. It worked, it looked complete, and it was
worthless as evidence of anything.

**What was wrong, incomplete or risky.** Self-certification. A button labelled "I did
this" measures nothing, and presenting it as a "responsible investor" reward is close
to dishonest. Separately, the original discount bands gave 10% at 80 points, so a user
could get the maximum benefit while skipping a fifth of the content.

**What I changed or asked for.** Two gates per milestone: the app must *observe* the
activity in session state (a preference actually chosen, two distinct funds actually
compared, the look-through exposure actually reached, an available briefing actually
opened, the Market mood page actually rendered), **and** the user must answer that
milestone's knowledge check correctly. Neither gate alone pays anything. I also moved
the top band to 100 points only, so 10% requires all five. I removed the earlier
investment-performance framing entirely - nothing rewards profit, deposits, trading
frequency or choosing higher risk.

**Verification.** `tests/test_app_briefing_rewards.py` (72 tests) proves that activity
alone earns 0, a correct answer without the activity earns 0, both together earn
exactly 20, a milestone cannot pay twice, 10% is reachable only at exactly 100, and
reset clears activities, answers and points together. A test also asserts that no
manual completion button exists anywhere in `src/app_views.py`.

**Files.** `src/app_logic.py`, `src/app_views.py`,
`tests/test_app_briefing_rewards.py`.

---

## 10. Guided screener, advice risk, and the complaint scenario

**What I wanted.** An app that helps a first-time investor choose between 13 funds
without becoming an advice engine.

**Prompt.** *Reconstructed from the conversation; not a verbatim transcript.*
"Walk through the journey as a user who loses money after following the guided
screener and then complains. Where does this app imply a recommendation, and what
needs to change?"

**What the assistant produced.** A walkthrough identifying where the flow shades from
information into implied advice - a preference question leading to a shortlist reads
as "this fund suits you".

**What was wrong, incomplete or risky.** This is the risk that would matter in a real
product and the one no test catches. The guided path selects funds based on a stated
risk preference; a user who lost money could reasonably say the app told them what to
buy. A single disclaimer at the bottom of a page does not fix that.

**What I changed or asked for.** The preference step frames the answer as what the
*user* is comfortable with, not what suits them; the standing line
"Educational tool, historical backtest, not financial advice" sits on every screen;
the allocation page allows a single fund and never withholds an option; and the
Responsible Rewards quiz explicitly teaches that accepting bigger swings carries **no
promise of a higher return**, which is the misconception most likely to sit behind such
a complaint.

**Verification.** Route-level app tests cover all eight routes and the standing note.
I walked the journey myself in the running app rather than relying on the tests.

**Files.** `src/app_views.py`, `src/app_logic.py`, `tests/test_app.py`.

---

## 11. Auditing the report against what the code actually does

**What I wanted.** To find every place where the written report claimed something the
artifacts do not support.

**Prompt.** "Phase 5A - audit the report against the final Project B implementation.
This is an audit-only phase. Do not edit, regenerate, rename, or delete any report
file... Do not rewrite the report in this phase." Followed by: "Phase 4D - remove the
final stale fund-count language."

**What the assistant produced.** An audit listing mismatches between the report text
and the implementation, including stale fund counts left over from an earlier shelf
design ("eleventh fund", "ten published funds") after the shelf had grown to 13.

**What was wrong, incomplete or risky.** Numbers that were true three phases ago and
are now false. This is the failure mode I trust least in AI-assisted writing: the prose
stays fluent while the underlying number moves, and nothing complains. I deliberately
split audit from edit so the assistant could not "fix" a discrepancy by quietly
changing the wording and telling me it was always right.

**What I changed or asked for.** I ran the audit as read-only first, read the findings
myself, and only then authorised a narrowly scoped correction pass with the permitted
files listed explicitly. Two FinVADER CSVs were regenerated in that pass, and I
required proof of numeric equality before and after.

**Verification.** The nine locked artifacts were hashed before and after every
subsequent phase and confirmed byte-identical each time; those hashes are now asserted
in `tests/test_app_briefing_rewards.py`. The report itself I rewrote by hand.

**Files.** `report/` (my own writing), `results/data/sector_sentiment_index_finvader.csv`,
`results/tables/finvader_fusion_comparison.csv`.

---

## 12. Finalisation

**What I wanted.** To close the project out: an AI workflow pack that is honest rather
than flattering, a last pass over the hand-in requirements, and a clear list of what
is still mine to finish.

**Prompt.** *Condensed summary of the finalisation stage; not a verbatim transcript.*
"Build the AI Workflow and Transparency pack from work that actually happened. Replace
the placeholder CLAUDE.md and AGENTS.md with the standing rules I have been repeating
all project. Write a curated prompt log that prioritises entries showing critical
evaluation over routine success, and a candid AI notes draft. Delete the provided
template so it is not submitted as my own. Verify, then report what still needs my
personal review - do not fix unrelated hand-in failures in this phase."

**What the assistant produced.** `CLAUDE.md` (98 lines), `AGENTS.md` (60 lines),
`ai/PROMPT_LOG.md` and `ai/AI_NOTES.md`, with `ai/prompt_log_template.md` removed and
`ai/README.md` kept.

**What was wrong, incomplete or risky.** Two risks specific to writing a log at the
end. First, the temptation to present the standing rules as though they had been
written down from day one - they were not; they accumulated prompt by prompt as I saw
which mistakes recurred, and `CLAUDE.md` now says so in its opening lines. Second, the
temptation to reconstruct early prompts and present them as quotes. Four bare
filenames in the first draft also did not resolve to real paths until I checked them.

**What I changed or asked for.** Reconstructed prompts are labelled as
reconstructions, and the log states plainly that it was curated near the end rather
than kept continuously. I required the pack to be scanned for leaked headline text,
keys and personal information rather than assumed clean, and I left the two remaining
hand-in failures alone because neither is an AI-workflow item.

**Verification.** All 34 file paths referenced across the pack resolve to files that
exist. A scan found zero private headlines, zero private candidate summaries, and no
key, password, email or zID in the pack. `scripts/check_handin.py` reports 19 checks
passed with the agent-file failure now cleared; the full suite still passes at 1,671
tests, confirming the pack changed no behaviour.

**Files.** `CLAUDE.md`, `AGENTS.md`, `ai/PROMPT_LOG.md`, `ai/AI_NOTES.md`.

---

## What I take from these twelve entries

The mechanical checks were never the hard part. Claude Code passed its own gates every
time; what it could not do was notice that 72 events passing every gate were mostly
about the wrong companies, that a claimable button measures nothing, or that "better
lexicon" was a claim I had no data to make. Those were caught by asking a second tool
to audit the first, and by insisting on evidence in an artifact rather than a
confident sentence in a reply.
