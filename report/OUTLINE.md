# Report outline (Part B)

A map of the report as actually written, not a template. The editable source is
`report/report.docx`; the submitted file is `report/report.pdf`, exported from Word
once all fields are updated. Structure below reflects `report.docx` as of 14 August
2026.

Brief limit: max 10 pages of written narrative (about 5,000 words), excluding the
appendix and references. Exhibits may live in an appendix.

## Structure and length

| Section | Narrative words |
|---|---:|
| 1. Product Scope and Fund Design | 686 |
| 2. Out-of-Sample Fund Evidence | 537 |
| 3. Sector Sentiment and Portfolio Fusion | 456 |
| 4. Implemented Innovations | 892 |
| 5. App Implementation and Investor Journey | 295 |
| 6. Critical Reflection and Recommendations | 1,120 |
| **Narrative total (Sections 1-6)** | **3,986** |

Body captions add 415 words; the appendix adds 570. Whole document ≈ 5,767 words.
The narrative sits comfortably inside the limit.

### 1. Product Scope and Fund Design
- 1.1 Product purpose and users - Lightrade's problem is comprehension, not data
  supply; the guided path for everyday investors and the Advanced Fund Explorer for
  experienced ones.
- 1.2 Thirteen-fund product shelf - 4 Combined, 4 Equity, 4 Crypto, plus 1
  sentiment-tilted Equity fund; why each asset family and each of the four methods
  answers a different question.
- 1.3 Walk-forward backtest - 252 observations before each monthly rebalance for
  Equity and Combined, the timing rule that blocks future data, and the same rule
  applied to the sentiment signal.

### 2. Out-of-Sample Fund Evidence
- 2.1 Risk, return, and drawdown - Table 1 read against Figures A1 and A10; asset
  family drives the risk range more than the allocation method; Crypto Minimum
  Variance is the best ex-post result in sample and Combined Maximum Sharpe has the
  highest Combined return with higher volatility. Closes on why this supports
  comparison but not personalised recommendation.
- 2.2 Holdings, concentration, and implementation - Figure A4: two funds with similar
  headline metrics can hold completely different things.

### 3. Sector Sentiment and Portfolio Fusion
- 3.1 Standalone VADER index - 146,830 cleaned, aligned headlines; the
  one-observed-trading-day lag and its weekend behaviour.
- 3.2 Fusion result and finance-language robustness - Table 2 and Figure A7 report the
  **negative** result: annualised return 9.91% → 9.12%, Sharpe 0.723 → 0.672.
  FinVADER cuts the exact-zero share from 48.85% to 16.86%, which is coverage rather
  than demonstrated accuracy.

### 4. Implemented Innovations
- 4.1 Fund-to-mood connection - every fund's relationship to the mood signal, and the
  mood-state comparison with its stationary-bootstrap interval; differences are
  described, not claimed as predictive.
- 4.2 Market Mood Briefing (Figure 1) - a historical mood date paired with one to
  three screened events, source links and the prototype disclosure; the narrower
  event set is explained by what the original candidate pool failed.
- 4.3 Responsible Rewards (Figure 2) - the two-gate 20-point checkpoint; no profit
  contests, deposit bonuses or trade-frequency targets, and no reward for choosing
  more risk.

### 5. App Implementation and Investor Journey
Eight routes as four primary stages plus four secondary destinations; the guided
screener narrows the shelf without naming a single "best" fund; the deployed app
reads precomputed CSV artifacts and never re-runs optimisation or sentiment scoring.

### 6. Critical Reflection and Recommendations
- 6.1 What worked and what did not.
- 6.2 Guided screening, user loss, and complaint risk - the central design problem:
  guidance can read as advice even without the word, and a footer disclaimer does not
  resolve it.
- 6.3 Recommendation 1 - transaction costs and turnover controls, reporting gross and
  net.
- 6.4 Recommendation 2 - validate and govern sentiment content through stratified
  sampling and at least two reviewers.
- 6.5 Recommendation 3 - advice-risk and complaint governance: neutral ordering, no
  preselected fund, explicit matching rules.
- 6.6 Conclusion.

### Back matter
AI Use Statement · References List (6 entries) · Appendix A. Supporting Exhibits ·
Appendix B. App Screens.

## Exhibit inventory

**Body:** Table 1 (13 funds × return, volatility, Sharpe, max drawdown), Table 2
(5 metrics, base vs sentiment fund, change), Figure 1 (Market Mood Briefing),
Figure 2 (Responsible Rewards).

**Appendix A:** A1 risk-return map · A2 growth of one dollar · A3 drawdowns ·
A4 latest target allocations · A5 equity/crypto weights over 36 rebalances ·
A6 VADER sector index · A7 base vs tilted fund · A8 tilt-strength sensitivity ·
A9 VADER vs FinVADER · A10 realised Sharpe ratios.

**Appendix B:** B1 Start Here · B2 Choose a Fund · B3 Build My Plan with one fund ·
B4 Market Mood.

### Required exhibits from PROJECT_BRIEF.md Section 5

| Required | Where |
|---|---|
| Performance-metrics table across funds and methods | Table 1 |
| Growth-of-$1 figure | Figure A2 |
| Drawdown figure | Figure A3 |
| Portfolio weights over time | Figure A5 |
| Sharpe or return-vs-risk barplot | Figures A10 and A1 |
| Sentiment-index time series | Figure A6 |
| Fusion before-vs-after, table and figure | Table 2 and Figure A7 |

All seven are present.

## Before exporting the PDF

- Every figure and table must be referenced and interpreted in the text - captions
  already carry units and sample periods, so check the in-text call-outs.
- Accept or reject tracked changes; remove resolved comments.
- Update all fields: table of contents, captions, cross-references, bibliography.
- Run Word's Accessibility Checker.
- Export to `report/report.pdf` from Word after fields are updated, then commit it.
