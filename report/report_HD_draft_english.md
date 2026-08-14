# Lightrade: Explainable Systematic Funds, Market Mood, and Responsible Investor Learning

FINS3645 | z5495180 | HD-aligned editable draft | 12 August 2026

## Executive Summary

Lightrade is an educational investment-product prototype for two related audiences: everyday investors who need a guided starting point, and more experienced investors who want to inspect methods, holdings, and evidence directly. It converts structured price data and unstructured news headlines into 13 systematic funds, a sector-level market-mood index, and an eight-route Streamlit app. The product does not execute trades or promise a return. Its purpose is to help a user compare historically observed risk-return trade-offs, understand what each fund holds, and form an illustrative one-to-five-fund plan that the user can explain.

All fund results come from walk-forward out-of-sample backtests. Equity and combined funds use 252 prior observations and begin live evaluation on 4 January 2021; crypto funds use 365 observations and begin on 1 January 2021. Portfolios rebalance monthly using information strictly available before each rebalance. The shelf crosses three asset families with Equal Weight, Minimum Variance, Risk Parity, and Maximum Sharpe, then adds Equity Risk Parity + Sentiment. This breadth matters because it reveals that a method's label is not a promise. Crypto Minimum Variance records the highest realised annualised return (69.8%) and Sharpe ratio (1.075), but also a 72.8% maximum drawdown. Combined Risk Parity produces the strongest realised Sharpe ratio within the combined family (0.888). Maximum Sharpe does not deliver the highest realised Sharpe ratio in any family, illustrating estimation error in expected returns.

The VADER sector index scores 146,830 aligned headlines and lags all trading use by one observed equity day. The published 25% sentiment tilt reduces Equity Risk Parity's Sharpe ratio from 0.723 to 0.672 and more than doubles average turnover. FinVADER reduces the exact-zero rate from 48.85% to 16.86%, but without human-labelled headlines this is evidence of broader lexical coverage, not greater accuracy. A second extension links every fund to market mood according to what the data supports: sentiment directly sets one fund's weights, describes the equity exposure of eight funds, and has no supported holding-level connection to four crypto-only funds. Historical fund returns are generally lower in high-mood than low-mood states, but every stationary-bootstrap interval includes zero. The result is descriptive and cannot support a trading forecast.

The strongest product innovations use news data outside a conventional chart. Market Mood Briefing turns 17 quality-screened historical events across 11 available mood dates into 34-53 second written and browser-narrated briefings with source links and matched-day price moves. Responsible Rewards awards verified learning checkpoints rather than profit, trading, or risk-taking. Each 20-point checkpoint requires both an observed in-app action and a correct knowledge-check answer; only a perfect 100 points unlocks the illustrative 10% future subscription-fee discount. Both are working prototypes with explicit boundaries: briefing summaries are AI-generated and not human verified, while quiz progress exists only within the browser session and cannot prove durable learning.

The critical product risk is that a guided screener can influence decisions even when it is labelled educational. A user who selects “I can accept bigger ups and downs,” receives three historically aligned funds, invests, loses money, and then alleges reliance has a credible complaint about interface influence. Disclaimers alone do not remove that risk. A production version therefore needs auditable preference-to-fund logic, versioned evidence, a formal complaint pathway, suitability and legal review, and stronger separation between education and personalised advice. Three priorities follow: incorporate trading costs and turnover control; validate and govern sentiment content with human labels and review; and introduce advice-risk controls and complaint governance before any real-money launch.

## 1. Product Scope and Fund Design

### 1.1 Product purpose and users

Lightrade addresses an interpretation problem rather than an information shortage. Retail investors can already see rankings and charts, but a high historical return can conceal an intolerable loss path, while a technical label such as “Minimum Variance” can sound safer than it is. The platform therefore organises evidence around four questions: What level of ups and downs can I tolerate? Which historical fund profiles are close to that preference? What assets would I actually hold? What can the news evidence explain, and what can it not predict?

The primary journey uses plain language and progressive disclosure for everyday investors. More experienced users can open the Advanced Fund Explorer, inspect exact metrics and holdings, compare optimisation methods, and review methodology. Serving both groups is a product-design decision, not itself the main innovation. The innovative contribution lies in connecting fund exposure, historical mood states, short evidence briefings, and learning-based incentives without presenting news tone as a forecast.

### 1.2 Thirteen-fund product shelf

The investable range contains four combined funds, four equity funds, four crypto funds, and one sentiment-tilted equity fund. Each base family uses Equal Weight, Minimum Variance, Risk Parity, and Maximum Sharpe. Equity funds allocate across 50 large US companies in ten sectors; crypto funds allocate across ten cryptocurrencies on a seven-day calendar; combined funds use all 60 assets on the equity calendar. Equity Risk Parity + Sentiment applies a lagged sector signal to the base risk-parity weights. FinVADER remains a research scenario and is not an additional investable fund.

The three families serve different economic questions. Equity isolates conventional share-market exposure. Crypto shows the consequences of a high-volatility asset class. Combined funds test whether the return contribution of crypto can be obtained with a smaller crypto sleeve. The four methods then change how each opportunity set is allocated. This separation allows the user to distinguish the effect of choosing an asset family from the effect of choosing an optimisation rule.

Equal Weight provides a transparent reference that does not estimate expected returns or covariances. Minimum Variance selects the long-only portfolio with the lowest estimated variance, subject to weights summing to one and asset caps. Risk Parity seeks more balanced contributions to portfolio risk, generally reducing the weights of highly volatile assets. Maximum Sharpe estimates both expected returns and covariance to seek the highest in-window expected excess return per unit of risk. It is appealing to a return-seeking investor, but is also the most sensitive to noisy mean estimates. Consequently, a Maximum Sharpe label describes the optimisation objective inside each historical window; it does not guarantee the highest realised Sharpe ratio.

### 1.3 Walk-forward backtest

Equity and combined funds estimate their parameters from 252 observations strictly before each monthly rebalance and are evaluated from 4 January 2021 to 29 December 2023. Crypto funds use 365 prior observations and are evaluated from 1 January 2021 to 31 December 2023. All funds have 36 target rebalances. Weights drift with realised returns between rebalances, which avoids the unrealistic assumption of free daily restoration to target.

This timing rule prevents future data from shaping an earlier decision. The same principle applies to sentiment: trading-day t can use only the previous observed equity day's index or earlier. Automated checks report zero same-day sentiment leaks. Equity and combined results use 252 periods per year, while crypto uses 365. Annualised return is geometric; volatility is the sample standard deviation scaled by the relevant calendar; the Sharpe ratio uses a zero risk-free rate; and maximum drawdown is the largest decline from a running high-water mark that includes the initial dollar. Transaction costs are zero, so turnover is reported as a limitation rather than silently ignored.

## 2. Out-of-Sample Fund Evidence

### 2.1 Risk, return, and drawdown

[TABLE_PERFORMANCE]

Table 1, Figure A1, and Figure A10 show that asset family explains more of the absolute risk range than method. Crypto funds occupy a separate high-return, high-volatility region, while equity and combined funds cluster more closely. Figure A2 must be interpreted with Figure A3: cumulative wealth shows the destination, while drawdown shows the loss path an investor had to withstand.

Crypto Minimum Variance is the strongest ex post result in the sample: annualised return is 69.8%, volatility 76.9%, Sharpe ratio 1.075, and maximum drawdown 72.8%. The result does not make the fund “safe.” Minimum variance is relative to the crypto opportunity set, and losing almost three quarters from a peak remains severe. Crypto Equal Weight and Risk Parity also exceed 40% annualised return, but drawdowns reach 81.6% and 79.9%. Crypto Maximum Sharpe performs worst within its family on realised return and Sharpe despite average turnover of 26.4%. The outcome demonstrates the instability of expected-return estimates rather than a coding failure.

Within the combined family, Combined Maximum Sharpe records the highest return at 17.7%, but volatility is 22.3%, realised Sharpe is 0.842, and average turnover is 25.9%. Combined Risk Parity returns 14.0% with 16.2% volatility, a 0.888 Sharpe ratio, and a 19.5% drawdown. It therefore provides the strongest risk-adjusted combined result with far lower turnover (3.8%). Combined Minimum Variance reduces volatility to 12.5% and drawdown to 15.8%, but return falls to 5.9%. The equity family again favours simplicity: Equity Equal Weight has the highest equity Sharpe (0.819), whereas Equity Maximum Sharpe reaches only 0.667 and turns over 25.0% per rebalance on average.

These results justify preference-based comparison, but not personalised recommendation. A cautious user may value the lower observed volatility of Minimum Variance; a return-seeking user may wish to inspect Maximum Sharpe or crypto; and another user may prefer Combined Risk Parity's balance. Each choice still depends on whether the historical loss path is acceptable and whether the estimates remain relevant in a new market regime.

### 2.2 Holdings, concentration, and implementation

Figure A4 shows that two funds with similar headline metrics can hold very different portfolios. Equal Weight retains every eligible asset: 2% per equity, 10% per cryptocurrency, and approximately 1.67% per asset in the combined family. Minimum Variance is more concentrated because several assets reach their caps. Risk Parity remains broad but leans toward lower-volatility holdings. Figure A5 shows that the crypto share of combined Minimum Variance, Risk Parity, and Maximum Sharpe changes over time, whereas Combined Equal Weight retains a one-sixth target crypto share.

Look-through exposure is therefore more useful than fund count alone. A one-fund plan can be diversified across many underlying assets, while several Lightrade funds can duplicate the same sectors. The allocation tool accepts one to five funds, assigns 100% to a single selected fund, and requires multi-fund weights to sum to 100%. It then aggregates the underlying sector and crypto weights. This design lets the investor see where the illustrative money sits instead of assuming that additional fund names automatically improve diversification.

Turnover is the clearest implementation warning. Combined and Equity Minimum Variance average about 12.2% turnover per rebalance, while the corresponding Maximum Sharpe funds are near 25%. Crypto Maximum Sharpe averages 26.4% and reaches 71.6% at one rebalance. Zero-cost results favour these methods. Spreads, fees, market impact, taxes, and execution delay could materially reduce deployable performance, especially in crypto.

## 3. Sector Sentiment and Portfolio Fusion

### 3.1 Standalone VADER index

The sector index applies VADER to 146,830 cleaned headlines aligned to equity trading dates. VADER combines a lexicon with rules for negation, intensity, punctuation, and capitalisation (Hutto and Gilbert, 2014). Headline scores are averaged within ticker-day, then equally across the five tickers in each sector. A ticker-day without a headline receives zero; 37,962 of 50,300 ticker-days have news, a coverage rate of 75.5%. Neutral filling prevents heavily covered companies from dominating, but also means zero may represent neutral words, missing lexicon coverage, no news, or offsetting headlines.

The signal is shifted by one observed equity trading day. Weekend headlines align to the next trading day and first become usable on the following trading day. This produces 10,060 sector-date rows with no duplicates, lag mismatch, or same-day leak. Figure A6 presents daily scores and a 20-day mean. The smoother line is easier to interpret, but it is still a measure of headline tone rather than a causal explanation or a return forecast.

### 3.2 Fusion result and finance-language robustness

At each rebalance, the published fusion multiplies Equity Risk Parity's base weights by a 20-day lagged sector rank with a fixed tilt strength of 0.25, then clips and renormalises the result. The specification affects equities only and was not reselected after observing performance.

[TABLE_FUSION]

Table 2 and Figure A7 show a negative result. Annualised return falls from 9.91% to 9.12%, Sharpe falls from 0.723 to 0.672, and average turnover rises from 3.18% to 6.81%. Figure A8 shows monotonic deterioration as the tested tilt rises from 0 to 0.50. The result does not prove that news contains no information. It shows that this fixed sector-level reweighting rule fails to translate the information into improved risk-adjusted performance during 2021-2023.

FinVADER adds the SentiBigNomics and Henry finance lexicons to VADER (Koráb, 2023). It lowers the exact-zero share from 48.85% to 16.86%; 80.17% of scores change and 7,752 of the 73,994 headlines scored non-zero by both models switch sign. Figure A9 demonstrates material model disagreement. However, no human-labelled positive, neutral, and negative targets are available. The lower zero share indicates broader coverage, not verified accuracy. Applying the unchanged fusion rule produces a FinVADER Sharpe of 0.685, above the VADER fusion but still below the 0.723 base, while turnover rises further to 7.68%.

## 4. Implemented Innovations

### 4.1 Fund-to-mood connection

The first innovation makes the relationship between sentiment and every fund explicit. One fund, Equity Risk Parity + Sentiment, has a direct connection because the lagged index changes its weights. Eight equity or combined funds have an exposure connection: sentiment does not set their weights, but the app identifies what share of current holdings lies in sectors covered by the news index. Four crypto-only funds are labelled “no supported link” because the dataset contains no crypto news. This three-class design is more informative than forcing an unsupported sentiment score onto every product.

The platform also compares each fund's returns across low, middle, and high market-mood states. Mood thresholds use expanding prior-only one-third and two-third quantiles after a 120-observation warm-up, so the current date cannot classify itself using future information. For all 13 funds, annualised return in high-mood observations is lower than in low-mood observations. Yet Newey-West uncertainty estimates and 10,000-replication stationary-bootstrap intervals all include zero. For example, Combined Risk Parity's high-minus-low annualised difference is -50.2 percentage points, with a bootstrap interval from -123.7 to +16.0 points. The honest conclusion is that the sample displays a negative historical contrast, but does not establish a stable predictive relationship.

### 4.2 Market Mood Briefing

Market Mood Briefing converts an abstract index into a short historical explanation that can be read or heard while commuting. A date selector covers 12 established mood dates. Eleven dates provide a briefing and one, 7 December 2021, is visibly unavailable because no event passed the quality screen. The published prototype contains 17 events, capped at one to three per date. Each card shows the ticker, sector, AI-written summary, publication date, source link, and matched-day share-price move. A transcript takes approximately 34-53 seconds, and the browser's Speech Synthesis API provides Play, Pause, and Replay without an external service or stored audio file. Figure 1 shows the implemented briefing.

[FIGURE_BRIEFING]

The filtering decision is part of the evidence. A larger candidate pool was reduced because ambiguous, mismatched, unverifiable, or predictive items were unsuitable for publication. Quantity was sacrificed for traceability. The page still states that the summaries are an “AI-generated historical prototype - not human verified,” instructs the user to open the source, and warns that an event and price move occurring together do not establish causation. These disclosures are essential because a concise story can sound more certain than the underlying headline evidence.

### 4.3 Responsible Rewards

Responsible Rewards tests whether engagement can be increased without paying users for speculation. Five checkpoints are worth 20 points each: complete the risk-preference step, compare at least two funds, reach a valid plan's look-through exposure, open an available Market Mood Briefing, and visit the Market Mood learning page. A checkpoint pays only when the app observes the relevant action and the user answers a related multiple-choice question correctly. The questions test drawdown, overlapping holdings, correlation versus causation, the meaning of positive-versus-low mood, and the fact that greater volatility does not guarantee return. Completing only the activity or only the quiz earns zero points.

The reward bands are deliberately demanding: 0-39 points gives 0%, 40-79 gives 3%, 80-99 gives 6%, and only 100 gives an illustrative 10% discount on a future subscription fee. The benefit is never cash and never reduces the price of buying an investment. Incorrect answers receive plain-language feedback and can be retried. Figure 2 shows the working session-based prototype with separate activity and knowledge gates.

[FIGURE_REWARDS]

This design deliberately rejects profit contests, deposit bonuses, trade-frequency targets, and rewards for selecting higher risk. Those mechanisms could encourage harmful behaviour and create a conflict between investor welfare and platform engagement. The current prototype is not a commercial offer: state resets with the browser session and the discount is illustrative. Multiple-choice answers also have a one-in-three guessing probability and retries are unlimited. The feature therefore verifies observed actions plus selected answers, not genuine understanding or long-term behaviour. Its value lies in demonstrating a more responsible direction for customer retention and a testable hypothesis for later user research.

## 5. App Implementation and Investor Journey

Lightrade presents eight routes through four primary stages and four secondary destinations. Start Here explains the evidence period and risk-return trade-off (Figure B1). Choose a Fund applies a guided screener and compares the 13 funds (Figure B2). Build My Plan accepts one to five funds and presents look-through exposure (Figure B3). Learn contains Market Mood, the fund-to-sentiment connection, and Market Mood Briefing; Figure B4 shows the Market Mood view. Fund Details, Advanced Fund Explorer, Responsible Rewards, and How It Works provide deeper evidence or prototype features.

The guided screener does not output a single “best” product. Preference options narrow the shelf to historically closer profiles and explain why each fund appears. A user can then open a fact sheet containing growth of one dollar, drawdown, annualised return, volatility, Sharpe, and current holdings. Plain-language content appears before formulas and diagnostics. This progressive disclosure reduces cognitive load without hiding the research assumptions from an experienced user.

The app reads precomputed CSV artifacts and does not rerun optimisation or sentiment scoring during interaction. Validation rejects duplicate keys, non-finite or negative weights, mismatched fund sets, allocation sums outside a 1e-8 tolerance, incorrect sentiment dates, and research scenarios entering the investable shelf. A stable design system maps methods, asset families, and sectors to consistent visual encodings. The final implementation includes 72 focused tests for Briefing and the two-gate Rewards challenge; these verify wrong-answer, missing-activity, duplicate-award, reset, reward-band, and route behaviour. These controls support prototype reliability, but a production claim would still require deployment testing on the public repository, accessibility review, monitoring, and formal security and privacy work.

## 6. Critical Reflection and Recommendations

### 6.1 What worked and what did not

The fund engine succeeds in producing distinct, interpretable profiles under a leakage-safe walk-forward design. The expanded Maximum Sharpe shelf serves experienced users but also reveals that theoretical optimisation objectives can fail out of sample. The sentiment fusion is technically valid yet economically unsuccessful. FinVADER changes coverage substantially but does not reverse the portfolio conclusion. Reporting these negative results is more credible than selecting a parameter after seeing the final sample.

The product innovations improve the connection between evidence and experience. Fund-to-mood classifications prevent the app from pretending crypto has news coverage it does not possess. Briefing translates an index into traceable historical events. Rewards directs engagement toward learning rather than return chasing. Their limitations are equally important: mood-state intervals are wide, briefing content is not human verified, speech depends on the user's browser, and reward behaviour has not been tested outside a session.

### 6.2 Guided screening, user loss, and complaint risk

The most serious design tension is that guidance can function as advice even when the platform avoids the word “recommendation.” Consider a user who selects “I can accept bigger ups and downs.” The app presents three funds whose historical profiles are close to that preference and explains why they appear. The user invests in one, suffers a loss, and later states: “I chose this fund because your platform showed it to me. If I had followed my own idea, I might have made money.” From the user's perspective, the shortlist caused action.

A footer saying “not financial advice” does not fully answer this complaint. The ranking, order, colour, default selections, and phrase “why you are seeing these funds” can create a behavioural nudge. The app lacks income, liabilities, investment horizon, liquidity needs, existing holdings, tax position, knowledge, and capacity for loss, so it cannot establish personal suitability. Historical similarity to one selected preference is not equivalent to a recommendation appropriate for the person's whole circumstances. Loss also does not by itself prove the method was defective; risky investments can lose even when their historical description was accurate. Both points must be handled without dismissing the customer.

A responsible response would acknowledge the complaint, preserve the exact app version and outputs shown, and review whether the preference was mapped correctly, whether evidence dates and risk disclosures were visible, and whether any wording implied certainty. The platform should explain the historical and non-predictive basis of the shortlist, but should not blame the user or claim that a disclaimer ends the matter. A formal escalation pathway should investigate design error, misleading presentation, technical failure, and vulnerable-customer concerns. If the interface is found to overstate personalisation, the feature should be changed before further use.

This risk cannot be eliminated while retaining a guided screener; it can only be governed. Before real-money use, Lightrade would need jurisdiction-specific legal review of whether the interaction constitutes general or personal financial advice, an appropriateness or suitability framework, versioned recommendation logic, records of user inputs and displayed evidence, conflict disclosure, complaint timeframes, and human escalation. The prototype therefore demonstrates a useful direction for education, not readiness to advise or transact.

### 6.3 Recommendation 1: incorporate costs and turnover controls

The backtest should deduct asset-specific transaction costs at every rebalance and show gross and net results. Equity and crypto require different spread, fee, liquidity, and market-impact assumptions. Minimum Variance and Maximum Sharpe should be retested with a turnover penalty or no-trade band. This recommendation directly tests whether apparent portfolio benefits survive implementation rather than treating trading as free.

### 6.4 Recommendation 2: validate and govern sentiment content

A stratified sample of headlines should be independently labelled by at least two reviewers across sectors, dates, and VADER score ranges. Agreement, confusion matrices, precision, recall, and class-specific errors can then compare VADER and FinVADER. Briefing summaries should pass human source-faithfulness review before publication, record reviewer identity and date, and be withdrawn when the source is unavailable. A later adaptive sentiment rule may be tested only inside a nested walk-forward design with costs and a final unseen evaluation period.

### 6.5 Recommendation 3: build advice-risk and complaint governance

The next product version should separate screening from advice through neutral ordering, no preselected fund, clear explanation of every matching rule, and an explicit confirmation that historical matching does not assess the user's full circumstances. It should record the app version, user inputs, shortlist, disclosures, and source data shown. A complaint policy must define acknowledgement, investigation, escalation, remediation, and model-change thresholds. Legal and compliance review should occur before subscription, account opening, or real-money execution is introduced.

### 6.6 Conclusion

Lightrade demonstrates an end-to-end investment product rather than a single optimiser. Thirteen funds make risk-return and estimation trade-offs visible; the sentiment study shows that more language coverage does not guarantee a better portfolio; and the app connects mood evidence to each fund without inventing unsupported crypto sentiment. Market Mood Briefing and Responsible Rewards extend the platform from a dashboard into an explainable learning experience. The evidence also sets clear limits. Historical screening can influence users, AI summaries require human governance, and zero-cost backtests are not investable performance. The product is a strong research prototype, but responsible commercialisation depends on costs, validated content, and advice-risk governance rather than additional interface complexity.

## References

FINS3645 Teaching Team. 2026. “FinTech Project 2026: Financial Market Data Design & Analysis - Project Data Package.” UNSW Sydney dataset: equity prices, crypto prices, and news headlines.

Hutto, C. J., and E. Gilbert. 2014. “VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text.” Proceedings of the International AAAI Conference on Web and Social Media 8(1): 216-225. https://doi.org/10.1609/icwsm.v8i1.14550.

Koráb, P. 2023. FinVADER, version 1.0.4. GitHub repository and source distribution. https://github.com/PetrKorab/FinVADER.

Markowitz, H. 1952. “Portfolio Selection.” The Journal of Finance 7(1): 77-91. https://doi.org/10.1111/j.1540-6261.1952.tb01525.x.

Sharpe, W. F. 1966. “Mutual Fund Performance.” The Journal of Business 39(1): 119-138. https://doi.org/10.1086/294846.

## Appendix A. Supporting Exhibits

[FIGURE:fig01_fund_risk_return_map.png|Figure A1. Risk and return map for 13 out-of-sample funds. Each dot represents one fund: moving left means lower historical volatility and moving up means higher historical annualised return. Each asset-family panel uses its own scale, so distances should not be compared across panels. Equity and combined funds cover 4 January 2021-29 December 2023 using 252 periods; crypto covers 1 January 2021-31 December 2023 using 365. Source: own calculations.]

[FIGURE:fig02_growth_of_one_dollar.png|Figure A2. Growth of one dollar across 13 funds before transaction costs. The vertical scale is logarithmic. Sample and calendar conventions match Figure A1. Source: own calculations.]

[FIGURE:fig03_drawdowns.png|Figure A3. Fund drawdowns as percentage declines from the running high-water mark, including the initial dollar. Panels use independent vertical scales. Source: own calculations.]

[FIGURE:fig04_latest_fund_allocations.png|Figure A4. Latest target allocations by sector and asset class at each fund's December 2023 rebalance. Targets are not drifted live holdings. Source: own calculations.]

[FIGURE:fig05_combined_asset_class_exposure.png|Figure A5. Equity and crypto target weights across 36 monthly rebalances for combined funds, January 2021-December 2023. Source: own calculations.]

[FIGURE:fig06_sector_sentiment_index.png|Figure A6. VADER sector sentiment index, 2 January 2020-29 December 2023. Ticker-days without headlines are filled with zero and the figure includes daily and 20-day mean scores. Source: own calculations.]

[FIGURE:fig07_fusion_base_vs_sentiment.png|Figure A7. Base Equity Risk Parity versus the 25% sentiment-tilted fund, 4 January 2021-29 December 2023. Signal is lagged and transaction costs are zero. Source: own calculations.]

[FIGURE:fig08_fusion_sensitivity.png|Figure A8. Fusion sensitivity across tilt strengths from 0 to 0.50. The 0.25 specification is published; the remaining values are robustness checks rather than parameter selection. Source: own calculations.]

[FIGURE:fig09_vader_vs_finvader.png|Figure A9. VADER versus FinVADER coverage, score changes, sign disagreement, and unchanged-rule portfolio outcomes over 146,830 headlines. FinVADER is a research scenario. Source: own calculations.]

[FIGURE:fig10_sharpe_ratios.png|Figure A10. Realised out-of-sample Sharpe ratios across 13 funds. Risk-free rate and transaction costs are zero; cross-family sample dates and annualisation conventions differ as stated in Figure A1. Source: own calculations.]

## Appendix B. App Screens

[FIGURE_APP_OVERVIEW]

[FIGURE_APP_COMPARE]

[FIGURE_APP_ALLOCATE]

[FIGURE_APP_SENTIMENT]
