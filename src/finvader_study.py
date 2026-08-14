"""Sentiment-model robustness study: does the model choice change the conclusion?

This is a **research comparison, not a replacement**. Plain VADER stays the canonical
baseline, `results/data/sector_sentiment_index.csv` stays the published index, and the
published investable funds are untouched. Everything here is written to separately named
artifacts and is labelled as a research scenario wherever it surfaces.

The question
------------
The published index scores 48.85% of the aligned headlines exactly zero. Week 8 is
explicit about what that does and does not mean: a term absent from the lexicon
contributes nothing, which is *a coverage gap, not a finding that the term is neutral*.
FinVADER adds two finance word lists to the same VADER machinery, so it closes part of
that gap. The study asks one narrow question:

    does swapping the sentiment model change the portfolio conclusion?

What it deliberately cannot answer
----------------------------------
Whether FinVADER is *more accurate*. Accuracy needs labelled headlines, and this project
has none - the 146,830 headlines carry no human sentiment label. A lower zero rate means
more terms matched the lexicon. It is not evidence that the non-zero scores it now
produces are right. Any claim in the other direction would be unsupported by this data.

Design constraints held fixed on purpose
----------------------------------------
The FinVADER index is built with `src.sentiment`'s own functions, so the aggregation is
not merely "the same rules" but literally the same code: headline -> ticker-day mean ->
equal-weight across the sector's five tickers, no-news ticker-days neutral-filled,
coverage fields retained, one-observed-trading-day lag. The fusion scenario runs through
`src.fusion` at the declared `TILT_STRENGTH` of 0.25 and the declared 20-day signal
window, on the same Equity Risk Parity base, the same dates, and the same constraints.

Nothing is re-tuned after seeing the result. Picking a different tilt strength because
this model responds better to it would be selecting a parameter on the realised outcome,
which is the failure mode `src.fusion` already warns about.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import finvader_compat as fvc
from src import fusion, portfolios, sentiment

# The scenario is named so it can never be mistaken for a published investable fund.
RESEARCH_SCENARIO_FUND = "[Research] Equity Risk Parity + FinVADER Sentiment"
RESEARCH_SCENARIO_METHOD = "Risk Parity + FinVADER Sentiment (research scenario)"
PUBLISHED_BASE_FUND = "Equity Risk Parity"
PUBLISHED_FUSION_FUND = "Equity Risk Parity + Sentiment"

VADER_COLUMN = "vader_compound"
FINVADER_COLUMN = "finvader_compound"

# A score this small is non-zero but carries no usable tone. Reported because most of
# FinVADER's reduction in exact zeros lands here rather than on decisive sentiment, and
# a headline zero-rate comparison that hid this would overstate what the model added.
NEGLIGIBLE_SCORE = 0.05

NOT_INVESTABLE_NOTE = (
    # Deliberately free of any ordinal or count: the shelf can grow without turning
    # this published string into a false statement.
    "non-investable research scenario, not one of the published investable funds and "
    "not offered in the app's fund lineup"
)
ACCURACY_NOTE = (
    "a lower exact-zero rate means more terms matched the lexicon, which is improved "
    "coverage and NOT evidence of improved accuracy; this project has no labelled "
    "headlines, so neither model's accuracy can be established from this data"
)
TUNING_NOTE = (
    "the tilt strength stays at the declared 0.25 and the signal window at the declared 20 "
    "observed trading days; neither was re-chosen after seeing the FinVADER result"
)

COMPARISON_COLUMNS = [
    "metric", "published_base", "published_vader_fusion", "finvader_research_scenario",
    "finvader_minus_base", "finvader_minus_vader_fusion", "better_direction",
    "effect_vs_base", "effect_vs_vader_fusion",
]


# ---------------------------------------------------------------------------
# 1. Score the same headlines with both models
# ---------------------------------------------------------------------------

def score_both_models(
    headline_panel: pd.DataFrame,
    vader_analyser=None,
    finvader_analyser=None,
) -> pd.DataFrame:
    """Score every aligned headline with both models, raw text preserved.

    Distinct titles are scored once and mapped back onto every row. The same headline
    can be attached to several tickers, and both models are deterministic functions of
    the text alone, so this returns exactly what per-row scoring would return - the
    reference implementation uses the same shortcut for the same reason.

    The `title` string is never touched: no lowercasing, no punctuation stripping, no
    stop-word removal. Casing, "!", and negation are inputs to VADER's rules.
    """
    required = {"trading_date", "ticker", "sector", "title"}
    missing = required - set(headline_panel.columns)
    if missing:
        raise ValueError(f"headline panel is missing required column(s): {sorted(missing)}")
    if headline_panel["title"].isna().any():
        raise ValueError("headline panel contains a missing title; cannot score it")

    vader = vader_analyser or sentiment.load_vader_analyser()
    finvader = finvader_analyser or fvc.build_finvader_analyser()

    titles = headline_panel["title"].astype(str)
    distinct = pd.Index(pd.unique(titles), name="title")
    lookup = pd.DataFrame({
        VADER_COLUMN: [vader.polarity_scores(t)["compound"] for t in distinct],
        FINVADER_COLUMN: [finvader.polarity_scores(t)["compound"] for t in distinct],
    }, index=distinct)

    scored = headline_panel.copy()
    scored[VADER_COLUMN] = titles.map(lookup[VADER_COLUMN]).to_numpy()
    scored[FINVADER_COLUMN] = titles.map(lookup[FINVADER_COLUMN]).to_numpy()

    for column in (VADER_COLUMN, FINVADER_COLUMN):
        values = scored[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains a non-finite score")
        low, high = sentiment.SENTIMENT_BOUNDS
        if values.size and (values.min() < low or values.max() > high):
            raise ValueError(
                f"{column} escaped [{low}, {high}]: [{values.min()!r}, {values.max()!r}]"
            )
    return scored.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Model comparison
# ---------------------------------------------------------------------------

def model_comparison(scored: pd.DataFrame) -> dict:
    """Compare the two score columns over the aligned headline rows.

    Unless a key says otherwise, rates are over the aligned ROWS, matching the published
    baseline's own `headlines_scored_exactly_zero_pct`, so the VADER figures here
    reconcile exactly with `results/tables/sentiment_diagnostics.csv`.

    Sign flips are counted only where BOTH models returned a non-zero score, because a
    flip is undefined when one side is zero. That count is then reported against two
    different denominators, because they answer different questions and quoting one
    with the other's wording overstates or understates the disagreement:

      * `sign_flips_both_nonzero_pct_of_all_rows` - share of ALL aligned headlines;
      * `sign_flips_pct_of_both_nonzero`          - share of the both-non-zero SUBSET.

    Every key carrying a narrower denominator names it, so no caller has to infer it.
    """
    vader = scored[VADER_COLUMN].to_numpy(dtype=float)
    finvader = scored[FINVADER_COLUMN].to_numpy(dtype=float)
    rows = len(scored)
    if rows == 0:
        raise ValueError("no scored headlines to compare")

    vader_zero = vader == 0.0
    finvader_zero = finvader == 0.0
    both_nonzero = ~vader_zero & ~finvader_zero
    changed = vader != finvader
    difference = finvader - vader

    # np.corrcoef is undefined if either series is constant; guard rather than emit nan.
    if vader.std() == 0.0 or finvader.std() == 0.0:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(vader, finvader)[0, 1])

    # Where the newly non-zero scores actually landed. Most of them are near-neutral,
    # so the drop in the exact-zero rate overstates how much usable tone was added.
    newly_nonzero = vader_zero & ~finvader_zero
    new_scores = np.abs(finvader[newly_nonzero])
    negligible = new_scores < NEGLIGIBLE_SCORE
    # A flip is only defined where both models committed to a direction.
    sign_flips = both_nonzero & (np.sign(vader) != np.sign(finvader))

    return {
        "aligned_headline_rows": rows,
        "distinct_titles": int(scored["title"].nunique()),
        "vader_exact_zero": int(vader_zero.sum()),
        "vader_exact_zero_pct": round(100.0 * vader_zero.mean(), 4),
        "finvader_exact_zero": int(finvader_zero.sum()),
        "finvader_exact_zero_pct": round(100.0 * finvader_zero.mean(), 4),
        "exact_zero_reduction_pct_points": round(
            100.0 * (vader_zero.mean() - finvader_zero.mean()), 4
        ),
        "vader_mean_compound": float(vader.mean()),
        "finvader_mean_compound": float(finvader.mean()),
        "vader_median_compound": float(np.median(vader)),
        "finvader_median_compound": float(np.median(finvader)),
        "vader_std_compound": float(vader.std(ddof=1)),
        "finvader_std_compound": float(finvader.std(ddof=1)),
        "pearson_correlation": correlation,
        "scores_changed": int(changed.sum()),
        "scores_changed_pct": round(100.0 * changed.mean(), 4),
        "mean_absolute_score_difference": float(np.abs(difference).mean()),
        "max_absolute_score_difference": float(np.abs(difference).max()),
        "mean_signed_score_difference": float(difference.mean()),
        "vader_zero_finvader_nonzero": int((vader_zero & ~finvader_zero).sum()),
        "vader_zero_finvader_nonzero_pct": round(
            100.0 * (vader_zero & ~finvader_zero).mean(), 4
        ),
        "vader_nonzero_finvader_zero": int((~vader_zero & finvader_zero).sum()),
        "vader_nonzero_finvader_zero_pct": round(
            100.0 * (~vader_zero & finvader_zero).mean(), 4
        ),
        "negligible_score_threshold": NEGLIGIBLE_SCORE,
        "new_nonzero_below_negligible": int(negligible.sum()),
        "new_nonzero_below_negligible_pct": (
            round(100.0 * negligible.mean(), 4) if new_scores.size else float("nan")
        ),
        "new_nonzero_median_absolute_score": (
            float(np.median(new_scores)) if new_scores.size else float("nan")
        ),
        "both_nonzero_rows": int(both_nonzero.sum()),
        "sign_flips_both_nonzero": int(sign_flips.sum()),
        # Same numerator, two denominators. Both are published so neither can be
        # quoted with the other's wording.
        "sign_flips_both_nonzero_pct_of_all_rows": round(100.0 * sign_flips.mean(), 4),
        "sign_flips_pct_of_both_nonzero": (
            round(100.0 * sign_flips.sum() / both_nonzero.sum(), 4)
            if both_nonzero.sum() else float("nan")
        ),
        "accuracy_note": ACCURACY_NOTE,
    }


def classroom_headline_check(vader_analyser=None, finvader_analyser=None) -> pd.DataFrame:
    """Score the six reference headlines with both models, for the evidence trail."""
    vader = vader_analyser or sentiment.load_vader_analyser()
    finvader = finvader_analyser or fvc.build_finvader_analyser()
    rows = [{
        "headline": headline,
        "vader_compound": vader.polarity_scores(headline)["compound"],
        "finvader_compound": finvader.polarity_scores(headline)["compound"],
    } for headline in fvc.CLASSROOM_HEADLINES]
    frame = pd.DataFrame(rows)
    frame["difference"] = frame["finvader_compound"] - frame["vader_compound"]
    return frame


# ---------------------------------------------------------------------------
# 3. The FinVADER sector index - the existing aggregation, a different model
# ---------------------------------------------------------------------------

def build_finvader_sector_index(
    headline_panel: pd.DataFrame,
    equity_trading_calendar: pd.DatetimeIndex,
    sector_map: pd.Series,
    finvader_analyser=None,
) -> tuple[pd.DataFrame, dict]:
    """Run the published index pipeline with the FinVADER analyser substituted in.

    Calls `sentiment.build_sector_sentiment_index` directly, so the ticker-day
    averaging, the equal weighting across a sector's tickers, the neutral fill, the
    coverage fields, and the one-observed-trading-day lag are the published code paths,
    not a re-implementation that could drift from them.
    """
    analyser = finvader_analyser or fvc.build_finvader_analyser()
    return sentiment.build_sector_sentiment_index(
        headline_panel, equity_trading_calendar, sector_map, analyser=analyser
    )


# ---------------------------------------------------------------------------
# 4. The fusion robustness scenario
# ---------------------------------------------------------------------------

def run_finvader_fusion_scenario(
    equity_returns: pd.DataFrame,
    finvader_sector_index: pd.DataFrame,
    sector_map: pd.Series,
) -> tuple[portfolios.BacktestResult, list[dict], dict]:
    """Run the declared tilt on the FinVADER signal through the existing engine.

    Same `fusion.TILT_STRENGTH`, same `fusion.SIGNAL_WINDOW`, same Equity Risk Parity
    base, same walk-forward engine, same constraints. Only the sentiment index differs.
    """
    signal_wide = fusion.prepare_signal_frame(finvader_sector_index)
    result, records = fusion.run_fused_backtest(
        equity_returns, signal_wide, sector_map,
        strength=fusion.TILT_STRENGTH, window=fusion.SIGNAL_WINDOW,
        fund_name=RESEARCH_SCENARIO_FUND, method=RESEARCH_SCENARIO_METHOD,
    )
    return result, records, portfolios.performance_metrics(result)


def scenario_comparison(
    base_metrics: dict | pd.Series,
    vader_fusion_metrics: dict | pd.Series,
    finvader_metrics: dict | pd.Series,
) -> pd.DataFrame:
    """Three-way table: published base, published VADER fusion, FinVADER scenario.

    Reuses `fusion.COMPARISON_METRICS` so the metric list and the direction of "better"
    match the published fusion comparison exactly.
    """
    rows = []
    for metric, better in fusion.COMPARISON_METRICS:
        base = float(base_metrics[metric])
        vader_fused = float(vader_fusion_metrics[metric])
        finvader = float(finvader_metrics[metric])

        def verdict(difference: float) -> str:
            if abs(difference) <= 1e-12:
                return "unchanged"
            return "improved" if (difference > 0) == (better == "higher") else "reduced"

        rows.append({
            "metric": metric,
            "published_base": base,
            "published_vader_fusion": vader_fused,
            "finvader_research_scenario": finvader,
            "finvader_minus_base": finvader - base,
            "finvader_minus_vader_fusion": finvader - vader_fused,
            "better_direction": better,
            "effect_vs_base": verdict(finvader - base),
            "effect_vs_vader_fusion": verdict(finvader - vader_fused),
        })
    frame = pd.DataFrame(rows)[COMPARISON_COLUMNS]
    frame["tilt_strength"] = fusion.TILT_STRENGTH
    frame["signal_window_days"] = fusion.SIGNAL_WINDOW
    frame["scenario_status"] = NOT_INVESTABLE_NOTE
    frame["tuning_note"] = TUNING_NOTE
    return frame


def leakage_audit(records: list[dict], finvader_sector_index: pd.DataFrame) -> dict:
    """Lag correctness and same-day leakage for the scenario, from its own outputs."""
    index_audit = sentiment.lag_audit(finvader_sector_index)
    diagnostics = fusion.fusion_diagnostics_frame(records)
    return {
        "index_rows_checked": index_audit["rows_checked"],
        "index_lag_mismatches": index_audit["lag_mismatches"],
        "index_same_day_leaks": index_audit["same_day_leaks"],
        "rebalances": len(diagnostics),
        "rebalances_using_same_day_raw_sentiment": int(
            diagnostics["same_day_raw_sentiment_used"].sum()
        ),
        "latest_raw_sentiment_always_before_rebalance": bool(
            (diagnostics["latest_raw_sentiment_date"] < diagnostics["rebalance_date"]).all()
        ),
    }


__all__ = [
    "ACCURACY_NOTE",
    "COMPARISON_COLUMNS",
    "FINVADER_COLUMN",
    "NOT_INVESTABLE_NOTE",
    "PUBLISHED_BASE_FUND",
    "PUBLISHED_FUSION_FUND",
    "RESEARCH_SCENARIO_FUND",
    "RESEARCH_SCENARIO_METHOD",
    "TUNING_NOTE",
    "VADER_COLUMN",
    "build_finvader_sector_index",
    "classroom_headline_check",
    "leakage_audit",
    "model_comparison",
    "run_finvader_fusion_scenario",
    "scenario_comparison",
    "score_both_models",
]
