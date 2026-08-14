"""Artifact loading and validation for the Lightrade investor app.

The app is a reader. Everything it shows was computed once by
`scripts/run_part_b.py` and `scripts/build_figures.py` and frozen into CSVs under
`results/`. Nothing here re-runs ETL, optimisation, a backtest, VADER, or the
sentiment fusion, and nothing here writes to an artifact.

`read_artifacts` is pure and takes a root path, so tests can exercise it without
a Streamlit runtime; `load_artifacts` is the cached wrapper the app calls.
Validation runs on load and raises `ArtifactError` with a specific message, so a
missing column fails on the landing page rather than deep inside a view.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Product identity, carried forward from Project A. Renaming means editing these
# two lines: the slug drives every branded download filename.
PRODUCT_NAME = "Lightrade"
PRODUCT_SLUG = "lightrade"
# A two-layer product: the guided journey is the default and needs no jargon;
# the detailed evidence and controls are there for anyone who wants them.
PRODUCT_AUDIENCE = (
    "everyday investors who want a guided plain-English journey, and experienced "
    "investors who want the detailed evidence and controls behind it"
)
PRODUCT_TAGLINE = (
    "Lightrade helps everyday investors compare systematic equity, crypto, and "
    "combined funds on a transparent, auditable evidence base, inspect current "
    "holdings, build an illustrative allocation, and read the sector news-sentiment "
    "diagnostic - in plain English by default, with the detailed evidence and "
    "controls a step away for experienced investors."
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "results" / "data"
TABLES_DIR = ROOT / "results" / "tables"

EXPECTED_FUNDS = 13
FAMILIES = ("Combined", "Equity", "Crypto")
METHOD_ORDER = ("Equal Weight", "Minimum Variance", "Risk Parity", "Maximum Sharpe",
                "Risk Parity + Sentiment")
BASE_FUND = "Equity Risk Parity"
FUSED_FUND = "Equity Risk Parity + Sentiment"
CRYPTO_LABEL = "Crypto"
DECLARED_TILT_STRENGTH = 0.25

# The exhibit layer already applied this threshold when it published the
# client-facing holdings. The app re-checks it but never re-applies it: it must
# not rebuild "current holdings" from raw target_weight > 0.
HOLDING_PRESENTATION_TOLERANCE = 1e-8
# Allocation totals are checked with rtol=0 so the declared absolute bound is
# the real bound; numpy's default relative tolerance would loosen it ~1000x.
ALLOCATION_TOLERANCE = 1e-8 + 1e-9

ROLLING_WINDOW = 20

# Headline lineage, carried forward from Project A's alignment summary. Project A
# cleaned and deduplicated CLEANED_HEADLINES; ALIGNED_HEADLINES of those mapped to
# an equity trading day and are what Project B scored. The remaining
# UNASSIGNABLE_HEADLINES fall after the last available trading date and were never
# scored - the app must not claim otherwise.
CLEANED_HEADLINES = 146_836
ALIGNED_HEADLINES = 146_830
UNASSIGNABLE_HEADLINES = CLEANED_HEADLINES - ALIGNED_HEADLINES

# Project A's selected innovation: a coin-specific calendar-aware volatility factor
# k = 252 + 113 * rho, estimated for crypto risk measured from the
# equity-calendar-restricted combined panel. It was a Project A DIAGNOSTIC and is
# NOT applied to any Project B optimiser, weight, backtest, or fact-sheet value.
CALENDAR_AWARE_FACTOR_FORMULA = "k = 252 + 113 x rho"
CALENDAR_AWARE_APPLIED_TO_PROJECT_B = False

# FinVADER robustness study. Plain VADER is the published sentiment baseline for
# the two things that consume a sentiment score: sector_sentiment_index.csv and the
# FUSED_FUND. Every other fund is return-only and uses neither model. FinVADER is a
# separately labelled research comparison whose fund is NOT on the shelf and is not
# offered anywhere in the app.
BASELINE_MODEL = "VADER"
RESEARCH_MODEL = "FinVADER"
# Exactly one published fund consumes a sentiment score (FUSED_FUND); every other fund is
# a return-only portfolio strategy that touches neither model. The standalone sector index
# is the second - and only other - published consumer of VADER. Derived from
# EXPECTED_FUNDS so the copy cannot drift from the fund count.
SENTIMENT_TILTED_FUNDS = 1
RETURN_ONLY_FUNDS = EXPECTED_FUNDS - SENTIMENT_TILTED_FUNDS
# "sentiment baseline", not "baseline": VADER is the baseline for the sentiment work
# only, and twelve of the thirteen funds never touch it.
BASELINE_MODEL_ROLE = "published sentiment baseline"
RESEARCH_MODEL_ROLE = "research robustness comparison"
RESEARCH_SCENARIO_FUND = "[Research] Equity Risk Parity + FinVADER Sentiment"
# No labelled headlines exist in this project, so neither model's accuracy is testable.
# The app must never present the lower zero rate as an accuracy claim.
MODEL_ACCURACY_IS_TESTABLE = False

# The four core allocation methods. Maximum Sharpe is the only one that estimates
# expected returns, which is why it carries extra diagnostics and its own
# fact-sheet disclosure.
ADVANCED_METHOD = "Maximum Sharpe"
CORE_METHODS = ("Equal Weight", "Minimum Variance", "Risk Parity", ADVANCED_METHOD)
# What `optimiser_diagnostics.csv` must contain for the published shelf: three
# optimised methods x three families x 36 monthly rebalances.
EXPECTED_DIAGNOSTIC_ROWS = 324
EXPECTED_MAX_SHARPE_ROWS = 108
EXPECTED_MAX_SHARPE_ROWS_PER_FAMILY = 36
OBJECTIVE_NORMAL = "negative_sharpe"
OBJECTIVE_FALLBACK = "minimum_variance_fallback"

# --- Sentiment link (built by scripts/build_sentiment_link_artifacts.py) ----
# The app READS these. It never rebuilds them: no mood states, no exposure
# reconstruction, no Newey-West estimation and no bootstrap runs at request
# time, and nothing in the runtime imports the build-time modules that produce
# them. The shapes below are what a correct build produces, so a stale or
# partial file fails at load rather than surfacing as a wrong number on screen.
SENTIMENT_LINK_SHAPES = {
    "sentiment_fund_links": (13, 15),
    "sentiment_exposure_history": (5_148, 8),
    "sentiment_latest_exposure": (143, 10),
    "sentiment_mood_states": (1_005, 8),
    "sentiment_mood_alignment": (11_157, 11),
    "sentiment_mood_summary": (39, 13),
    "sentiment_mood_contrast": (13, 14),
}
SENTIMENT_LINK_KEYS = {
    "sentiment_fund_links": ("fund_name",),
    "sentiment_exposure_history": ("fund_name", "rebalance_date", "category"),
    "sentiment_latest_exposure": ("fund_name", "as_of_date", "category"),
    "sentiment_mood_states": ("date",),
    "sentiment_mood_alignment": ("fund_name", "date"),
    "sentiment_mood_summary": ("fund_name", "mood_state"),
    "sentiment_mood_contrast": ("fund_name",),
}
# Every one of these names a fund, so all must agree with the fact sheet.
SENTIMENT_FUND_ARTIFACTS = (
    "sentiment_fund_links", "sentiment_exposure_history", "sentiment_latest_exposure",
    "sentiment_mood_alignment", "sentiment_mood_summary", "sentiment_mood_contrast",
)

SENTIMENT_CATEGORIES = 11
SENTIMENT_CONNECTION_COUNTS = {"direct": 1, "exposure": 8, "none": 4}
SENTIMENT_RESEARCH_SCENARIOS = 7
MOOD_STATES = ("low", "normal", "high")
MOOD_WARMUP_OBSERVATIONS = 120
EQUITY_CALENDAR_FAMILIES = ("Equity", "Combined")

# The declared bootstrap design. Fixed before any fund result was seen, so the
# app can state it rather than infer it.
CONTRAST_BOOTSTRAP_REPLICATIONS = 10_000
CONTRAST_BOOTSTRAP_BLOCK_LENGTH = 51
CONTRAST_RANDOM_SEED = 20260811
CONTRAST_LIVE_DATES_EXCLUDED = 0
CONTRAST_ANALYSIS_STATUS = "exploratory description, not a test of predictive power"

_SPEC: dict[str, tuple[pathlib.Path, tuple[str, ...], tuple[str, ...]]] = {
    # name: (path, required columns, date columns)
    "fund_returns": (
        DATA_DIR / "fund_returns.csv",
        ("fund_name", "asset_family", "method", "date", "daily_return", "growth_of_1",
         "drawdown"),
        ("date",),
    ),
    "fact_sheet": (
        TABLES_DIR / "fund_fact_sheet_summary.csv",
        ("fund_name", "asset_family", "method", "live_start_date", "live_end_date",
         "periods_per_year", "estimation_window_days", "n_live_observations", "n_rebalances",
         "annualised_return", "annualised_volatility", "sharpe_ratio", "max_drawdown",
         "final_growth_of_1", "average_turnover", "max_turnover", "latest_rebalance_date",
         "number_of_current_holdings", "maximum_current_weight", "top_five_holdings"),
        ("live_start_date", "live_end_date", "latest_rebalance_date"),
    ),
    "holdings": (
        TABLES_DIR / "current_fund_holdings.csv",
        ("fund_name", "asset_family", "method", "latest_rebalance_date", "ticker",
         "sector_or_asset_class", "target_weight", "holding_rank"),
        ("latest_rebalance_date",),
    ),
    "allocations": (
        TABLES_DIR / "latest_fund_allocations.csv",
        ("fund_name", "asset_family", "method", "latest_rebalance_date",
         "sector_or_asset_class", "target_weight"),
        ("latest_rebalance_date",),
    ),
    "sentiment": (
        DATA_DIR / "sector_sentiment_index.csv",
        ("date", "sector", "raw_sentiment_index", "lagged_sentiment_index", "headline_count",
         "tickers_with_news", "total_tickers", "coverage_rate"),
        ("date",),
    ),
    "fusion_comparison": (
        TABLES_DIR / "fusion_comparison.csv",
        ("metric", "base_fund", "fused_fund", "base_value", "fused_value",
         "difference_fused_minus_base", "fusion_effect", "tilt_strength"),
        (),
    ),
    "fusion_sensitivity": (
        TABLES_DIR / "fusion_sensitivity.csv",
        ("tilt_strength", "is_declared_specification", "sharpe_ratio", "annualised_return",
         "average_turnover", "sharpe_diff_vs_base"),
        (),
    ),
    # --- Sentiment-model robustness study (research comparison, read-only) ---
    "model_comparison": (
        TABLES_DIR / "sentiment_model_comparison.csv",
        ("aligned_headline_rows", "distinct_titles", "vader_exact_zero_pct",
         "finvader_exact_zero_pct", "pearson_correlation", "scores_changed_pct",
         "vader_zero_finvader_nonzero_pct", "sign_flips_both_nonzero_pct_of_all_rows",
         "sign_flips_pct_of_both_nonzero", "both_nonzero_rows",
         "vader_mean_compound", "finvader_mean_compound",
         "mean_absolute_score_difference", "new_nonzero_below_negligible_pct",
         "negligible_score_threshold", "finvader_version", "finvader_license",
         "finvader_source_url", "accuracy_note"),
        (),
    ),
    # The optimiser's own record of each solve, read only. It is what lets the app
    # state how Maximum Sharpe actually behaved - including its defensive
    # fallbacks - without ever running an optimiser at request time.
    "diagnostics": (
        TABLES_DIR / "optimiser_diagnostics.csv",
        ("fund_name", "asset_family", "method", "rebalance_date", "requested_method",
         "objective_used", "used_defensive_fallback", "no_positive_feasible_portfolio",
         "maximum_feasible_expected_return", "solver_success", "estimated_sharpe_ratio",
         "equal_weight_estimated_sharpe_ratio", "n_effective_holdings",
         "max_weight_observed", "n_solver_starts", "n_valid_candidates",
         "selected_start_label"),
        ("rebalance_date",),
    ),
    "finvader_fusion": (
        TABLES_DIR / "finvader_fusion_comparison.csv",
        ("metric", "published_base", "published_vader_fusion",
         "finvader_research_scenario", "finvader_minus_base",
         "finvader_minus_vader_fusion", "better_direction", "scenario_status"),
        (),
    ),
    # --- Sentiment link: how each published fund relates to the news index ---
    "sentiment_fund_links": (
        TABLES_DIR / "sentiment_fund_links.csv",
        ("fund_name", "asset_family", "method", "connection_class", "sets_weights",
         "signal_name", "as_of_date", "mapped_weight_share_latest",
         "mapped_weight_share_min", "mapped_weight_share_mean",
         "mapped_weight_share_max", "unmapped_weight_share_latest",
         "overlay_scenario_name", "control_pairing", "reason"),
        ("as_of_date",),
    ),
    "sentiment_exposure_history": (
        DATA_DIR / "sentiment_fund_exposure_history.csv",
        ("fund_name", "asset_family", "method", "rebalance_date", "category",
         "weight", "is_sentiment_mapped", "is_material"),
        ("rebalance_date",),
    ),
    "sentiment_latest_exposure": (
        TABLES_DIR / "sentiment_latest_fund_exposure.csv",
        ("fund_name", "asset_family", "method", "as_of_date", "category",
         "weight", "is_sentiment_mapped", "is_material", "sector_signal", "sector_rank"),
        ("as_of_date",),
    ),
    "sentiment_mood_states": (
        DATA_DIR / "sentiment_market_mood_states.csv",
        ("date", "cross_sector_mean", "mood_20d", "lower_threshold",
         "upper_threshold", "prior_mood_observations", "mood_state", "is_warmup"),
        ("date",),
    ),
    "sentiment_mood_alignment": (
        DATA_DIR / "sentiment_fund_mood_alignment.csv",
        ("fund_name", "asset_family", "method", "date", "daily_return",
         "mood_source_date", "mood_20d", "lower_threshold", "upper_threshold",
         "mood_state", "alignment_rule"),
        ("date", "mood_source_date"),
    ),
    "sentiment_mood_summary": (
        TABLES_DIR / "sentiment_mood_period_summary.csv",
        ("fund_name", "mood_state", "n_days", "n_episodes", "median_daily_return",
         "mean_daily_return", "annualised_mean_return", "periods_per_year",
         "volatility", "share_positive_days", "year_composition",
         "first_date", "last_date"),
        ("first_date", "last_date"),
    ),
    "briefings": (
        DATA_DIR / "market_mood_briefings.csv",
        ("briefing_date", "event_rank", "event_count", "ticker", "sector",
         "source_publication_date", "event_summary", "source_url",
         "source_headline_sha256", "contribution_c_h", "ticker_return_aligned_date",
         "ticker_return_next_trading_date", "prototype_status", "observation_note"),
        ("briefing_date", "source_publication_date"),
    ),
    "briefing_dates": (
        DATA_DIR / "market_mood_briefing_dates.csv",
        ("briefing_date", "availability", "event_count", "aggregate_mood",
         "expanding_median", "mood_standing", "leading_sectors", "estimated_seconds",
         "prototype_status", "unavailable_reason"),
        ("briefing_date",),
    ),
    "sentiment_mood_contrast": (
        TABLES_DIR / "sentiment_mood_period_contrast.csv",
        ("fund_name", "high_minus_low_annualised", "newey_west_se",
         "newey_west_lag", "bootstrap_ci_low", "bootstrap_ci_high",
         "bootstrap_replications", "bootstrap_block_length", "random_seed",
         "warmup_mood_dates_excluded", "live_dates_excluded",
         "threshold_rule", "alignment_rule", "analysis_status"),
        (),
    ),
}


# The briefing is a prototype: the summaries were written by a model from the
# source headline and no person has checked them, which every surface must say.
BRIEFING_PROTOTYPE_STATUS = "AI-generated historical prototype — not human verified"
MAX_BRIEFING_EVENTS = 3
BRIEFING_DATES_EXPECTED = 12


class ArtifactError(RuntimeError):
    """A required artifact is missing, malformed, or internally inconsistent."""


def _validate_diagnostics(diagnostics: pd.DataFrame) -> dict[str, object]:
    """Check the optimiser's own record of every solve, and summarise it.

    The app reads this to say how Maximum Sharpe actually behaved - how often the
    defensive fallback fired, and on which family. Because that copy is derived
    from the file rather than written by hand, the file has to be exactly what the
    published shelf produced, or the statements would drift silently.
    """
    if len(diagnostics) != EXPECTED_DIAGNOSTIC_ROWS:
        raise ArtifactError(
            f"optimiser_diagnostics.csv must hold {EXPECTED_DIAGNOSTIC_ROWS} rows "
            f"(3 optimised methods x 3 families x 36 rebalances); found {len(diagnostics)}"
        )
    if diagnostics.duplicated(["fund_name", "rebalance_date"]).any():
        raise ArtifactError("optimiser_diagnostics.csv has duplicate fund/rebalance rows")

    max_sharpe = diagnostics[diagnostics["method"] == ADVANCED_METHOD]
    if len(max_sharpe) != EXPECTED_MAX_SHARPE_ROWS:
        raise ArtifactError(
            f"expected {EXPECTED_MAX_SHARPE_ROWS} {ADVANCED_METHOD} diagnostic rows; "
            f"found {len(max_sharpe)}"
        )
    per_family = max_sharpe.groupby("asset_family").size().to_dict()
    if per_family != {family: EXPECTED_MAX_SHARPE_ROWS_PER_FAMILY for family in FAMILIES}:
        raise ArtifactError(
            f"{ADVANCED_METHOD} needs {EXPECTED_MAX_SHARPE_ROWS_PER_FAMILY} rebalances in "
            f"each of {list(FAMILIES)}; found {per_family}"
        )
    if not (max_sharpe["requested_method"] == ADVANCED_METHOD).all():
        raise ArtifactError(
            f"a {ADVANCED_METHOD} diagnostic row does not record it as the requested method"
        )

    fallback = max_sharpe[max_sharpe["used_defensive_fallback"]]
    normal = max_sharpe[~max_sharpe["used_defensive_fallback"]]
    if not (normal["objective_used"] == OBJECTIVE_NORMAL).all():
        raise ArtifactError(
            f"a normal {ADVANCED_METHOD} row does not report '{OBJECTIVE_NORMAL}'"
        )
    if not (fallback["objective_used"] == OBJECTIVE_FALLBACK).all():
        raise ArtifactError(
            f"a defensive-fallback row does not report '{OBJECTIVE_FALLBACK}'"
        )
    if not fallback["no_positive_feasible_portfolio"].all():
        raise ArtifactError(
            "a defensive fallback fired without the constrained no-positive-feasible-"
            "portfolio condition being recorded"
        )
    if not fallback["solver_success"].all():
        raise ArtifactError("a defensive fallback recorded an unsuccessful solver result")

    fallback_by_family = fallback.groupby("asset_family").size().to_dict()
    return {
        "diagnostic_rows": len(diagnostics),
        "max_sharpe_windows": len(max_sharpe),
        "max_sharpe_fallbacks": len(fallback),
        "max_sharpe_fallbacks_by_family": {
            family: int(fallback_by_family.get(family, 0)) for family in FAMILIES
        },
        "max_sharpe_normal_solves": len(normal),
    }


SENTIMENT_IDENTITY_ARTIFACTS = (
    "sentiment_fund_links", "sentiment_exposure_history", "sentiment_latest_exposure",
    "sentiment_mood_alignment",
)


def _check_identity(
    artifacts: dict[str, pd.DataFrame], identity: pd.DataFrame
) -> None:
    """Family and method must match the fact sheet, not merely be present.

    An artifact that carries its own idea of a fund's family can slip past every
    family-specific rule - an alignment row relabelled to an unknown family would
    satisfy neither the equity-calendar test nor the crypto one, and so would be
    checked by neither. Reconciling identity to the fact sheet closes that door.
    """
    for name in SENTIMENT_IDENTITY_ARTIFACTS:
        frame = artifacts[name]
        path_name = _SPEC[name][0].name
        drifting = frame.groupby("fund_name")[["asset_family", "method"]].nunique()
        unstable = drifting[(drifting > 1).any(axis=1)]
        if len(unstable):
            raise ArtifactError(
                f"'{path_name}': {unstable.index[0]} does not carry one stable "
                "asset_family and method across its rows"
            )
        observed = (frame[["fund_name", "asset_family", "method"]]
                    .drop_duplicates()
                    .sort_values("fund_name")
                    .reset_index(drop=True))
        merged = observed.merge(identity, on="fund_name", how="left",
                                suffixes=("", "_expected"))
        mismatched = merged[
            (merged["asset_family"] != merged["asset_family_expected"])
            | (merged["method"] != merged["method_expected"])
        ]
        if len(mismatched):
            row = mismatched.iloc[0]
            raise ArtifactError(
                f"'{path_name}': {row['fund_name']} is recorded as "
                f"({row['asset_family']}, {row['method']}) but the fact sheet says "
                f"({row['asset_family_expected']}, {row['method_expected']})"
            )


def _one_snapshot_date(
    frame: pd.DataFrame,
    path_name: str,
    declared_latest: pd.Timestamp,
    *,
    expected: pd.Timestamp | None = None,
) -> pd.Timestamp:
    """The single `as_of_date` a snapshot table carries, checked end to end.

    Missing values are rejected BEFORE the date is counted: a table with one
    undated row and twelve correct ones has one unique date once the null is
    dropped, so counting first would accept it and the app would then present an
    "as at" line for a row that has no date at all.
    """
    dates = frame["as_of_date"]
    if dates.isna().any():
        offender = frame.loc[dates.isna(), "fund_name"].iloc[0]
        raise ArtifactError(
            f"'{path_name}' has a missing as_of_date, first for {offender}"
        )
    unique = pd.Series(pd.to_datetime(dates)).unique()
    if len(unique) != 1:
        shown = sorted(str(pd.Timestamp(value).date()) for value in unique)[:3]
        raise ArtifactError(
            f"'{path_name}' carries {len(unique)} as_of_date value(s) ({shown}); a latest "
            "snapshot has exactly one"
        )
    observed = pd.Timestamp(unique[0])
    if observed != declared_latest:
        raise ArtifactError(
            f"'{path_name}' is as of {observed.date()}, but the fact sheet's latest "
            f"rebalance is {declared_latest.date()}"
        )
    if expected is not None and observed != expected:            # pragma: no cover
        raise ArtifactError(
            f"'{path_name}' is as of {observed.date()}, which disagrees with the latest "
            f"exposure snapshot dated {pd.Timestamp(expected).date()}"
        )
    return observed


def _validate_sentiment_link(
    artifacts: dict[str, pd.DataFrame], funds: list[str], returns: pd.DataFrame
) -> dict[str, object]:
    """Check the seven sentiment-link artifacts the app reads, and summarise them.

    These files are produced once by `scripts/build_sentiment_link_artifacts.py`
    and only read here. The checks are therefore about whether the FILE is the
    one that build produced - shape, column order, keys, the fund universe, and
    the declared study design - not about recomputing any of it. The app never
    rebuilds a mood state, an exposure, a HAC standard error or a bootstrap
    interval, so it must refuse to display a file that no longer matches.
    """
    for name, expected_shape in SENTIMENT_LINK_SHAPES.items():
        frame = artifacts[name]
        path_name = _SPEC[name][0].name
        if frame.shape != expected_shape:
            raise ArtifactError(
                f"'{path_name}' has shape {frame.shape}, expected {expected_shape}; "
                "rebuild it with `python scripts/build_sentiment_link_artifacts.py`"
            )
        declared = list(_SPEC[name][1])
        if list(frame.columns) != declared:
            raise ArtifactError(
                f"'{path_name}' column order is {list(frame.columns)}, expected {declared}"
            )
        keys = list(SENTIMENT_LINK_KEYS[name])
        if frame.duplicated(keys).any():
            raise ArtifactError(f"'{path_name}' has duplicate {keys} rows")

    for name in SENTIMENT_FUND_ARTIFACTS:
        named = sorted(artifacts[name]["fund_name"].unique())
        if named != funds:
            raise ArtifactError(
                f"'{_SPEC[name][0].name}' covers a different fund universe than the "
                "fact-sheet table"
            )

    fact_sheet = artifacts["fact_sheet"]
    identity = (fact_sheet[["fund_name", "asset_family", "method"]]
                .drop_duplicates()
                .rename(columns={"asset_family": "asset_family_expected",
                                 "method": "method_expected"}))
    _check_identity(artifacts, identity)

    # The eleven categories come from the published holdings the app already
    # validated, so there is exactly one list in the codebase, not two.
    expected_categories = set(artifacts["holdings"]["sector_or_asset_class"].unique())
    if len(expected_categories) != SENTIMENT_CATEGORIES:
        raise ArtifactError(
            f"current_fund_holdings.csv names {len(expected_categories)} categories; the "
            f"sentiment exposure tables expect {SENTIMENT_CATEGORIES}"
        )

    links = artifacts["sentiment_fund_links"]
    counts = links["connection_class"].value_counts().to_dict()
    if counts != SENTIMENT_CONNECTION_COUNTS:
        raise ArtifactError(
            f"sentiment_fund_links.csv reports connection classes {counts}, expected "
            f"{SENTIMENT_CONNECTION_COUNTS}"
        )
    setters = links[links["sets_weights"].astype(bool)]
    if len(setters) != 1:
        raise ArtifactError(
            f"exactly one fund may set its weights from sentiment; found {len(setters)}"
        )
    if setters["fund_name"].iloc[0] != FUSED_FUND:
        raise ArtifactError(
            f"'{setters['fund_name'].iloc[0]}' claims to set weights from sentiment; only "
            f"{FUSED_FUND} does"
        )
    scenarios = links["overlay_scenario_name"].fillna("").astype(str).str.strip()
    named_scenarios = scenarios[scenarios != ""]
    if len(named_scenarios) != SENTIMENT_RESEARCH_SCENARIOS:
        raise ArtifactError(
            f"expected {SENTIMENT_RESEARCH_SCENARIOS} research scenario names; found "
            f"{len(named_scenarios)}"
        )
    leaked = sorted(set(named_scenarios) & set(funds))
    if leaked:
        raise ArtifactError(
            f"research scenario name(s) {leaked} appear in the published fund universe; "
            "they are metadata, not offered funds"
        )

    history = artifacts["sentiment_exposure_history"]
    per_rebalance = history.groupby(["fund_name", "rebalance_date"]).size()
    if not (per_rebalance == SENTIMENT_CATEGORIES).all():
        raise ArtifactError(
            f"every fund-rebalance needs exactly {SENTIMENT_CATEGORIES} exposure categories"
        )
    unknown_categories = sorted(set(history["category"].unique()) - expected_categories)
    if unknown_categories:
        raise ArtifactError(
            f"sentiment_fund_exposure_history.csv names categor(ies) the published holdings "
            f"do not: {unknown_categories}"
        )
    covered = history.groupby(["fund_name", "rebalance_date"])["category"].nunique()
    if not (covered == SENTIMENT_CATEGORIES).all():
        raise ArtifactError(
            "a fund-rebalance repeats a category instead of covering all "
            f"{SENTIMENT_CATEGORIES}"
        )
    weights = history["weight"].to_numpy(dtype=float)
    if not np.isfinite(weights).all():
        raise ArtifactError("sentiment_fund_exposure_history.csv holds a non-finite weight")
    if (weights < 0).any():
        raise ArtifactError("sentiment_fund_exposure_history.csv holds a negative weight")
    totals = history.groupby(["fund_name", "rebalance_date"])["weight"].sum()
    if not np.allclose(totals.to_numpy(), 1.0, atol=ALLOCATION_TOLERANCE, rtol=0.0):
        worst = (totals - 1.0).abs().idxmax()
        raise ArtifactError(
            f"exposure history does not sum to 1 within {ALLOCATION_TOLERANCE:g} at {worst}"
        )

    latest = artifacts["sentiment_latest_exposure"]
    if not (latest.groupby("fund_name").size() == SENTIMENT_CATEGORIES).all():
        raise ArtifactError(
            f"every fund needs exactly {SENTIMENT_CATEGORIES} latest exposure categories"
        )
    unknown_latest = sorted(set(latest["category"].unique()) - expected_categories)
    if unknown_latest:
        raise ArtifactError(
            f"sentiment_latest_fund_exposure.csv names categor(ies) the published holdings "
            f"do not: {unknown_latest}"
        )
    per_fund_categories = latest.groupby("fund_name")["category"].nunique()
    if not (per_fund_categories == SENTIMENT_CATEGORIES).all():
        raise ArtifactError(
            f"a fund repeats a category instead of covering all {SENTIMENT_CATEGORIES}"
        )

    # Nulls first: dropping them before counting would let a single undated row
    # hide behind twelve correctly dated ones, and the snapshot date is the label
    # every "as at" statement in the app will be built on.
    declared_latest = pd.Timestamp(fact_sheet["latest_rebalance_date"].max())
    as_of = _one_snapshot_date(
        latest, "sentiment_latest_fund_exposure.csv", declared_latest)
    _one_snapshot_date(
        links, "sentiment_fund_links.csv", declared_latest, expected=as_of)

    latest_weights = pd.to_numeric(latest["weight"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(latest_weights).all():
        raise ArtifactError(
            "sentiment_latest_fund_exposure.csv holds a missing or non-finite weight"
        )
    if (latest_weights < 0).any():
        offender = latest.loc[latest["weight"].astype(float) < 0, "fund_name"].iloc[0]
        raise ArtifactError(
            f"sentiment_latest_fund_exposure.csv holds a negative weight for {offender}"
        )
    latest_totals = latest.groupby("fund_name")["weight"].sum()
    if not np.allclose(latest_totals.to_numpy(), 1.0, atol=ALLOCATION_TOLERANCE, rtol=0.0):
        offender = (latest_totals - 1.0).abs().idxmax()
        raise ArtifactError(
            f"latest exposure for {offender} sums to {float(latest_totals[offender])!r}, "
            f"not 1 within {ALLOCATION_TOLERANCE:g}"
        )
    crypto_rows = latest[latest["category"] == CRYPTO_LABEL]
    if crypto_rows[["sector_signal", "sector_rank"]].notna().to_numpy().any():
        raise ArtifactError(
            f"a '{CRYPTO_LABEL}' exposure row carries a sector signal or rank; equity-sector "
            "sentiment does not describe a cryptocurrency"
        )
    mapped_rows = latest[latest["is_sentiment_mapped"].astype(bool)]
    scored = mapped_rows[["sector_signal", "sector_rank"]].to_numpy(dtype=float)
    if not np.isfinite(scored).all():
        raise ArtifactError("a mapped equity-sector row has no finite signal or rank")

    mood = artifacts["sentiment_mood_states"]
    if not mood["date"].is_monotonic_increasing:
        raise ArtifactError("sentiment_market_mood_states.csv is not sorted by date")
    states = mood["mood_state"].dropna()
    unknown = sorted(set(states) - set(MOOD_STATES))
    if unknown:
        raise ArtifactError(
            f"sentiment_market_mood_states.csv carries unknown mood state(s): {unknown}"
        )
    scored_mood = mood[mood["mood_20d"].notna()]
    warmup = int(scored_mood["is_warmup"].astype(bool).sum())
    if warmup != MOOD_WARMUP_OBSERVATIONS:
        raise ArtifactError(
            f"{warmup} warm-up mood date(s) marked, expected {MOOD_WARMUP_OBSERVATIONS}"
        )
    classified = mood[~mood["is_warmup"].astype(bool)]
    if classified["mood_state"].isna().any():
        raise ArtifactError("a classified mood date carries no state")
    both = mood[mood["lower_threshold"].notna() & mood["upper_threshold"].notna()]
    bounds = both[["lower_threshold", "upper_threshold"]].to_numpy(dtype=float)
    if len(bounds) and not np.isfinite(bounds).all():
        raise ArtifactError("a mood threshold is not finite")
    if (both["lower_threshold"] > both["upper_threshold"]).any():
        raise ArtifactError("a mood lower threshold exceeds its upper threshold")

    aligned = artifacts["sentiment_mood_alignment"]
    keys = ["fund_name", "date"]
    left = aligned.set_index(keys)["daily_return"].sort_index()
    right = returns.set_index(keys)["daily_return"].sort_index()
    if not left.index.equals(right.index):
        raise ArtifactError(
            "sentiment_fund_mood_alignment.csv does not cover the same fund/date rows as "
            "fund_returns.csv"
        )
    if not np.array_equal(left.to_numpy(), right.to_numpy()):
        raise ArtifactError(
            "sentiment_fund_mood_alignment.csv altered a published daily return"
        )
    if aligned["mood_state"].isna().any():
        raise ArtifactError("an aligned row carries no mood state")
    aligned_unknown = sorted(set(aligned["mood_state"]) - set(MOOD_STATES))
    if aligned_unknown:
        raise ArtifactError(
            f"sentiment_fund_mood_alignment.csv carries unknown mood state(s): "
            f"{aligned_unknown}"
        )
    # Before any comparison: a missing source date makes every `>` and `<` below
    # silently False, so an unaligned row would pass all three calendar rules.
    if aligned["mood_source_date"].isna().any():
        missing = aligned[aligned["mood_source_date"].isna()].iloc[0]
        raise ArtifactError(
            "sentiment_fund_mood_alignment.csv has a missing mood_source_date, first at "
            f"{missing['fund_name']} on {pd.Timestamp(missing['date']).date()}"
        )
    if (aligned["mood_source_date"] > aligned["date"]).any():
        raise ArtifactError("an aligned row reads a mood dated after its own return date")
    equity_side = aligned[aligned["asset_family"].isin(EQUITY_CALENDAR_FAMILIES)]
    if (equity_side["mood_source_date"] != equity_side["date"]).any():
        raise ArtifactError(
            "an Equity or Combined row does not read the mood state of its own trading date"
        )
    crypto_side = aligned[aligned["asset_family"] == CRYPTO_LABEL]
    if (crypto_side["mood_source_date"] >= crypto_side["date"]).any():
        raise ArtifactError(
            "a Crypto row reads a same-date or later mood observation; it must read the most "
            "recent classified equity date strictly before its own"
        )

    summary = artifacts["sentiment_mood_summary"]
    per_fund = summary.groupby("fund_name")["mood_state"].nunique()
    if not (per_fund == len(MOOD_STATES)).all():
        raise ArtifactError("a fund does not carry one summary row per mood state")
    summary_unknown = sorted(set(summary["mood_state"]) - set(MOOD_STATES))
    if summary_unknown:
        raise ArtifactError(
            f"sentiment_mood_period_summary.csv carries unknown mood state(s): "
            f"{summary_unknown}"
        )
    counted = summary.groupby("fund_name")["n_days"].sum().sort_index()
    observed = aligned.groupby("fund_name").size().sort_index()
    if not counted.equals(observed):
        raise ArtifactError(
            "summary day counts do not reconcile to sentiment_fund_mood_alignment.csv"
        )
    numeric_summary = summary[["median_daily_return", "mean_daily_return",
                               "annualised_mean_return", "volatility",
                               "share_positive_days"]].to_numpy(dtype=float)
    if not np.isfinite(numeric_summary).all():
        raise ArtifactError("sentiment_mood_period_summary.csv holds a non-finite statistic")

    contrast = artifacts["sentiment_mood_contrast"]
    numeric_contrast = contrast[["high_minus_low_annualised", "newey_west_se",
                                 "bootstrap_ci_low", "bootstrap_ci_high"]].to_numpy(dtype=float)
    if not np.isfinite(numeric_contrast).all():
        raise ArtifactError("sentiment_mood_period_contrast.csv holds a non-finite estimate")
    if (contrast["bootstrap_ci_low"] > contrast["bootstrap_ci_high"]).any():
        raise ArtifactError("a bootstrap interval is reversed")
    for column, expected in (
        ("bootstrap_replications", CONTRAST_BOOTSTRAP_REPLICATIONS),
        ("bootstrap_block_length", CONTRAST_BOOTSTRAP_BLOCK_LENGTH),
        ("random_seed", CONTRAST_RANDOM_SEED),
        ("warmup_mood_dates_excluded", MOOD_WARMUP_OBSERVATIONS),
        ("live_dates_excluded", CONTRAST_LIVE_DATES_EXCLUDED),
        ("analysis_status", CONTRAST_ANALYSIS_STATUS),
    ):
        if not (contrast[column] == expected).all():
            raise ArtifactError(
                f"sentiment_mood_period_contrast.csv does not carry the declared "
                f"{column} = {expected!r}"
            )

    return {
        "sentiment_link_funds": len(funds),
        "sentiment_connection_counts": {
            state: int(counts.get(state, 0)) for state in SENTIMENT_CONNECTION_COUNTS
        },
        "sentiment_exposure_as_of": latest["as_of_date"].max(),
        "sentiment_mood_dates": len(mood),
        "sentiment_classified_dates": len(classified),
        "sentiment_mood_state_counts": {
            state: int((states == state).sum()) for state in MOOD_STATES
        },
        "sentiment_mood_latest_date": mood["date"].max(),
        "sentiment_contrast_funds": int(contrast["fund_name"].nunique()),
    }


@dataclass(frozen=True)
class AppArtifacts:
    """Every frame the app reads, validated once at load time."""

    fund_returns: pd.DataFrame
    fact_sheet: pd.DataFrame
    holdings: pd.DataFrame
    allocations: pd.DataFrame
    sentiment: pd.DataFrame
    fusion_comparison: pd.DataFrame
    fusion_sensitivity: pd.DataFrame
    diagnostics: pd.DataFrame
    model_comparison: pd.DataFrame
    finvader_fusion: pd.DataFrame
    sentiment_fund_links: pd.DataFrame
    sentiment_exposure_history: pd.DataFrame
    sentiment_latest_exposure: pd.DataFrame
    sentiment_mood_states: pd.DataFrame
    sentiment_mood_alignment: pd.DataFrame
    sentiment_mood_summary: pd.DataFrame
    sentiment_mood_contrast: pd.DataFrame
    briefings: pd.DataFrame
    briefing_dates: pd.DataFrame
    health: dict[str, object] = field(default_factory=dict)

    @property
    def fund_names(self) -> list[str]:
        """Funds in family then method order, so every selector agrees."""
        order = self.fact_sheet.copy()
        order["_family"] = order["asset_family"].map({f: i for i, f in enumerate(FAMILIES)})
        order["_method"] = order["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
        return list(order.sort_values(["_family", "_method"])["fund_name"])

    @property
    def sectors(self) -> list[str]:
        return sorted(self.sentiment["sector"].unique())


def _read_one(name: str, root: pathlib.Path) -> pd.DataFrame:
    path, required, date_columns = _SPEC[name]
    path = root / path.relative_to(ROOT)
    if not path.exists():
        raise ArtifactError(
            f"required artifact '{path.name}' is missing. Run "
            "`python scripts/run_part_b.py` and `python scripts/build_figures.py` first."
        )
    frame = pd.read_csv(path, parse_dates=list(date_columns))
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ArtifactError(f"'{path.name}' is missing required column(s): {missing}")
    if frame.empty:
        raise ArtifactError(f"'{path.name}' has no rows")
    return frame


def validate(artifacts: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Cross-artifact consistency checks. Returns a health summary for the UI."""
    fact_sheet = artifacts["fact_sheet"]
    returns = artifacts["fund_returns"]
    holdings = artifacts["holdings"]
    allocations = artifacts["allocations"]
    sentiment = artifacts["sentiment"]

    funds = sorted(fact_sheet["fund_name"].unique())
    if len(funds) != EXPECTED_FUNDS or len(fact_sheet) != EXPECTED_FUNDS:
        raise ArtifactError(
            f"expected {EXPECTED_FUNDS} funds, one row each, in the fact-sheet table; "
            f"found {len(fact_sheet)} rows covering {len(funds)} funds"
        )
    for name in ("fund_returns", "holdings", "allocations"):
        other = sorted(artifacts[name]["fund_name"].unique())
        if other != funds:
            raise ArtifactError(
                f"'{name}' covers a different fund universe than the fact-sheet table"
            )

    if returns.duplicated(["fund_name", "date"]).any():
        raise ArtifactError("fund_returns.csv has duplicate fund/date observations")
    if sentiment.duplicated(["date", "sector"]).any():
        raise ArtifactError("sector_sentiment_index.csv has duplicate date/sector rows")

    # Published holdings already carry the approved presentation threshold.
    if (holdings["target_weight"] <= HOLDING_PRESENTATION_TOLERANCE).any():
        raise ArtifactError(
            "current_fund_holdings.csv contains a position at or below the "
            f"{HOLDING_PRESENTATION_TOLERANCE:g} presentation threshold"
        )
    for label, frame in (("holdings", holdings), ("allocations", allocations)):
        weights = frame["target_weight"].to_numpy(dtype=float)
        if not np.isfinite(weights).all():
            raise ArtifactError(f"{label} contain a non-finite target weight")
        if (weights < 0).any():
            raise ArtifactError(f"{label} contain a negative target weight")

    sums = allocations.groupby("fund_name")["target_weight"].sum()
    if not np.allclose(sums, 1.0, atol=ALLOCATION_TOLERANCE, rtol=0.0):
        raise ArtifactError(
            f"latest allocations do not sum to 1 within {ALLOCATION_TOLERANCE:g}: "
            f"{sums.to_dict()}"
        )
    if holdings.groupby("fund_name")["latest_rebalance_date"].nunique().gt(1).any():
        raise ArtifactError("a fund has more than one latest rebalance date in its holdings")

    comparison = artifacts["fusion_comparison"]
    if BASE_FUND not in set(comparison["base_fund"]) or FUSED_FUND not in set(
        comparison["fused_fund"]
    ):
        raise ArtifactError("fusion_comparison.csv does not describe the expected fund pair")
    if "sharpe_ratio" not in set(comparison["metric"]):
        raise ArtifactError("fusion_comparison.csv is missing the Sharpe ratio row")

    sensitivity = artifacts["fusion_sensitivity"]
    declared = sensitivity.loc[sensitivity["is_declared_specification"], "tilt_strength"]
    if len(declared) != 1 or not np.isclose(float(declared.iloc[0]), DECLARED_TILT_STRENGTH):
        raise ArtifactError(
            f"the declared sentiment tilt is no longer {DECLARED_TILT_STRENGTH}"
        )

    # The FinVADER scenario is a research comparison. It must never reach the published
    # fund universe, so the guard is on the artifacts rather than on the view code.
    for name in ("fact_sheet", "fund_returns", "holdings", "allocations", "diagnostics"):
        if RESEARCH_SCENARIO_FUND in set(artifacts[name]["fund_name"]):
            raise ArtifactError(
                f"the FinVADER research scenario appears in '{name}'; it is a robustness "
                "study, not one of the published funds"
            )

    diagnostics_health = _validate_diagnostics(artifacts["diagnostics"])

    model_comparison = artifacts["model_comparison"]
    if len(model_comparison) != 1:
        raise ArtifactError(
            f"sentiment_model_comparison.csv must hold exactly one row; found "
            f"{len(model_comparison)}"
        )
    if int(model_comparison["aligned_headline_rows"].iloc[0]) != ALIGNED_HEADLINES:
        raise ArtifactError(
            "the model comparison was not run over the "
            f"{ALIGNED_HEADLINES:,} aligned headlines the published index uses"
        )
    finvader_fusion = artifacts["finvader_fusion"]
    if "sharpe_ratio" not in set(finvader_fusion["metric"]):
        raise ArtifactError("finvader_fusion_comparison.csv is missing the Sharpe ratio row")

    sentiment_link_health = _validate_sentiment_link(artifacts, funds, returns)
    briefing_health = _validate_briefings(artifacts["briefings"], artifacts["briefing_dates"])

    equity_live = fact_sheet[fact_sheet["asset_family"] == "Equity"].iloc[0]
    crypto_live = fact_sheet[fact_sheet["asset_family"] == CRYPTO_LABEL].iloc[0]
    return {
        "funds": len(funds),
        "families": len(fact_sheet["asset_family"].unique()),
        "methods": len(fact_sheet["method"].unique()),
        "return_observations": len(returns),
        "published_holdings": len(holdings),
        "sentiment_observations": len(sentiment),
        "sectors": sentiment["sector"].nunique(),
        "equity_live": (equity_live["live_start_date"], equity_live["live_end_date"]),
        "crypto_live": (crypto_live["live_start_date"], crypto_live["live_end_date"]),
        "latest_rebalance": fact_sheet["latest_rebalance_date"].max(),
        "sentiment_end": sentiment["date"].max(),
        "max_allocation_error": float((sums - 1.0).abs().max()),
        **diagnostics_health,
        **sentiment_link_health,
        **briefing_health,
    }


def _validate_briefings(events: pd.DataFrame, dates: pd.DataFrame) -> dict[str, object]:
    """The briefing artifacts must describe a programme the app can trust.

    Every published event is a prototype, so the status text is checked on every
    row: a briefing that lost its disclosure is worse than no briefing.
    """
    if len(dates) != BRIEFING_DATES_EXPECTED:
        raise ArtifactError(
            f"'market_mood_briefing_dates.csv' holds {len(dates)} dates, expected "
            f"{BRIEFING_DATES_EXPECTED}"
        )
    if dates["briefing_date"].duplicated().any():
        raise ArtifactError("'market_mood_briefing_dates.csv' repeats a briefing date")
    if not set(dates["availability"]) <= {"available", "unavailable"}:
        raise ArtifactError("a briefing date has an unknown availability value")
    if (dates["prototype_status"] != BRIEFING_PROTOTYPE_STATUS).any():
        raise ArtifactError("a briefing date is missing the prototype disclosure")

    if len(events):
        if (events["prototype_status"] != BRIEFING_PROTOTYPE_STATUS).any():
            raise ArtifactError("a briefing event is missing the prototype disclosure")
        if events.duplicated(["briefing_date", "event_rank"]).any():
            raise ArtifactError("'market_mood_briefings.csv' repeats a (date, rank) key")
        for column in ("event_summary", "source_url", "ticker", "sector"):
            if events[column].astype(str).str.strip().eq("").any():
                raise ArtifactError(f"a briefing event has a blank {column}")
        if not events["source_url"].astype(str).str.lower().str.startswith(
                ("http://", "https://")).all():
            raise ArtifactError("a briefing event has a source link that is not http(s)")
        unknown = sorted(set(events["briefing_date"]) - set(dates["briefing_date"]))
        if unknown:
            raise ArtifactError(f"briefing events reference unlisted date(s): {unknown}")

    for _, row in dates.iterrows():
        block = events[events["briefing_date"] == row["briefing_date"]]
        declared = int(row["event_count"])
        if len(block) != declared:
            raise ArtifactError(
                f"{row['briefing_date']:%Y-%m-%d} declares {declared} event(s) but carries "
                f"{len(block)}"
            )
        if declared > MAX_BRIEFING_EVENTS:
            raise ArtifactError(
                f"{row['briefing_date']:%Y-%m-%d} carries {declared} events; the lightweight "
                f"briefing publishes at most {MAX_BRIEFING_EVENTS}"
            )
        if (row["availability"] == "available") != (declared > 0):
            raise ArtifactError(
                f"{row['briefing_date']:%Y-%m-%d} availability does not match its event count"
            )
        if declared and sorted(block["event_count"].unique()) != [declared]:
            raise ArtifactError(f"{row['briefing_date']:%Y-%m-%d} disagrees on its event count")
        if declared and sorted(block["event_rank"]) != list(range(1, declared + 1)):
            raise ArtifactError(f"{row['briefing_date']:%Y-%m-%d} event ranks are not 1..n")
        if row["availability"] == "unavailable" and not str(row["unavailable_reason"]).strip():
            raise ArtifactError(
                f"{row['briefing_date']:%Y-%m-%d} is unavailable without a stated reason"
            )
    return {
        "briefing_dates_total": len(dates),
        "briefing_dates_available": int((dates["availability"] == "available").sum()),
        "briefing_events": len(events),
        "briefing_max_events": int(dates["event_count"].max()),
    }


def read_artifacts(root: pathlib.Path = ROOT) -> AppArtifacts:
    """Read and validate every artifact. Pure: no Streamlit, no writes."""
    frames = {name: _read_one(name, root) for name in _SPEC}
    health = validate(frames)
    return AppArtifacts(**frames, health=health)


def load_artifacts() -> AppArtifacts:
    """Cached entry point for the app. Falls back to a direct read off-runtime."""
    import streamlit as st

    @st.cache_data(show_spinner="Loading fund evidence...")
    def _cached() -> AppArtifacts:
        return read_artifacts()

    return _cached()


__all__ = [
    "ADVANCED_METHOD",
    "ALIGNED_HEADLINES",
    "ALLOCATION_TOLERANCE",
    "BASELINE_MODEL",
    "BASELINE_MODEL_ROLE",
    "BASE_FUND",
    "BRIEFING_DATES_EXPECTED",
    "BRIEFING_PROTOTYPE_STATUS",
    "CALENDAR_AWARE_APPLIED_TO_PROJECT_B",
    "CALENDAR_AWARE_FACTOR_FORMULA",
    "CLEANED_HEADLINES",
    "CONTRAST_ANALYSIS_STATUS",
    "CONTRAST_BOOTSTRAP_BLOCK_LENGTH",
    "CONTRAST_BOOTSTRAP_REPLICATIONS",
    "CONTRAST_LIVE_DATES_EXCLUDED",
    "CONTRAST_RANDOM_SEED",
    "CORE_METHODS",
    "CRYPTO_LABEL",
    "DECLARED_TILT_STRENGTH",
    "EQUITY_CALENDAR_FAMILIES",
    "EXPECTED_DIAGNOSTIC_ROWS",
    "EXPECTED_FUNDS",
    "EXPECTED_MAX_SHARPE_ROWS",
    "EXPECTED_MAX_SHARPE_ROWS_PER_FAMILY",
    "FAMILIES",
    "FUSED_FUND",
    "HOLDING_PRESENTATION_TOLERANCE",
    "MAX_BRIEFING_EVENTS",
    "METHOD_ORDER",
    "MODEL_ACCURACY_IS_TESTABLE",
    "MOOD_STATES",
    "MOOD_WARMUP_OBSERVATIONS",
    "OBJECTIVE_FALLBACK",
    "OBJECTIVE_NORMAL",
    "PRODUCT_AUDIENCE",
    "PRODUCT_NAME",
    "PRODUCT_SLUG",
    "PRODUCT_TAGLINE",
    "RESEARCH_MODEL",
    "RESEARCH_MODEL_ROLE",
    "RESEARCH_SCENARIO_FUND",
    "RETURN_ONLY_FUNDS",
    "ROLLING_WINDOW",
    "ROOT",
    "SENTIMENT_CATEGORIES",
    "SENTIMENT_CONNECTION_COUNTS",
    "SENTIMENT_FUND_ARTIFACTS",
    "SENTIMENT_IDENTITY_ARTIFACTS",
    "SENTIMENT_LINK_KEYS",
    "SENTIMENT_LINK_SHAPES",
    "SENTIMENT_RESEARCH_SCENARIOS",
    "SENTIMENT_TILTED_FUNDS",
    "UNASSIGNABLE_HEADLINES",
    "AppArtifacts",
    "ArtifactError",
    "load_artifacts",
    "read_artifacts",
    "validate",
]
