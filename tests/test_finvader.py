"""Tests for the FinVADER robustness study.

The study is a research comparison, so the tests carry two burdens beyond the usual
correctness checks: they must prove the published results were not disturbed, and they
must prove the study is not quietly claiming more than the data supports.

The analysers are session-scoped: building FinVADER reads two JSON lexicons and NLTK's
own, which is wasteful to repeat 30 times.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from src import finvader_compat as fvc
from src import finvader_study as study
from src import fusion, sentiment

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "results" / "data"
TABLES_DIR = ROOT / "results" / "tables"


@pytest.fixture(scope="module")
def vader():
    return sentiment.load_vader_analyser()


@pytest.fixture(scope="module")
def finvader():
    return fvc.build_finvader_analyser()


@pytest.fixture(scope="module")
def comparison_row() -> pd.Series:
    return pd.read_csv(TABLES_DIR / "sentiment_model_comparison.csv").iloc[0]


# ---------------------------------------------------------------------------
# 1. Analyser construction and lexicon precedence
# ---------------------------------------------------------------------------

def test_vendored_lexicons_are_the_published_sizes():
    sentibignomics = fvc.load_vendored_lexicon(
        fvc.SENTIBIGNOMICS_PATH, fvc.EXPECTED_SENTIBIGNOMICS_TERMS
    )
    henry = fvc.load_vendored_lexicon(fvc.HENRY_PATH, fvc.EXPECTED_HENRY_TERMS)
    # The published lists are "about 7,300" and "189 words from earnings releases".
    assert len(sentibignomics) == 7_295
    assert len(henry) == 189
    assert all(isinstance(v, float) for v in sentibignomics.values())


def test_a_modified_lexicon_is_rejected(tmp_path):
    path = tmp_path / "short.json"
    path.write_text(json.dumps({"good": 0.5}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="has been modified"):
        fvc.load_vendored_lexicon(path, expected_terms=999)


def test_missing_lexicon_names_the_provenance_file(tmp_path):
    with pytest.raises(RuntimeError, match="PROVENANCE"):
        fvc.load_vendored_lexicon(tmp_path / "absent.json", expected_terms=1)


def test_lexicon_precedence_is_vader_then_sentibignomics_then_henry(vader, finvader):
    """Henry overwrites SentiBigNomics, and both overwrite base VADER."""
    sentibignomics = fvc.load_vendored_lexicon(
        fvc.SENTIBIGNOMICS_PATH, fvc.EXPECTED_SENTIBIGNOMICS_TERMS
    )
    henry = fvc.load_vendored_lexicon(fvc.HENRY_PATH, fvc.EXPECTED_HENRY_TERMS)
    shared = sorted(set(sentibignomics) & set(henry))
    assert shared, "the two lists must overlap for precedence to be testable"

    for term in shared:
        assert finvader.lexicon[term] == pytest.approx(henry[term]), term
        # And Henry's raw value is NOT the 0.1-scaled SentiBigNomics value.
        scaled = sentibignomics[term] * fvc.SENTIBIGNOMICS_SCALE
        if henry[term] != scaled:
            assert finvader.lexicon[term] != pytest.approx(scaled)

    only_sentibignomics = sorted(set(sentibignomics) - set(henry) - set(vader.lexicon))
    for term in only_sentibignomics[:200]:
        expected = sentibignomics[term] * fvc.SENTIBIGNOMICS_SCALE
        assert finvader.lexicon[term] == pytest.approx(expected), term


def test_sentibignomics_is_scaled_but_henry_is_not(finvader):
    """The 0.1 constant is applied at build time, not baked into the vendored file."""
    raw = json.loads(fvc.SENTIBIGNOMICS_PATH.read_text(encoding="utf-8"))
    assert max(abs(v) for v in raw.values()) <= 1.0, "vendored values must be unscaled"
    henry = json.loads(fvc.HENRY_PATH.read_text(encoding="utf-8"))
    assert max(abs(v) for v in henry.values()) > 1.0, "Henry's values run beyond +/-1"


def test_finvader_lexicon_strictly_extends_vader(vader, finvader):
    assert set(finvader.lexicon) > set(vader.lexicon)
    assert len(finvader.lexicon) > len(vader.lexicon)


# ---------------------------------------------------------------------------
# 2. The published reference behaviour
# ---------------------------------------------------------------------------

def test_six_classroom_headlines_reproduce_week9_behaviour(vader, finvader):
    """The published reference comparison, reproduced by the compatible build.

    These are the qualitative results the lecture reads off the six headlines: the
    finance word lists move the earnings and guidance headlines a long way, and they
    give a non-zero reading to two headlines plain VADER scores at exactly zero.
    """
    frame = study.classroom_headline_check(vader, finvader)
    assert list(frame["headline"]) == list(fvc.CLASSROOM_HEADLINES)

    scores = dict(zip(frame["headline"], frame["finvader_compound"], strict=True))
    vader_scores = dict(zip(frame["headline"], frame["vader_compound"], strict=True))

    beats = "Nvidia beats earnings, shares surge to a record high"
    warning = "Management issues a profit warning and cuts guidance"
    hawkish = "The central bank sounded hawkish at today's meeting"
    probe = "Regulators launch a probe into accounting practices"

    # Direction is preserved and amplified where the finance vocabulary is decisive.
    assert vader_scores[beats] > 0 and scores[beats] > vader_scores[beats]
    assert vader_scores[warning] < 0 and scores[warning] < vader_scores[warning]
    # Two headlines plain VADER cannot read at all become non-zero.
    assert vader_scores[hawkish] == 0.0 and scores[hawkish] != 0.0
    assert vader_scores[probe] == 0.0 and scores[probe] != 0.0
    # "hawkish" is a negative signal in the finance lists.
    assert scores[hawkish] < 0.0


def test_classroom_headlines_match_the_saved_artifact(vader, finvader):
    saved = pd.read_csv(TABLES_DIR / "finvader_headline_examples.csv")
    rebuilt = study.classroom_headline_check(vader, finvader)
    assert list(saved["headline"]) == list(rebuilt["headline"])
    for column in ("vader_compound", "finvader_compound"):
        assert np.allclose(saved[column], rebuilt[column], rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Scoring: raw text preservation, bounds, finiteness
# ---------------------------------------------------------------------------

def _panel() -> pd.DataFrame:
    return pd.DataFrame({
        "trading_date": pd.to_datetime(
            ["2021-01-04", "2021-01-04", "2021-01-05", "2021-01-05"]
        ),
        "ticker": ["AAA", "BBB", "AAA", "BBB"],
        "sector": ["Tech", "Tech", "Tech", "Tech"],
        "title": [
            "Profits SURGE!! Guidance raised, margins expand",
            "not good, and the outlook is not strong",
            "Regulators launch a probe into accounting practices",
            "Shares plunge as the company slashes its dividend",
        ],
    })


def test_raw_headline_text_is_preserved_exactly(vader, finvader):
    """No lowercasing, no punctuation stripping, no stop-word removal."""
    panel = _panel()
    original = list(panel["title"])
    scored = study.score_both_models(panel, vader, finvader)
    assert list(scored["title"]) == original
    assert list(panel["title"]) == original, "the input frame must not be mutated"


def test_casing_and_punctuation_change_the_score(finvader):
    """Proof the text really is reaching the model unaltered."""
    loud = finvader.polarity_scores("Profits SURGE!!")["compound"]
    quiet = finvader.polarity_scores("profits surge")["compound"]
    assert loud != quiet
    assert abs(loud) > abs(quiet)


def test_negation_survives_to_the_model(finvader):
    assert finvader.polarity_scores("not good")["compound"] < 0
    assert finvader.polarity_scores("good")["compound"] > 0


def test_scores_are_finite_and_within_bounds(vader, finvader):
    scored = study.score_both_models(_panel(), vader, finvader)
    low, high = sentiment.SENTIMENT_BOUNDS
    for column in (study.VADER_COLUMN, study.FINVADER_COLUMN):
        values = scored[column].to_numpy(dtype=float)
        assert np.isfinite(values).all()
        assert values.min() >= low and values.max() <= high


def test_scoring_distinct_titles_matches_per_row_scoring(vader, finvader):
    """The distinct-title shortcut must return exactly what per-row scoring returns."""
    panel = _panel()
    duplicated = pd.concat([panel, panel.assign(ticker="CCC")], ignore_index=True)
    scored = study.score_both_models(duplicated, vader, finvader)
    for _, row in scored.iterrows():
        assert row[study.VADER_COLUMN] == vader.polarity_scores(row["title"])["compound"]
        assert row[study.FINVADER_COLUMN] == finvader.polarity_scores(row["title"])["compound"]


def test_missing_title_is_rejected(vader, finvader):
    panel = _panel()
    panel.loc[0, "title"] = None
    with pytest.raises(ValueError, match="missing title"):
        study.score_both_models(panel, vader, finvader)


def test_missing_column_is_rejected(vader, finvader):
    with pytest.raises(ValueError, match="missing required column"):
        study.score_both_models(_panel().drop(columns=["sector"]), vader, finvader)


# ---------------------------------------------------------------------------
# 4. Model comparison arithmetic
# ---------------------------------------------------------------------------

def _hand_built() -> pd.DataFrame:
    """Six rows whose comparison statistics can be checked by hand."""
    return pd.DataFrame({
        "title": [f"h{i}" for i in range(6)],
        study.VADER_COLUMN:    [0.0, 0.0, 0.5, -0.5, 0.4, 0.0],
        study.FINVADER_COLUMN: [0.0, 0.3, 0.5, 0.2, -0.4, 0.01],
    })


def test_model_comparison_counts_are_correct():
    result = study.model_comparison(_hand_built())
    assert result["aligned_headline_rows"] == 6
    assert result["distinct_titles"] == 6
    # VADER zeros: rows 0, 1, 5 -> 3 of 6.
    assert result["vader_exact_zero"] == 3
    assert result["vader_exact_zero_pct"] == pytest.approx(50.0)
    # FinVADER zeros: row 0 only. Percentages are rounded to 4 dp by the module.
    assert result["finvader_exact_zero"] == 1
    assert result["finvader_exact_zero_pct"] == pytest.approx(round(100 / 6, 4))
    # Changed: rows 1, 3, 4, 5 -> 4 of 6.
    assert result["scores_changed"] == 4
    # VADER zero -> FinVADER non-zero: rows 1 and 5.
    assert result["vader_zero_finvader_nonzero"] == 2
    # Both non-zero: rows 2, 3, 4. Sign flips among them: rows 3 and 4.
    assert result["both_nonzero_rows"] == 3
    assert result["sign_flips_both_nonzero"] == 2


def test_sign_flips_are_reported_against_both_denominators():
    """Same numerator, two denominators; each key must name the one it uses."""
    result = study.model_comparison(_hand_built())
    # 2 flips out of 6 aligned rows = 33.3333%.
    assert result["sign_flips_both_nonzero_pct_of_all_rows"] == pytest.approx(
        round(200 / 6, 4)
    )
    # 2 flips out of the 3 both-non-zero rows = 66.6667%.
    assert result["sign_flips_pct_of_both_nonzero"] == pytest.approx(round(200 / 3, 4))
    # The subset rate must exceed the all-rows rate whenever any row is zero.
    assert (result["sign_flips_pct_of_both_nonzero"]
            > result["sign_flips_both_nonzero_pct_of_all_rows"])


def test_sign_flip_subset_rate_is_nan_when_no_row_qualifies():
    frame = pd.DataFrame({
        "title": ["a", "b"],
        study.VADER_COLUMN: [0.0, 0.0],
        study.FINVADER_COLUMN: [0.2, 0.0],
    })
    result = study.model_comparison(frame)
    assert result["both_nonzero_rows"] == 0
    assert result["sign_flips_both_nonzero"] == 0
    assert np.isnan(result["sign_flips_pct_of_both_nonzero"])


def test_saved_comparison_carries_both_sign_flip_denominators(comparison_row):
    """The published values: 7,752 flips = 5.28% of all rows, 10.48% of the subset."""
    flips = comparison_row["sign_flips_both_nonzero"]
    rows = comparison_row["aligned_headline_rows"]
    subset = comparison_row["both_nonzero_rows"]

    assert comparison_row["sign_flips_both_nonzero_pct_of_all_rows"] == pytest.approx(
        round(100.0 * flips / rows, 4)
    )
    assert comparison_row["sign_flips_pct_of_both_nonzero"] == pytest.approx(
        round(100.0 * flips / subset, 4)
    )
    # The two rates are materially different, which is why the wording matters.
    assert comparison_row["sign_flips_pct_of_both_nonzero"] > (
        1.5 * comparison_row["sign_flips_both_nonzero_pct_of_all_rows"]
    )


def test_model_comparison_docstring_names_both_denominators():
    """The docstring previously mislabelled the all-rows rate as a subset rate."""
    doc = study.model_comparison.__doc__
    assert "sign_flips_both_nonzero_pct_of_all_rows" in doc
    assert "sign_flips_pct_of_both_nonzero" in doc


def test_model_comparison_means_and_differences():
    frame = _hand_built()
    result = study.model_comparison(frame)
    assert result["vader_mean_compound"] == pytest.approx(frame[study.VADER_COLUMN].mean())
    assert result["finvader_mean_compound"] == pytest.approx(
        frame[study.FINVADER_COLUMN].mean()
    )
    difference = frame[study.FINVADER_COLUMN] - frame[study.VADER_COLUMN]
    assert result["mean_absolute_score_difference"] == pytest.approx(difference.abs().mean())
    assert result["max_absolute_score_difference"] == pytest.approx(difference.abs().max())


def test_negligible_new_score_diagnostic():
    """Newly non-zero scores are split by whether they carry usable tone."""
    result = study.model_comparison(_hand_built())
    # Newly non-zero are 0.3 (row 1) and 0.01 (row 5); only 0.01 is below 0.05.
    assert result["new_nonzero_below_negligible"] == 1
    assert result["new_nonzero_below_negligible_pct"] == pytest.approx(50.0)
    assert result["new_nonzero_median_absolute_score"] == pytest.approx(0.155)


def test_model_comparison_carries_the_accuracy_caveat():
    result = study.model_comparison(_hand_built())
    caveat = result["accuracy_note"].lower()
    assert "coverage" in caveat
    assert "not evidence of improved accuracy" in caveat
    assert "no labelled headlines" in caveat


def test_model_comparison_rejects_an_empty_frame():
    with pytest.raises(ValueError, match="no scored headlines"):
        study.model_comparison(_hand_built().iloc[0:0])


def test_saved_comparison_reconciles_with_the_published_vader_baseline(comparison_row):
    """The VADER half of the study must equal the published sentiment diagnostics."""
    published = pd.read_csv(TABLES_DIR / "sentiment_diagnostics.csv").iloc[0]
    assert comparison_row["aligned_headline_rows"] == published["scored_headlines"]
    assert comparison_row["vader_exact_zero"] == published["headlines_scored_exactly_zero"]
    assert comparison_row["vader_mean_compound"] == pytest.approx(
        published["headline_score_mean"], rel=0.0, abs=1e-12
    )


def test_saved_comparison_records_licensing_and_provenance(comparison_row):
    assert comparison_row["finvader_version"] == "1.0.4"
    assert comparison_row["finvader_license"] == "Apache-2.0"
    assert "github.com/PetrKorab/FinVADER" in comparison_row["finvader_source_url"]
    assert comparison_row["finvader_archive_sha256"] == fvc.FINVADER_ARCHIVE_SHA256
    assert bool(comparison_row["vendored_material_is_third_party"]) is True


def test_finvader_reduces_exact_zeros_materially(comparison_row):
    assert comparison_row["finvader_exact_zero_pct"] < comparison_row["vader_exact_zero_pct"]
    assert comparison_row["exact_zero_reduction_pct_points"] > 20.0


# ---------------------------------------------------------------------------
# 5. Sector aggregation: ticker-equal weighting, neutral fill, lag
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def finvader_index() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sector_sentiment_index_finvader.csv", parse_dates=["date"])


def test_finvader_index_uses_the_published_schema(finvader_index):
    published = pd.read_csv(DATA_DIR / "sector_sentiment_index.csv", parse_dates=["date"])
    assert list(finvader_index.columns) == list(published.columns)
    assert list(finvader_index.columns) == sentiment.SECTOR_INDEX_COLUMNS
    assert len(finvader_index) == len(published)


def test_finvader_index_shares_the_baseline_coverage(finvader_index):
    """Changing the model changes scores, never which ticker-days had news."""
    published = pd.read_csv(DATA_DIR / "sector_sentiment_index.csv", parse_dates=["date"])
    keys = ["date", "sector"]
    merged = finvader_index.merge(published, on=keys, suffixes=("_fin", "_pub"))
    assert len(merged) == len(published)
    for column in ("headline_count", "tickers_with_news", "total_tickers"):
        assert (merged[f"{column}_fin"] == merged[f"{column}_pub"]).all(), column
    assert np.allclose(merged["coverage_rate_fin"], merged["coverage_rate_pub"], rtol=0.0)


def test_finvader_index_is_ticker_equal_weighted():
    """The sector index is the unweighted mean across tickers, not headline-weighted."""
    grid = pd.DataFrame({
        "trading_date": pd.to_datetime(["2021-01-04"] * 3),
        "ticker": ["AAA", "BBB", "CCC"],
        "sector": ["Tech"] * 3,
        # AAA carries 40 headlines, the others 1 each. A headline-weighted mean would
        # be ~0.98; the equal-weighted mean is exactly 0.4.
        "sentiment": [1.0, 0.1, 0.1],
        "headline_count": [40, 1, 1],
        "has_news": [True, True, True],
    })
    index = sentiment.sector_sentiment_index(grid)
    assert index["raw_sentiment_index"].iloc[0] == pytest.approx(0.4)


def test_no_news_ticker_days_are_neutral_filled():
    ticker_day = pd.DataFrame({
        "trading_date": pd.to_datetime(["2021-01-04"]),
        "ticker": ["AAA"],
        "sector": ["Tech"],
        "sentiment": [0.8],
        "headline_count": [2],
        "has_news": [True],
    })
    calendar = pd.DatetimeIndex(["2021-01-04", "2021-01-05"])
    sector_map = pd.Series({"AAA": "Tech", "BBB": "Tech"})
    grid = sentiment.complete_ticker_day_grid(ticker_day, calendar, sector_map)

    assert len(grid) == 4
    filled = grid[~grid["has_news"]]
    assert len(filled) == 3
    assert (filled["sentiment"] == sentiment.NEUTRAL_FILL).all()
    assert (filled["headline_count"] == 0).all()
    # A neutral fill must stay distinguishable from a genuine zero score.
    assert set(grid.columns) >= {"has_news", "headline_count"}


def test_finvader_index_lag_is_the_previous_trading_date(finvader_index):
    audit = sentiment.lag_audit(finvader_index)
    assert audit["lag_mismatches"] == 0
    assert audit["same_day_leaks"] == 0
    # One missing lagged value per sector at the very start, and no more.
    assert audit["missing_lagged_values"] == audit["sectors"]


def test_finvader_lagged_value_equals_the_previous_raw_value(finvader_index):
    """Checked directly off the artifact, independent of lag_audit."""
    ordered = finvader_index.sort_values(["sector", "date"])
    expected = ordered.groupby("sector")["raw_sentiment_index"].shift(1)
    assert np.allclose(
        ordered["lagged_sentiment_index"].to_numpy(dtype=float),
        expected.to_numpy(dtype=float),
        rtol=0.0, atol=1e-12, equal_nan=True,
    )


def test_finvader_signal_frame_never_exposes_same_day_sentiment(finvader_index):
    signal = fusion.prepare_signal_frame(finvader_index)
    assert study.FINVADER_COLUMN not in signal.columns
    for column in fusion.CONTEMPORANEOUS_COLUMNS:
        assert column not in signal.columns


# ---------------------------------------------------------------------------
# 6. The fusion research scenario
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fusion_table() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "finvader_fusion_comparison.csv")


def test_scenario_uses_the_declared_specification(fusion_table):
    """No parameter was re-chosen after seeing the FinVADER result."""
    assert (fusion_table["tilt_strength"] == fusion.TILT_STRENGTH).all()
    assert (fusion_table["signal_window_days"] == fusion.SIGNAL_WINDOW).all()
    assert fusion_table["tuning_note"].str.contains("re-chosen").all()
    assert fusion_table["tuning_note"].str.contains("declared 0.25").all()


def test_scenario_is_labelled_non_investable(fusion_table):
    assert fusion_table["scenario_status"].str.contains("non-investable").all()
    assert fusion_table["scenario_status"].str.contains(
        "not one of the published investable funds").all()
    assert fusion_table["scenario_status"].str.contains("not offered").all()


# A count in a published string goes stale the moment the shelf changes size, and an
# ordinal invites the reader to count the scenario as a fund. Neither belongs here.
STALE_SCENARIO_PHRASES = ("ten published funds", "one of the ten", "eleventh",
                          "fourteenth", "ten funds")


def test_scenario_status_carries_no_fund_count_or_ordinal(fusion_table, comparison_row):
    statuses = [*fusion_table["scenario_status"], str(comparison_row["scenario_status"])]
    for status in statuses:
        lowered = status.lower()
        for phrase in STALE_SCENARIO_PHRASES:
            assert phrase not in lowered, phrase
    assert str(comparison_row["scenario_status"]) == study.NOT_INVESTABLE_NOTE
    assert set(fusion_table["scenario_status"]) == {study.NOT_INVESTABLE_NOTE}


def test_the_research_module_states_no_fund_count():
    """The source strings feed the published CSVs, so they are audited too."""
    for name in ("src/finvader_study.py", "scripts/run_finvader_study.py"):
        lowered = (ROOT / name).read_text(encoding="utf-8").lower()
        for phrase in STALE_SCENARIO_PHRASES:
            assert phrase not in lowered, f"{name}: {phrase}"


def test_scenario_reports_zero_leakage(comparison_row):
    assert comparison_row["audit_index_lag_mismatches"] == 0
    assert comparison_row["audit_index_same_day_leaks"] == 0
    assert comparison_row["audit_rebalances_using_same_day_raw_sentiment"] == 0
    assert bool(comparison_row["audit_latest_raw_sentiment_always_before_rebalance"]) is True


def test_scenario_compares_against_the_published_fund_values(fusion_table):
    """The base and VADER columns must be the published numbers, not re-derived ones."""
    metrics = pd.read_csv(TABLES_DIR / "performance_metrics.csv")
    base = metrics.loc[metrics["fund_name"] == study.PUBLISHED_BASE_FUND].iloc[0]
    fused = metrics.loc[metrics["fund_name"] == study.PUBLISHED_FUSION_FUND].iloc[0]
    indexed = fusion_table.set_index("metric")
    for metric, _ in fusion.COMPARISON_METRICS:
        assert indexed.loc[metric, "published_base"] == pytest.approx(
            base[metric], rel=0.0, abs=1e-12
        )
        assert indexed.loc[metric, "published_vader_fusion"] == pytest.approx(
            fused[metric], rel=0.0, abs=1e-12
        )


def test_scenario_differences_are_internally_consistent(fusion_table):
    for _, row in fusion_table.iterrows():
        assert row["finvader_minus_base"] == pytest.approx(
            row["finvader_research_scenario"] - row["published_base"], rel=0.0, abs=1e-12
        )
        assert row["finvader_minus_vader_fusion"] == pytest.approx(
            row["finvader_research_scenario"] - row["published_vader_fusion"],
            rel=0.0, abs=1e-12,
        )


def test_the_required_conclusion_holds_in_the_artifact(fusion_table):
    """The stated interpretation must be what the numbers actually say."""
    indexed = fusion_table.set_index("metric")
    sharpe = indexed.loc["sharpe_ratio"]
    returns = indexed.loc["annualised_return"]
    turnover = indexed.loc["average_turnover"]

    # 1. FinVADER still underperforms the untilted base fund.
    assert sharpe["finvader_research_scenario"] < sharpe["published_base"]
    assert returns["finvader_research_scenario"] < returns["published_base"]
    # 2. It does better than the published VADER tilt on return and Sharpe.
    assert sharpe["finvader_research_scenario"] > sharpe["published_vader_fusion"]
    assert returns["finvader_research_scenario"] > returns["published_vader_fusion"]
    # 3. And it turns over more than both.
    assert turnover["finvader_research_scenario"] > turnover["published_vader_fusion"]
    assert turnover["finvader_research_scenario"] > turnover["published_base"]


def test_scenario_comparison_direction_labels_match_fusion(fusion_table):
    directions = dict(zip(fusion_table["metric"], fusion_table["better_direction"], strict=True))
    assert directions == dict(fusion.COMPARISON_METRICS)


# ---------------------------------------------------------------------------
# 7. The published results were not disturbed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("relative_path", [
    "results/data/fund_returns.csv",
    "results/data/fund_weights.csv",
    "results/data/sector_sentiment_index.csv",
    "results/tables/performance_metrics.csv",
    "results/tables/optimiser_diagnostics.csv",
    "results/tables/fusion_diagnostics.csv",
    "results/tables/fusion_comparison.csv",
    "results/tables/fusion_sensitivity.csv",
    "results/tables/sentiment_diagnostics.csv",
])
def test_locked_artifact_still_exists_and_is_readable(relative_path):
    frame = pd.read_csv(ROOT / relative_path)
    assert not frame.empty


def test_the_published_index_is_still_the_vader_one():
    """sector_sentiment_index.csv must remain the VADER artifact, not be overwritten."""
    published = pd.read_csv(DATA_DIR / "sector_sentiment_index.csv")
    finvader_index = pd.read_csv(DATA_DIR / "sector_sentiment_index_finvader.csv")
    diagnostics = pd.read_csv(TABLES_DIR / "sentiment_diagnostics.csv").iloc[0]

    # The published index reconciles with the published VADER diagnostics.
    assert len(published) == diagnostics["sector_day_rows"]
    # And the two indices are genuinely different series.
    assert not np.allclose(
        published["raw_sentiment_index"], finvader_index["raw_sentiment_index"], rtol=0.0
    )


@pytest.mark.parametrize("relative_path", [
    "results/data/fund_returns.csv",
    "results/data/fund_weights.csv",
    "results/tables/performance_metrics.csv",
    "results/tables/current_fund_holdings.csv",
    "results/tables/latest_fund_allocations.csv",
    "results/tables/fund_fact_sheet_summary.csv",
])
def test_research_scenario_is_absent_from_every_published_artifact(relative_path):
    frame = pd.read_csv(ROOT / relative_path)
    assert study.RESEARCH_SCENARIO_FUND not in set(frame["fund_name"])
    assert not frame["fund_name"].str.contains("FinVADER", case=False).any()
    assert not frame["fund_name"].str.contains("Research", case=False).any()


def test_the_published_fund_count_is_unchanged():
    metrics = pd.read_csv(TABLES_DIR / "performance_metrics.csv")
    assert len(metrics) == 13
    assert metrics["fund_name"].nunique() == 13


def test_the_eight_published_figures_still_exist():
    figures = sorted((ROOT / "results" / "figures").glob("fig0[1-8]*.png"))
    assert len(figures) == 8


def test_the_study_figure_was_written():
    figure = ROOT / "results" / "figures" / "fig09_vader_vs_finvader.png"
    assert figure.exists()
    assert figure.stat().st_size > 50_000


# ---------------------------------------------------------------------------
# 8. Licensing and provenance are declared, not assumed
# ---------------------------------------------------------------------------

def test_provenance_file_states_the_required_facts():
    text = (fvc.VENDOR_DIR / "PROVENANCE.md").read_text(encoding="utf-8")
    assert "Apache" in text
    assert "1.0.4" in text
    assert "https://github.com/PetrKorab/FinVADER" in text
    assert fvc.FINVADER_ARCHIVE_SHA256 in text
    # It must disclaim authorship of the vendored material.
    lowered = text.lower()
    assert "third-party" in lowered
    assert "not my own work" in lowered or "none of it is my own work" in lowered


def test_apache_licence_text_is_vendored():
    licence = (fvc.VENDOR_DIR / "LICENSE-Apache-2.0.txt").read_text(encoding="utf-8")
    assert "Apache License" in licence
    assert "Version 2.0" in licence
    # The upstream stub is preserved separately and honestly labelled.
    stub = (fvc.VENDOR_DIR / "LICENSE.upstream-verbatim.txt").read_text(encoding="utf-8")
    assert "Apache Software License" in stub
    assert len(stub) < len(licence)


def test_lexicon_provenance_reports_precedence_and_compatibility():
    provenance = fvc.lexicon_provenance()
    assert provenance["lexicon_precedence"] == "NLTK VADER < SentiBigNomics x 0.1 < Henry"
    assert provenance["sentibignomics_scale"] == 0.1
    assert provenance["terms_in_both_lists_henry_wins"] > 0
    note = provenance["python_compatibility_note"]
    assert "3.13" in note and "not installed" in note


def test_no_requirements_file_asks_for_the_incompatible_package():
    """The documented install path must not fail on Python 3.13."""
    for name in ("requirements.txt", "requirements-dev.txt"):
        text = (ROOT / name).read_text(encoding="utf-8").lower()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                assert "finvader" not in stripped, f"{name}: {line}"


def test_the_deployed_app_never_scores_text():
    """No app module may import the scoring machinery."""
    for name in ("app_data", "app_logic", "app_charts", "app_views"):
        source = (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8")
        assert "finvader_compat" not in source, name
        assert "finvader_study" not in source, name
        assert "nltk" not in source, name
    entrypoint = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert "nltk" not in entrypoint
