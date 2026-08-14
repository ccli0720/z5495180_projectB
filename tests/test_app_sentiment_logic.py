"""Pure logic over the seven validated sentiment-link tables.

Every function here is a reader: it selects, copies and labels, and never
recomputes a mood state, an exposure or an estimate. These tests hold it to
that - deterministic order, defensive copies, clear errors on an unknown fund,
and language that keeps `direct`, `exposure` and `none` apart.

    python -m pytest -q tests/test_app_sentiment_logic.py
"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import app_data
from src import app_logic as logic

ROOT = pathlib.Path(__file__).resolve().parent.parent
CRYPTO_FUNDS = ("Crypto Equal Weight", "Crypto Minimum Variance",
                "Crypto Risk Parity", "Crypto Maximum Sharpe")
DIRECT_FUND = "Equity Risk Parity + Sentiment"
CONTROL_FUND = "Equity Risk Parity"


@pytest.fixture(scope="module")
def data():
    for relative in ("results/tables/sentiment_fund_links.csv",
                     "results/tables/sentiment_latest_fund_exposure.csv",
                     "results/data/sentiment_market_mood_states.csv",
                     "results/tables/sentiment_mood_period_summary.csv",
                     "results/tables/sentiment_mood_period_contrast.csv"):
        if not (ROOT / relative).exists():                      # pragma: no cover
            pytest.skip(f"{relative} not built - run "
                        "scripts/build_sentiment_link_artifacts.py")
    return app_data.read_artifacts()


@pytest.fixture(scope="module")
def funds(data) -> list[str]:
    return sorted(data.fact_sheet["fund_name"].unique())


# ---------------------------------------------------------------------------
# 1. The connection
# ---------------------------------------------------------------------------

def test_every_fund_has_exactly_one_connection_record(data, funds):
    assert len(funds) == 13
    for fund in funds:
        record = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        assert record["fund_name"] == fund
        assert record["connection_class"] in logic.CONNECTION_HEADLINES


def test_the_connection_classes_split_one_eight_and_four(data, funds):
    classes = [logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
               ["connection_class"] for fund in funds]
    assert classes.count(logic.CONNECTION_DIRECT) == 1
    assert classes.count(logic.CONNECTION_EXPOSURE) == 8
    assert classes.count(logic.CONNECTION_NONE) == 4
    assert len(classes) == 13


def test_only_the_sentiment_fund_is_direct_and_sets_weights(data, funds):
    direct = [fund for fund in funds
              if logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
              ["connection_class"] == logic.CONNECTION_DIRECT]
    assert direct == [DIRECT_FUND]

    record = logic.fund_sentiment_connection(data.sentiment_fund_links, DIRECT_FUND)
    assert record["sets_weights"] is True
    assert record["relationship_headline"] == "News sentiment helps set this fund's weights."
    assert record["control_pairing"] == CONTROL_FUND
    for fund in funds:
        if fund == DIRECT_FUND:
            continue
        other = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        assert other["sets_weights"] is False


def test_an_exposure_headline_never_claims_to_set_weights(data, funds):
    for fund in funds:
        record = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        headline = record["relationship_headline"]
        if record["connection_class"] == logic.CONNECTION_EXPOSURE:
            assert headline == "News sentiment does not set this fund's weights."
            assert record["sets_weights"] is False
        elif record["connection_class"] == logic.CONNECTION_NONE:
            assert headline == "This fund has no supported news-sentiment link."


def test_the_crypto_funds_have_no_supported_link(data):
    for fund in CRYPTO_FUNDS:
        record = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        assert record["connection_class"] == logic.CONNECTION_NONE
        assert record["mapped_weight_share_latest"] == 0.0
        assert record["mapped_weight_share_max"] == 0.0
        assert record["unmapped_weight_share_latest"] == pytest.approx(1.0, abs=1e-12)
        assert not str(record["signal_name"] or "").strip() or pd.isna(record["signal_name"])
        assert record["has_overlay_scenario"] is False


def test_seven_exposure_funds_carry_a_research_scenario_name(data, funds):
    named = [fund for fund in funds
             if logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
             ["has_overlay_scenario"]]
    assert len(named) == 7
    assert DIRECT_FUND not in named
    assert CONTROL_FUND not in named        # the published control takes no overlay
    for fund in named:
        record = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        assert record["overlay_scenario_name"].startswith("[Research] ")
        assert record["overlay_scenario_name"] not in funds


def test_the_connection_preserves_every_validated_field(data):
    record = logic.fund_sentiment_connection(data.sentiment_fund_links, CONTROL_FUND)
    for column in data.sentiment_fund_links.columns:
        assert column in record
    assert record["as_of_date"] == pd.Timestamp("2023-12-01")
    assert isinstance(record["reason"], str) and record["reason"]


def test_an_unknown_fund_raises_a_clear_key_error(data):
    with pytest.raises(KeyError, match="exactly one sentiment link row"):
        logic.fund_sentiment_connection(data.sentiment_fund_links, "Ghost Fund")


def test_an_unknown_connection_class_raises(data):
    broken = data.sentiment_fund_links.copy()
    broken.loc[broken.index[0], "connection_class"] = "mystery"
    fund = broken["fund_name"].iloc[0]
    with pytest.raises(KeyError, match="unknown connection class"):
        logic.fund_sentiment_connection(broken, fund)


# ---------------------------------------------------------------------------
# 2. Latest exposure
# ---------------------------------------------------------------------------

def test_material_exposure_sums_to_one_for_every_fund(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        total = float(exposure["weight"].sum())
        assert total == pytest.approx(1.0, abs=app_data.ALLOCATION_TOLERANCE), fund


def test_mapped_exposure_matches_the_link_tables_share(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(
            data.sentiment_latest_exposure, fund, material_only=False)
        mapped = exposure.loc[exposure["is_sentiment_mapped"].astype(bool), "weight"].sum()
        record = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        assert float(mapped) == pytest.approx(
            record["mapped_weight_share_latest"], abs=app_data.ALLOCATION_TOLERANCE), fund


def test_exposure_is_sorted_by_weight_then_category(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        weights = exposure["weight"].to_numpy()
        assert (np.diff(weights) <= 1e-15).all(), fund
        for weight, group in exposure.groupby("weight", sort=False):
            assert list(group["category"]) == sorted(group["category"]), (fund, weight)


def test_a_positive_crypto_sleeve_survives_the_material_filter(data):
    exposure = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Combined Maximum Sharpe")
    crypto = exposure[exposure["category"] == "Crypto"]
    assert len(crypto) == 1
    assert float(crypto["weight"].iloc[0]) > 0
    assert crypto["coverage_label"].iloc[0] == logic.UNCOVERED_LABEL


def test_missing_signals_stay_missing_rather_than_becoming_zero(data):
    exposure = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Combined Risk Parity")
    crypto = exposure[exposure["category"] == "Crypto"]
    assert crypto["sector_signal"].isna().all()
    assert crypto["sector_rank"].isna().all()
    assert not (crypto["sector_signal"] == 0).any()
    mapped = exposure[exposure["is_sentiment_mapped"].astype(bool)]
    assert mapped["sector_signal"].notna().all()
    assert mapped["sector_rank"].notna().all()


def test_the_coverage_label_follows_the_mapped_flag(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(
            data.sentiment_latest_exposure, fund, material_only=False)
        mapped = exposure["is_sentiment_mapped"].astype(bool)
        assert (exposure.loc[mapped, "coverage_label"] == logic.COVERED_LABEL).all()
        assert (exposure.loc[~mapped, "coverage_label"] == logic.UNCOVERED_LABEL).all()


def test_material_only_false_returns_all_eleven_categories(data):
    everything = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Equity Maximum Sharpe", material_only=False)
    material = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Equity Maximum Sharpe")
    assert len(everything) == 11
    assert len(material) < len(everything)
    assert material["is_material"].astype(bool).all()


def test_an_unknown_fund_has_no_exposure(data):
    with pytest.raises(KeyError, match="no latest sentiment exposure"):
        logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, "Ghost Fund")


# ---------------------------------------------------------------------------
# 3. The latest mood
# ---------------------------------------------------------------------------

def test_the_latest_mood_is_the_last_classified_observation(data):
    record = logic.latest_market_mood(data.sentiment_mood_states)
    assert record["date"] == pd.Timestamp("2023-12-29")
    assert record["is_warmup"] is False
    assert record["mood_state"] == "low"
    assert record["relative_state_label"] == "Low relative to prior history"


def test_a_low_state_does_not_mean_a_negative_reading(data):
    """The distinction the label exists to protect.

    On 29 Dec 2023 the 20-day mood is POSITIVE and the state is `low`: the
    reading sits in the bottom third of its own prior history. Reading `low` as
    "bad news" or "negative sentiment" would be wrong.
    """
    record = logic.latest_market_mood(data.sentiment_mood_states)
    assert record["mood_20d"] > 0
    assert record["mood_state"] == "low"
    assert record["mood_20d"] < record["lower_threshold"]
    label = record["relative_state_label"].lower()
    for banned in ("good", "bad", "bullish", "bearish", "negative", "positive",
                   "buy", "sell"):
        assert banned not in label


def test_every_relative_label_speaks_only_about_prior_history():
    assert set(logic.MOOD_STATE_LABELS) == {"low", "normal", "high"}
    for label in logic.MOOD_STATE_LABELS.values():
        assert "relative to prior history" in label
        lowered = label.lower()
        for banned in ("good", "bad", "bullish", "bearish", "buy", "sell", "forecast"):
            assert banned not in lowered


def test_a_mood_table_without_a_classified_row_raises(data):
    warmup_only = data.sentiment_mood_states[data.sentiment_mood_states["is_warmup"]]
    with pytest.raises(KeyError, match="no classified"):
        logic.latest_market_mood(warmup_only)


# ---------------------------------------------------------------------------
# 4. The per-fund summary
# ---------------------------------------------------------------------------

def test_every_fund_summary_is_ordered_low_normal_high(data, funds):
    for fund in funds:
        summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        assert list(summary["mood_state"]) == ["low", "normal", "high"], fund
        assert list(summary["relative_state_label"]) == [
            logic.MOOD_STATE_LABELS[state] for state in ("low", "normal", "high")]


def test_the_summary_order_ignores_the_returns(data, funds):
    """Ordering by return would turn a description into a ranking.

    Some funds happen to have descending returns across low, normal, high; at
    least one does not, and that one proves the order comes from the mood scale
    rather than from performance.
    """
    out_of_return_order = []
    for fund in funds:
        summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        assert list(summary["mood_state"]) == ["low", "normal", "high"], fund
        returns = list(summary["annualised_mean_return"])
        if returns != sorted(returns, reverse=True):
            out_of_return_order.append(fund)
    assert out_of_return_order, "no fund distinguishes state order from return order"

    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary,
                                             out_of_return_order[0])
    returns = list(summary["annualised_mean_return"])
    assert returns != sorted(returns, reverse=True)
    assert returns != sorted(returns)
    assert list(summary["mood_state"]) == ["low", "normal", "high"]


def test_the_summary_preserves_every_validated_column(data):
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, CONTROL_FUND)
    for column in data.sentiment_mood_summary.columns:
        assert column in summary.columns
    assert summary["n_days"].sum() == 753
    assert summary["periods_per_year"].eq(252).all()


def test_a_fund_without_three_states_raises(data):
    incomplete = data.sentiment_mood_summary[
        ~((data.sentiment_mood_summary["fund_name"] == CONTROL_FUND)
          & (data.sentiment_mood_summary["mood_state"] == "high"))
    ]
    with pytest.raises(KeyError, match="expected 3 mood-period rows"):
        logic.fund_mood_period_summary(incomplete, CONTROL_FUND)
    with pytest.raises(KeyError, match="expected 3 mood-period rows"):
        logic.fund_mood_period_summary(data.sentiment_mood_summary, "Ghost Fund")


def test_a_fund_with_a_repeated_state_raises(data):
    broken = data.sentiment_mood_summary.copy()
    rows = broken.index[broken["fund_name"] == CONTROL_FUND]
    broken.loc[rows[0], "mood_state"] = broken.loc[rows[1], "mood_state"]
    with pytest.raises(KeyError, match="covers mood states"):
        logic.fund_mood_period_summary(broken, CONTROL_FUND)


# ---------------------------------------------------------------------------
# 5. The contrast
# ---------------------------------------------------------------------------

def test_every_fund_has_exactly_one_contrast_record(data, funds):
    for fund in funds:
        record = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
        assert record["fund_name"] == fund
        assert np.isfinite(record["high_minus_low_annualised"])
        assert np.isfinite(record["newey_west_se"])
        assert record["bootstrap_ci_low"] <= record["bootstrap_ci_high"]


def test_the_contrast_carries_the_research_metadata_unchanged(data):
    record = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, CONTROL_FUND)
    assert record["bootstrap_replications"] == 10_000
    assert record["bootstrap_block_length"] == 51
    assert record["random_seed"] == 20260811
    assert record["newey_west_lag"] == 6
    assert record["analysis_status"] == (
        "exploratory description, not a test of predictive power")
    for column in data.sentiment_mood_contrast.columns:
        assert column in record


def test_the_contrast_adds_no_verdict(data, funds):
    """No significance flag, no direction, no forecast - only the evidence."""
    banned = ("significant", "p_value", "pvalue", "verdict", "recommend", "signal",
              "buy", "sell", "forecast", "predict", "rank", "score", "causal")
    for fund in funds:
        record = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
        assert set(record) == set(data.sentiment_mood_contrast.columns)
        for key in record:
            assert not any(token in key.lower() for token in banned), key


def test_an_unknown_fund_has_no_contrast(data):
    with pytest.raises(KeyError, match="exactly one mood-period contrast row"):
        logic.fund_mood_period_contrast(data.sentiment_mood_contrast, "Ghost Fund")


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------

def test_no_function_mutates_its_input(data, funds):
    frames = {
        "links": data.sentiment_fund_links.copy(deep=True),
        "latest": data.sentiment_latest_exposure.copy(deep=True),
        "mood": data.sentiment_mood_states.copy(deep=True),
        "summary": data.sentiment_mood_summary.copy(deep=True),
        "contrast": data.sentiment_mood_contrast.copy(deep=True),
    }
    for fund in funds:
        logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
        logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
    logic.latest_market_mood(data.sentiment_mood_states)

    pd.testing.assert_frame_equal(data.sentiment_fund_links, frames["links"])
    pd.testing.assert_frame_equal(data.sentiment_latest_exposure, frames["latest"])
    pd.testing.assert_frame_equal(data.sentiment_mood_states, frames["mood"])
    pd.testing.assert_frame_equal(data.sentiment_mood_summary, frames["summary"])
    pd.testing.assert_frame_equal(data.sentiment_mood_contrast, frames["contrast"])


def test_editing_a_returned_frame_cannot_reach_the_source(data):
    exposure = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, CONTROL_FUND)
    before = data.sentiment_latest_exposure.copy(deep=True)
    exposure.loc[exposure.index[0], "weight"] = 99.0
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, CONTROL_FUND)
    summary.loc[summary.index[0], "n_days"] = -1
    pd.testing.assert_frame_equal(data.sentiment_latest_exposure, before)
    assert data.sentiment_mood_summary["n_days"].min() > 0


def test_repeated_calls_return_equal_results(data):
    first = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, CONTROL_FUND)
    second = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, CONTROL_FUND)
    pd.testing.assert_frame_equal(first, second)
    assert (logic.fund_sentiment_connection(data.sentiment_fund_links, CONTROL_FUND)
            == logic.fund_sentiment_connection(data.sentiment_fund_links, CONTROL_FUND))


def test_app_logic_stays_free_of_runtime_and_build_time_dependencies():
    """No Streamlit, no file access, no estimation stack.

    `to_csv_bytes` is an in-memory serialiser for a download button and reads
    nothing from disk, so the scan targets imports and real file access rather
    than the substring "to_csv".
    """
    source = (ROOT / "src" / "app_logic.py").read_text(encoding="utf-8")
    # Import lines only, and matched as whole module names: a docstring
    # continuation beginning with "from " is prose, not an import.
    imports = [line.strip() for line in source.splitlines()
               if re.match(r"^(import|from)\s+[\w.]+", line.strip())]
    banned_modules = ("streamlit", "statsmodels", "sentiment_link", "pathlib", "os", "io")
    for line in imports:
        modules = re.findall(r"^(?:import|from)\s+([\w.]+)", line)
        for module in modules:
            root = module.split(".")[0]
            assert root not in banned_modules, f"{line!r} pulls in {root}"
    # No reads from disk, and no path ever handed to a writer. The one
    # `.to_csv(index=False)` call serialises to a string for a download button,
    # which is in-memory work rather than file I/O.
    assert not re.search(r"\bpd\.read_\w+\(", source)
    assert not re.search(r"(?<![\w.])open\(", source)
    assert not re.search(r"\bPath\(", source)
    assert not re.search(r"^\s*(import|from)\s+streamlit", source, re.MULTILINE)
    for call in re.findall(r"\.to_csv\(([^)]*)\)", source):
        assert call.strip().startswith("index="), f"to_csv writes to a path: {call!r}"


def test_the_new_functions_are_exported():
    for name in ("fund_sentiment_connection", "latest_fund_sentiment_exposure",
                 "latest_market_mood", "fund_mood_period_summary",
                 "fund_mood_period_contrast", "CONNECTION_HEADLINES",
                 "MOOD_STATE_LABELS", "MOOD_STATE_ORDER", "COVERED_LABEL",
                 "UNCOVERED_LABEL"):
        assert name in logic.__all__, name
        assert hasattr(logic, name), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
