"""Tests for the Lightrade app: pure logic first, then AppTest smoke runs.

The pure-function tests carry the weight - they pin the allocation methodology,
the look-through reconstruction, and the sentiment statistics without a browser.
The AppTest section then drives every view to prove each one renders without a
Streamlit exception and shows its required content.

    python -m pytest -q tests/test_app.py
"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import app_charts as ch  # noqa: E402
from src import app_data  # noqa: E402
from src import app_logic as logic  # noqa: E402
from src import app_views as views  # noqa: E402

APP_FILE = str(ROOT / "streamlit_app.py")
# Assembled at runtime so this file never contains the retired brand literal.
RETIRED_BRAND = "signal" + "weave"
EXPECTED_FUNDS = 13
# The published shelf, read from the fact sheet so the list cannot drift.
ALL_FUNDS = sorted(app_data.read_artifacts().fact_sheet["fund_name"])


@pytest.fixture(scope="module")
def data() -> app_data.AppArtifacts:
    return app_data.read_artifacts()


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def test_artifacts_load_and_validate(data):
    assert len(data.fund_names) == EXPECTED_FUNDS
    assert len(set(data.fund_names)) == EXPECTED_FUNDS
    assert data.fund_names[0].startswith("Combined")     # canonical family order
    assert data.fund_names[-1].startswith("Crypto")
    assert app_data.FUSED_FUND in data.fund_names
    assert len(data.sectors) == 10
    assert data.health["funds"] == EXPECTED_FUNDS
    assert data.health["published_holdings"] == len(data.holdings)


def test_loader_rejects_a_missing_artifact(tmp_path):
    (tmp_path / "results" / "data").mkdir(parents=True)
    (tmp_path / "results" / "tables").mkdir(parents=True)
    with pytest.raises(app_data.ArtifactError, match="is missing"):
        app_data.read_artifacts(tmp_path)


def test_loader_rejects_a_missing_column(tmp_path, data):
    for sub in ("data", "tables"):
        (tmp_path / "results" / sub).mkdir(parents=True, exist_ok=True)
    for name, (path, _required, _dates) in app_data._SPEC.items():
        target = tmp_path / path.relative_to(app_data.ROOT)
        frame = getattr(data, name)
        if name == "fact_sheet":
            frame = frame.drop(columns=["sharpe_ratio"])
        frame.to_csv(target, index=False)
    with pytest.raises(app_data.ArtifactError, match="missing required column"):
        app_data.read_artifacts(tmp_path)


def test_validation_catches_broken_invariants(data):
    frames = {
        "fund_returns": data.fund_returns, "fact_sheet": data.fact_sheet,
        "holdings": data.holdings, "allocations": data.allocations,
        "sentiment": data.sentiment, "fusion_comparison": data.fusion_comparison,
        "fusion_sensitivity": data.fusion_sensitivity,
        "model_comparison": data.model_comparison,
        "finvader_fusion": data.finvader_fusion,
        "diagnostics": data.diagnostics,
        # validate() covers the whole artifact set, so the fixture carries it all.
        "sentiment_fund_links": data.sentiment_fund_links,
        "sentiment_exposure_history": data.sentiment_exposure_history,
        "sentiment_latest_exposure": data.sentiment_latest_exposure,
        "sentiment_mood_states": data.sentiment_mood_states,
        "sentiment_mood_alignment": data.sentiment_mood_alignment,
        "sentiment_mood_summary": data.sentiment_mood_summary,
        "briefings": data.briefings, "briefing_dates": data.briefing_dates,
        "sentiment_mood_contrast": data.sentiment_mood_contrast,
    }
    assert app_data.validate(frames)["funds"] == EXPECTED_FUNDS

    dropped = dict(frames, fact_sheet=data.fact_sheet.iloc[:-1])
    with pytest.raises(app_data.ArtifactError, match="expected 13 funds"):
        app_data.validate(dropped)

    duplicated = dict(frames, fund_returns=pd.concat(
        [data.fund_returns, data.fund_returns.head(1)], ignore_index=True))
    with pytest.raises(app_data.ArtifactError, match="duplicate fund/date"):
        app_data.validate(duplicated)

    dusty = data.holdings.copy()
    dusty.loc[dusty.index[0], "target_weight"] = 1e-17
    with pytest.raises(app_data.ArtifactError, match="presentation threshold"):
        app_data.validate(dict(frames, holdings=dusty))

    negative = data.allocations.copy()
    negative.loc[negative.index[0], "target_weight"] = -0.1
    with pytest.raises(app_data.ArtifactError, match="negative target weight"):
        app_data.validate(dict(frames, allocations=negative))

    short = data.allocations.copy()
    short.loc[short.index[0], "target_weight"] -= 5e-6
    with pytest.raises(app_data.ArtifactError, match="do not sum to 1"):
        app_data.validate(dict(frames, allocations=short))

    tilted = data.fusion_sensitivity.copy()
    tilted.loc[tilted["is_declared_specification"], "tilt_strength"] = 0.4
    with pytest.raises(app_data.ArtifactError, match="declared sentiment tilt"):
        app_data.validate(dict(frames, fusion_sensitivity=tilted))


def test_loading_does_not_rewrite_any_artifact(data):
    """A read is a read: no artifact changes when the app loads."""
    import hashlib

    names = [
        "results/data/fund_returns.csv", "results/data/fund_weights.csv",
        "results/data/sector_sentiment_index.csv", "results/tables/performance_metrics.csv",
        "results/tables/optimiser_diagnostics.csv", "results/tables/fusion_diagnostics.csv",
        "results/tables/fusion_comparison.csv", "results/tables/fusion_sensitivity.csv",
        "results/tables/sentiment_diagnostics.csv",
    ]
    before = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}
    app_data.read_artifacts()
    after = {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}
    assert before == after
    del data


# ---------------------------------------------------------------------------
# Display-ready selection
# ---------------------------------------------------------------------------

def test_filter_funds_and_display_labels(data):
    equity = logic.filter_funds(data.fact_sheet, ["Equity"])
    assert len(equity) == 5                                # 4 base + 1 tilted
    assert set(equity["asset_family"]) == {"Equity"}
    assert len(logic.filter_funds(data.fact_sheet, None)) == EXPECTED_FUNDS

    labelled = logic.display_columns(data.fact_sheet.head(1))
    assert "Annualised return" in labelled.columns
    assert not any("_" in str(c) for c in labelled.columns)


def test_filter_funds_distinguishes_no_filter_from_no_selection(data):
    """None means "unfiltered"; [] means the investor cleared every family."""
    assert len(logic.filter_funds(data.fact_sheet, None)) == EXPECTED_FUNDS
    assert len(logic.filter_funds(data.fact_sheet)) == EXPECTED_FUNDS

    cleared = logic.filter_funds(data.fact_sheet, [])
    assert cleared.empty
    assert list(cleared.columns) == list(data.fact_sheet.columns)

    for families, expected in [
        (["Equity"], 5), (["Crypto"], 4), (["Combined"], 4),
        (["Equity", "Crypto"], 9), (["Combined", "Equity", "Crypto"], EXPECTED_FUNDS),
    ]:
        result = logic.filter_funds(data.fact_sheet, families)
        assert len(result) == expected, families
        assert set(result["asset_family"]) <= set(families)

    # An unknown family is simply not present, not an error.
    assert logic.filter_funds(data.fact_sheet, ["Bonds"]).empty


def test_comparison_table_and_annualisation_warning(data):
    funds = ["Equity Risk Parity", app_data.FUSED_FUND]
    table = logic.comparison_table(data.fact_sheet, funds)
    assert len(table) == 2
    assert set(logic.COMPARISON_METRICS) <= set(table.columns)
    assert not logic.mixes_annualisation(data.fact_sheet, funds)
    assert logic.mixes_annualisation(data.fact_sheet, [*funds, "Crypto Risk Parity"])
    assert logic.families_in(data.fact_sheet, [*funds, "Crypto Risk Parity"]) == [
        "Crypto", "Equity"
    ]
    assert logic.comparison_table(data.fact_sheet, []).empty


def test_fact_sheet_extraction(data):
    row = logic.fact_sheet_row(data.fact_sheet, "Crypto Minimum Variance")
    assert row["asset_family"] == "Crypto"
    assert row["periods_per_year"] == 365
    assert row["number_of_current_holdings"] == 8
    with pytest.raises(KeyError):
        logic.fact_sheet_row(data.fact_sheet, "No Such Fund")


def test_fund_holdings_and_allocation_use_the_published_tables(data):
    holdings = logic.fund_holdings(data.holdings, "Equity Minimum Variance")
    assert len(holdings) == 22                              # locked 1e-8 threshold
    assert list(holdings["holding_rank"]) == list(range(1, 23))
    assert holdings["target_weight"].is_monotonic_decreasing
    assert (holdings["target_weight"] > app_data.HOLDING_PRESENTATION_TOLERANCE).all()

    allocation = logic.fund_allocation(data.allocations, "Combined Risk Parity")
    assert np.isclose(allocation["target_weight"].sum(), 1.0,
                      atol=app_data.ALLOCATION_TOLERANCE, rtol=0.0)
    assert "Crypto" in set(allocation["sector_or_asset_class"])
    assert len(logic.top_holdings(data.holdings, "Crypto Risk Parity", 3)) == 3


# ---------------------------------------------------------------------------
# Allocation studio
# ---------------------------------------------------------------------------

def test_valid_allocation_weights_are_accepted():
    check = logic.validate_allocation({"A": 60.0, "B": 40.0})
    assert check.valid
    assert check.total_percent == pytest.approx(100.0)
    assert "100%" in check.message


@pytest.mark.parametrize(
    ("weights", "fragment"),
    [
        ({"A": 60.0, "B": 30.0}, "under 100%"),
        ({"A": 60.0, "B": 60.0}, "over 100%"),
        ({"A": 90.0}, "under 100%"),          # one fund is allowed, 90% is not
        ({"A": 120.0, "B": -20.0}, "cannot be negative"),
        ({"A": float("nan"), "B": 50.0}, "must be a number"),
        ({"A": float("inf"), "B": 50.0}, "must be a number"),
        ({}, "Select between 1 and 5 funds"),
    ],
)
def test_invalid_allocation_weights_are_rejected_not_normalised(weights, fragment):
    check = logic.validate_allocation(weights)
    assert not check.valid
    assert fragment in check.message
    # Nothing was rescaled on the way out.
    if weights and all(np.isfinite(list(weights.values()))):
        assert check.total_percent == pytest.approx(sum(weights.values()))


def test_too_many_funds_is_rejected():
    check = logic.validate_allocation({f"F{i}": 100 / 6 for i in range(6)})
    assert not check.valid
    assert (f"between {logic.MIN_ALLOCATION_FUNDS} and {logic.MAX_ALLOCATION_FUNDS} "
            "funds") in check.message
    assert "you have selected 6" in check.message


def test_a_single_fund_plan_is_valid_at_one_hundred_percent():
    """One fund is a legitimate plan; it simply takes the whole allocation."""
    assert logic.MIN_ALLOCATION_FUNDS == 1
    weights = logic.even_weights(["Equity Risk Parity"])
    assert weights == {"Equity Risk Parity": 100.0}

    check = logic.validate_allocation(weights)
    assert check.valid
    assert check.total_percent == pytest.approx(100.0)
    assert check.shortfall_percent == pytest.approx(0.0)

    # A single fund at anything other than 100% is still rejected.
    assert not logic.validate_allocation({"Equity Risk Parity": 99.0}).valid
    assert not logic.validate_allocation({"Equity Risk Parity": 101.0}).valid


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_default_even_weights_always_total_exactly_one_hundred(count):
    """Three funds at a naive 33.33% would total 99.99% and open on an error."""
    funds = [f"Fund {i}" for i in range(count)]
    weights = logic.even_weights(funds)

    assert len(weights) == count
    assert sum(weights.values()) == pytest.approx(100.0, abs=1e-9)
    assert logic.validate_allocation(weights).valid
    assert all(round(w, 2) == w for w in weights.values())   # typable precision
    assert max(weights.values()) - min(weights.values()) <= 0.01 + 1e-9
    assert logic.even_weights([]) == {}


def test_dollar_allocation_splits_the_amount_exactly():
    plan = logic.dollar_allocation({"A": 60.0, "B": 25.0, "C": 15.0}, 100_000.0)
    assert len(plan) == 3
    assert plan["amount"].sum() == pytest.approx(100_000.0, abs=1e-6)
    assert plan.loc[plan["fund_name"] == "A", "amount"].iloc[0] == pytest.approx(60_000.0)
    assert plan["amount"].is_monotonic_decreasing        # largest first

    with pytest.raises(ValueError, match="invalid weights"):
        logic.dollar_allocation({"A": 60.0, "B": 30.0}, 1_000.0)
    for bad_amount in (0.0, -5.0, float("nan")):
        with pytest.raises(ValueError, match="positive number"):
            logic.dollar_allocation({"A": 50.0, "B": 50.0}, bad_amount)


def test_look_through_exposure_reconstructs_to_exactly_one_hundred_percent(data):
    weights = {"Equity Risk Parity": 50.0, "Crypto Equal Weight": 30.0,
               "Combined Minimum Variance": 20.0}
    exposure = logic.look_through_exposure(weights, data.allocations, amount=250_000.0)

    total = float(exposure["exposure_share"].sum())
    assert np.isclose(total, 1.0, atol=app_data.ALLOCATION_TOLERANCE, rtol=0.0)
    assert exposure["exposure_percent"].sum() == pytest.approx(100.0, abs=1e-6)
    assert exposure["amount"].sum() == pytest.approx(250_000.0, abs=1e-6)
    assert (exposure["exposure_share"] >= 0).all()
    # Crypto is ordered last so the reading order is stable.
    assert exposure["sector_or_asset_class"].iloc[-1] == "Crypto"


def test_look_through_matches_a_hand_computed_example():
    """exposure = investor weight x the fund's own target weight, summed."""
    allocations = pd.DataFrame({
        "fund_name": ["Fund A", "Fund A", "Fund B", "Fund B"],
        "sector_or_asset_class": ["Tech", "Energy", "Tech", "Crypto"],
        "target_weight": [0.7, 0.3, 0.4, 0.6],
    })
    exposure = logic.look_through_exposure(
        {"Fund A": 50.0, "Fund B": 50.0}, allocations
    ).set_index("sector_or_asset_class")["exposure_share"]

    assert exposure["Tech"] == pytest.approx(0.5 * 0.7 + 0.5 * 0.4)    # 0.55
    assert exposure["Energy"] == pytest.approx(0.5 * 0.3)              # 0.15
    assert exposure["Crypto"] == pytest.approx(0.5 * 0.6)              # 0.30
    assert exposure.sum() == pytest.approx(1.0)


def test_look_through_rejects_invalid_input(data):
    with pytest.raises(ValueError, match="invalid weights"):
        logic.look_through_exposure({"Equity Risk Parity": 90.0,
                                     "Crypto Risk Parity": 5.0}, data.allocations)
    with pytest.raises(ValueError, match="no published allocation"):
        logic.look_through_exposure({"Ghost Fund": 50.0, "Equity Risk Parity": 50.0},
                                    data.allocations)
    with pytest.raises(ValueError, match="positive"):
        logic.look_through_exposure({"Equity Risk Parity": 50.0,
                                     "Crypto Risk Parity": 50.0},
                                    data.allocations, amount=-1.0)


def test_allocation_plan_csv_contains_both_sections(data):
    weights = {"Equity Equal Weight": 70.0, "Crypto Equal Weight": 30.0}
    dollars = logic.dollar_allocation(weights, 10_000.0)
    exposure = logic.look_through_exposure(weights, data.allocations, amount=10_000.0)
    plan = logic.allocation_plan_csv(dollars, exposure)

    assert set(plan["section"]) == {"Fund allocation", "Look-through exposure"}
    assert "amount_aud" in plan.columns and "amount" not in plan.columns
    fund_rows = plan[plan["section"] == "Fund allocation"]
    assert fund_rows["weight_percent"].sum() == pytest.approx(100.0)
    through = plan[plan["section"] == "Look-through exposure"]
    assert through["weight_percent"].sum() == pytest.approx(100.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------

def test_sentiment_series_rolling_matches_a_manual_rolling_mean(data):
    series = logic.sentiment_series(data.sentiment, ["Tech"], "raw_sentiment_index")
    raw = (data.sentiment[data.sentiment["sector"] == "Tech"]
           .sort_values("date")["raw_sentiment_index"].reset_index(drop=True))
    expected = raw.rolling(app_data.ROLLING_WINDOW,
                           min_periods=app_data.ROLLING_WINDOW).mean()

    assert np.allclose(series["rolling"].to_numpy(dtype=float),
                       expected.to_numpy(dtype=float), atol=1e-12, rtol=0.0,
                       equal_nan=True)
    # The first window-1 observations have no rolling value, by design.
    assert series["rolling"].isna().sum() == app_data.ROLLING_WINDOW - 1
    assert logic.sentiment_series(data.sentiment, [], "raw_sentiment_index").empty
    with pytest.raises(ValueError, match="unknown sentiment column"):
        logic.sentiment_series(data.sentiment, ["Tech"], "not_a_column")


def test_lagged_series_differs_from_the_raw_series(data):
    raw = logic.sentiment_series(data.sentiment, ["Tech"], "raw_sentiment_index")
    lagged = logic.sentiment_series(data.sentiment, ["Tech"], "lagged_sentiment_index")
    assert not np.allclose(raw["value"].to_numpy()[1:], lagged["value"].to_numpy()[1:],
                           atol=1e-12, rtol=0.0)


def test_sentiment_percentile_uses_rolling_not_daily_values(data):
    series = logic.sentiment_series(data.sentiment, ["Energy"], "raw_sentiment_index")
    summary = logic.sentiment_summary(series, "Energy")

    assert 0.0 <= summary["rolling_percentile"] <= 100.0
    assert 0.0 <= summary["latest_coverage"] <= 1.0
    assert summary["rolling_observations"] == len(series) - app_data.ROLLING_WINDOW + 1

    # Recompute against the rolling history; the daily-based figure differs.
    rolling = series["rolling"].dropna()
    expected = float((rolling <= rolling.iloc[-1]).mean() * 100.0)
    assert summary["rolling_percentile"] == pytest.approx(expected)
    daily_based = float((series["value"] <= rolling.iloc[-1]).mean() * 100.0)
    assert not np.isclose(summary["rolling_percentile"], daily_based, atol=1e-9)

    with pytest.raises(ValueError, match="no sentiment observations"):
        logic.sentiment_summary(series, "Nowhere")


# ---------------------------------------------------------------------------
# Downloads and formatting
# ---------------------------------------------------------------------------

def test_csv_download_bytes_are_readable_and_labelled(data):
    payload = logic.to_csv_bytes(logic.fund_holdings(data.holdings, "Crypto Equal Weight"))
    assert isinstance(payload, bytes)
    import io

    frame = pd.read_csv(io.BytesIO(payload))
    assert len(frame) == 10
    assert "Target weight" in frame.columns
    assert not any("_" in str(c) for c in frame.columns)

    raw = logic.to_csv_bytes(data.fusion_comparison, rename=False)
    assert b"fusion_effect" in raw


def test_number_formatters():
    assert logic.format_percent(0.1514) == "15.14%"
    assert logic.format_ratio(0.72316) == "0.723"

    # Investable amounts are Australian dollars; the growth index is not.
    assert logic.CURRENCY_PREFIX == "A$"
    assert logic.format_dollars(1523.6789) == "A$1,523.68"
    assert logic.format_dollars(1523.6789, currency=False) == "$1,523.68"
    for formatter in (logic.format_percent, logic.format_dollars, logic.format_ratio):
        assert formatter(float("nan")) == "n/a"


def test_scenario_metric_formatter_resolves_the_unit_per_metric():
    """Streamlit formats per column, so the unit has to be resolved per metric row."""
    # The exact values from the FinVADER scenario table.
    assert logic.format_scenario_metric("annualised_return", 0.099110) == "9.91%"
    assert logic.format_scenario_metric("average_turnover", 0.031813) == "3.18%"
    assert logic.format_scenario_metric("sharpe_ratio", 0.723161) == "0.723"
    # Negative and non-finite values stay readable.
    assert logic.format_scenario_metric("max_drawdown", -0.184932) == "-18.49%"
    assert logic.format_scenario_metric("sharpe_ratio", float("nan")) == "n/a"


def test_scenario_metric_formatter_refuses_an_undeclared_unit():
    """Defaulting silently is how a ratio gets printed as a percentage."""
    with pytest.raises(KeyError, match="no unit declared"):
        logic.format_scenario_metric("some_new_metric", 0.5)


def test_every_scenario_table_metric_has_a_declared_unit():
    for metric, _ in logic.SCENARIO_TABLE_METRICS:
        assert metric in logic.SCENARIO_METRIC_UNITS, metric
    assert set(logic.SCENARIO_METRIC_UNITS.values()) <= {"percent", "ratio"}


# ---------------------------------------------------------------------------
# Chart encodings
# ---------------------------------------------------------------------------

def test_every_published_sector_has_a_unique_stable_style(data):
    """Ten sectors, ten distinguishable (colour, dash) pairs."""
    sectors = data.sectors
    assert len(sectors) == 10
    assert set(sectors) == set(ch.SECTOR_STYLES), "the style map must cover the data"

    styles = [ch.sector_style(s) for s in sectors]
    assert len(set(styles)) == len(sectors), "two sectors share a (colour, dash) pair"
    # A colour may repeat only when the dash differs.
    for colour in {c for c, _ in styles}:
        dashes = [d for c, d in styles if c == colour]
        assert len(dashes) == len(set(dashes))

    # Unknown sectors fall back safely, without colliding with a real one.
    fallback = ch.sector_style("Not A Sector")
    assert fallback == ch.SECTOR_STYLE_FALLBACK
    assert fallback not in set(styles)


def test_sector_styles_do_not_depend_on_selection_order(data):
    forward = logic.sentiment_series(data.sentiment, data.sectors[:4])
    reversed_order = logic.sentiment_series(data.sentiment, list(reversed(data.sectors[:4])))

    def styles_of(figure):
        return {trace.name: (trace.line.color, trace.line.dash)
                for trace in figure.data if trace.showlegend is not False}

    assert styles_of(ch.sentiment_chart(forward)) == styles_of(
        ch.sentiment_chart(reversed_order)
    )
    # And the standalone helper is order-free by construction.
    assert ch.sector_style("Tech") == ch.sector_style("Tech")


def test_sentiment_and_coverage_charts_share_the_sector_styles(data):
    series = logic.sentiment_series(data.sentiment, data.sectors)
    sentiment_fig = ch.sentiment_chart(series)
    coverage_fig = ch.coverage_chart(series)

    rolling = {t.name: (t.line.color, t.line.dash)
               for t in sentiment_fig.data if t.showlegend is not False}
    coverage = {t.name: (t.line.color, t.line.dash) for t in coverage_fig.data}
    assert rolling == coverage
    for sector in data.sectors:
        assert rolling[sector] == ch.sector_style(sector)


def test_all_ten_sector_chart_builds_with_dominant_rolling_lines(data):
    series = logic.sentiment_series(data.sentiment, data.sectors)
    figure = ch.sentiment_chart(series)

    legend_traces = [t for t in figure.data if t.showlegend is not False]
    daily_traces = [t for t in figure.data if t.showlegend is False]
    assert len(legend_traces) == 10                      # all ten remain in the legend
    assert len(daily_traces) == 10
    assert len({t.name for t in legend_traces}) == 10

    for rolling in legend_traces:
        daily = next(t for t in daily_traces if t.name.startswith(rolling.name))
        assert daily.line.color == rolling.line.color    # same sector, same colour
        assert rolling.line.width > daily.line.width     # rolling line dominates
        assert (daily.opacity or 1.0) < 0.3

    assert len(ch.coverage_chart(series).data) == 10


def test_risk_return_scatter_encodes_method_by_colour_and_family_by_symbol(data):
    comparison = logic.comparison_table(data.fact_sheet, data.fund_names)
    figure = ch.risk_return_scatter(comparison)

    method_traces = [t for t in figure.data if t.legendgroup == "method"]
    family_traces = [t for t in figure.data if t.legendgroup == "family"]
    assert {t.name for t in method_traces} == set(data.fact_sheet["method"].unique())
    assert {t.name for t in family_traces} == {"Combined", "Equity", "Crypto"}

    # Colour legend is truthful: one colour per trace, and it is the method colour.
    for trace in method_traces:
        assert isinstance(trace.marker.color, str)
        assert trace.marker.color == ch.method_color(trace.name)
    assert ch.method_color("Equal Weight") == ch.BLUE
    assert ch.method_color("Minimum Variance") == ch.VERMILLION
    assert ch.method_color("Risk Parity") == ch.TEAL
    assert ch.method_color("Risk Parity + Sentiment") == ch.PURPLE
    # Maximum Sharpe gets its own accessible colour, distinct from every other
    # method and from the Crypto asset-class accent.
    assert ch.method_color("Maximum Sharpe") == ch.MAGENTA
    assert len({ch.method_color(m) for m in data.fact_sheet["method"].unique()}) == 5

    # Families are distinct symbols, and the symbol key carries no colour meaning.
    symbols = {f: ch.family_symbol(f) for f in ["Combined", "Equity", "Crypto"]}
    assert len(set(symbols.values())) == 3
    for trace in family_traces:
        assert trace.marker.symbol == symbols[trace.name]
        assert trace.marker.color == ch.SLATE_SOFT
        assert all(v is None for v in trace.x)           # key only, plots no data

    # Every fund is plotted exactly once, with the right symbol.
    plotted = sum(len(t.x) for t in method_traces)
    assert plotted == EXPECTED_FUNDS
    for trace in method_traces:
        rows = comparison[comparison["method"] == trace.name]
        assert list(trace.marker.symbol) == [
            ch.family_symbol(f) for f in rows["asset_family"]
        ]
    assert ch.family_symbol("Unknown") == ch.FAMILY_SYMBOL_FALLBACK


def test_charts_build_without_a_runtime(data):
    funds = ["Equity Risk Parity", app_data.FUSED_FUND]
    comparison = logic.comparison_table(data.fact_sheet, funds)
    returns = logic.fund_returns(data.fund_returns, funds)
    series = logic.sentiment_series(data.sentiment, ["Tech", "Energy"])

    figures = [
        ch.risk_return_scatter(comparison),
        ch.growth_chart(returns, funds),
        ch.drawdown_chart(returns, funds),
        ch.holdings_bar(logic.fund_holdings(data.holdings, "Equity Risk Parity")),
        ch.allocation_bar(logic.fund_allocation(data.allocations, "Combined Risk Parity")),
        ch.comparison_bar(comparison, "average_turnover", "Turnover"),
        ch.sentiment_chart(series),
        ch.coverage_chart(series),
        ch.fusion_effect_chart(data.fusion_comparison),
        ch.sensitivity_chart(data.fusion_sensitivity),
        ch.empty_chart("nothing selected"),
    ]
    for figure in figures:
        assert figure.layout is not None
    assert len(ch.growth_chart(returns, funds).data) == 2
    # The tilted fund keeps its distinct colour everywhere.
    assert ch.method_color("Risk Parity + Sentiment") == ch.PURPLE
    assert ch.method_color("Risk Parity") == ch.TEAL


# ---------------------------------------------------------------------------
# AppTest smoke runs across every view
# ---------------------------------------------------------------------------

def _run(view: str | None = None, timeout: int = 90):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=timeout)
    if view:
        app.query_params["view"] = view
    app.run()
    return app


def _run_open(view: str, *sections: str, timeout: int = 90):
    """Render a view with the named lazy sections already open.

    Expensive expanders skip their body while closed, so a test that needs the
    charts or the research study has to open them the way a user would.
    `sections` are keys of `views.LAZY_SECTIONS`.
    """
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=timeout)
    app.query_params["view"] = view
    for section in sections:
        app.session_state[views.LAZY_SECTIONS[section]] = True
    app.run()
    return app


def _sidebar_text(app) -> str:
    """Sidebar copy across every element type.

    Markdown beginning with `###` becomes a heading element rather than a
    markdown one, so the brand would be invisible to a markdown-only scan.
    """
    parts = [m.value for m in app.sidebar.markdown]
    parts += [h.value for h in app.sidebar.header]
    parts += [s.value for s in app.sidebar.subheader]
    parts += [b.label for b in app.sidebar.button]
    return " ".join(str(p) for p in parts)


def _param(app, name: str) -> str | None:
    """AppTest hands query parameters back as lists; callers want the value."""
    value = app.query_params.get(name)
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _expander_labels(app) -> str:
    """Expander titles, which `_text_of` deliberately does not collect."""
    return " ".join(e.label for e in app.expander)


def _collapsed_latex(app) -> set[str]:
    """Every formula that sits inside a collapsed expander."""
    hidden: set[str] = set()
    for expander in app.expander:
        if not expander.proto.expanded:
            hidden |= {latex.value for latex in expander.latex}
    return hidden


def _visible_latex(app) -> list[str]:
    """Formulas a user sees without opening anything."""
    hidden = _collapsed_latex(app)
    return [latex.value for latex in app.latex if latex.value not in hidden]


# ---------------------------------------------------------------------------
# Product identity and Project A continuity
# ---------------------------------------------------------------------------

def test_product_identity_matches_project_a():
    assert app_data.PRODUCT_NAME == "Lightrade"
    assert app_data.PRODUCT_SLUG == "lightrade"
    assert "PRODUCT_SLUG" in app_data.__all__
    assert "PRODUCT_NAME" in app_data.__all__
    # The tagline names the Project A audience and the four things the app does.
    tagline = app_data.PRODUCT_TAGLINE
    # The product is now explicitly two-layer: guided by default, detailed on request.
    audience = app_data.PRODUCT_AUDIENCE
    assert "everyday investors" in audience
    assert "guided plain-English journey" in audience
    assert "experienced investors" in audience
    assert "detailed evidence and controls" in audience
    assert "everyday investors" in tagline
    assert "experienced investors" in tagline
    for capability in ["compare", "current holdings", "allocation", "sentiment"]:
        assert capability in tagline.lower(), capability
    # No recommendation language.
    for banned in ["should buy", "we recommend", "guaranteed", "will outperform"]:
        assert banned not in tagline.lower()


def test_headline_lineage_constants_match_project_a():
    assert app_data.CLEANED_HEADLINES == 146_836
    assert app_data.ALIGNED_HEADLINES == 146_830
    assert app_data.UNASSIGNABLE_HEADLINES == 6
    assert app_data.ALIGNED_HEADLINES < app_data.CLEANED_HEADLINES


def test_project_a_calendar_factor_is_declared_unused():
    assert app_data.CALENDAR_AWARE_APPLIED_TO_PROJECT_B is False
    assert "252" in app_data.CALENDAR_AWARE_FACTOR_FORMULA
    assert "113" in app_data.CALENDAR_AWARE_FACTOR_FORMULA
    assert "rho" in app_data.CALENDAR_AWARE_FACTOR_FORMULA


def test_no_source_file_mentions_the_old_working_name():
    """The provisional working name must be gone from every shipped surface.

    The term is assembled at runtime so this file does not itself contain the
    literal - it is scanned along with everything else.
    """
    targets = [
        ROOT / "streamlit_app.py", ROOT / "README.md",
        ROOT / ".streamlit" / "config.toml",
        *sorted((ROOT / "src").glob("app_*.py")),
        pathlib.Path(__file__),
    ]
    assert len(targets) >= 7
    for path in targets:
        assert RETIRED_BRAND not in path.read_text(encoding="utf-8").lower(), path.name


def test_default_view_renders_without_exception():
    app = _run()
    assert not app.exception
    assert app.session_state["view"] == views.DEFAULT_VIEW
    # The H1 is now the product promise; the brand sits in the sidebar.
    assert views.PROMISE in " ".join(t.value for t in app.title)
    assert app_data.PRODUCT_NAME in _sidebar_text(app)


@pytest.mark.parametrize("view", list(views.VIEWS))
def test_every_view_renders_without_exception(view):
    app = _run(view)
    assert not app.exception, f"{view} raised: {app.exception}"
    assert app.session_state["view"] == view


def test_lightrade_is_the_visible_brand_on_every_view():
    for view in views.VIEWS:
        rendered = _run(view)
        assert not rendered.exception, view
        assert RETIRED_BRAND not in _text_of(rendered).lower(), view
        assert "Lightrade" in _sidebar_text(rendered), view


def test_overview_leads_with_the_product_promise():
    """The opening screen sells the task, not the research."""
    app = _run("overview")
    text = _text_of(app)
    assert views.PROMISE in text
    assert views.PROMISE == "Build an investment plan you can understand and explain."
    # The four-stage journey is what the user navigates by.
    sidebar = _sidebar_text(app)
    for _, _, label, _ in views.JOURNEY:
        assert label in sidebar, label


def test_query_parameter_is_validated():
    app = _run("not-a-real-view")
    assert not app.exception
    assert app.session_state["view"] == views.DEFAULT_VIEW


def _text_of(app) -> str:
    parts = [t.value for t in app.title] + [h.value for h in app.header]
    parts += [s.value for s in app.subheader] + [m.value for m in app.markdown]
    parts += [c.value for c in app.caption] + [i.value for i in app.info]
    parts += [w.value for w in app.warning] + [e.value for e in app.error]
    parts += [s.value for s in app.success] + [x.value for x in app.latex]
    return " ".join(str(p) for p in parts)


@pytest.mark.parametrize(
    ("view", "fragment"),
    [
        ("overview", "What matters most to you?"),
        ("compare", "Choose a fund"),
        ("factsheet", "What $1 would have become"),
        ("allocate", "Build my plan"),
        ("sentiment", "Market mood"),
        ("method", "How it works"),
    ],
)
def test_each_view_shows_its_required_heading(view, fragment):
    assert fragment in _text_of(_run(view))


def test_overview_keeps_the_negative_fusion_result_reachable():
    """The finding moved into a collapsed section; it did not disappear."""
    app = _run("overview")
    evidence = next(e for e in app.expander if "evidence" in e.label.lower())
    assert not evidence.proto.expanded
    body = " ".join(str(m.value) for m in evidence.markdown)
    assert "did worse" in body
    assert "twice as much" in body
    # The standing not-advice line stays on the surface.
    assert "not financial advice" in _text_of(app).lower()


def test_method_view_documents_conventions_and_the_negative_result():
    text = _text_of(_run("method"))
    for fragment in ["252", "365", "zero risk-free rate", "before transaction costs",
                     "reduced performance", "target weights"]:
        assert fragment.lower() in text.lower(), fragment


def test_method_view_carries_the_project_a_continuity_disclosure():
    app = _run("method")
    text = _text_of(app)
    assert any("Project A" in e.label for e in app.expander)
    assert "252 + 113" in text                       # the k formula is stated
    assert "rho" in text.lower()
    # It must say plainly that k was not used for these results.
    lowered = text.lower()
    assert "not</b> applied" in lowered or "not applied" in lowered
    for surface in ["optimiser", "weight", "backtest", "fact-sheet"]:
        assert surface in lowered, surface
    assert "limitation" in lowered
    assert "future extension" in lowered
    # And it must not claim the factor produced the current results.
    for overclaim in ["improved performance", "generated alpha", "created alpha",
                      "predicted returns", "produces alpha"]:
        assert overclaim not in lowered, overclaim
    # The cross-family comparability warning survives.
    assert "365" in text and "252" in text


def test_headline_copy_distinguishes_cleaned_from_aligned():
    # The headline counts live in the research section, which loads on demand.
    sentiment_text = _text_of(_run_open("sentiment", "sentiment_research"))
    assert f"{app_data.ALIGNED_HEADLINES:,}" in sentiment_text
    assert "aligned" in sentiment_text.lower()

    method_text = _text_of(_run("method"))
    assert f"{app_data.CLEANED_HEADLINES:,}" in method_text
    assert f"{app_data.ALIGNED_HEADLINES:,}" in method_text
    assert str(app_data.UNASSIGNABLE_HEADLINES) in method_text
    # The old over-claim must be gone.
    assert "every cleaned headline is scored" not in method_text.lower()
    assert "aligned" in method_text.lower()


def test_every_fund_is_selectable_on_the_fact_sheet():
    app = _run("factsheet")
    assert not app.exception
    selectbox = app.selectbox[0]
    assert len(selectbox.options) == EXPECTED_FUNDS
    assert app_data.FUSED_FUND in selectbox.options


def test_fund_query_parameter_selects_that_fund():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "factsheet"
    app.query_params["fund"] = "Crypto Minimum Variance"
    app.run()
    assert not app.exception
    assert app.session_state["fund"] == "Crypto Minimum Variance"


def test_selecting_a_fund_survives_the_rerun():
    app = _run("factsheet")
    app.selectbox[0].select("Crypto Risk Parity").run()
    assert not app.exception
    assert app.session_state["fund"] == "Crypto Risk Parity"
    assert "Crypto Risk Parity" in _text_of(app) or app.selectbox[0].value == (
        "Crypto Risk Parity"
    )


def test_compare_view_warns_when_families_are_mixed():
    """Different calendars must still be flagged, in plainer words."""
    app = _run("compare")
    assert not app.exception
    picker = app.multiselect[0]
    assert picker.value
    picker.set_value(["Equity Risk Parity", "Crypto Equal Weight"]).run()
    assert not app.exception
    warnings = " ".join(str(w.value) for w in app.warning).lower()
    assert "different calendars" in warnings
    assert "indicative only" in warnings


def test_compare_view_caps_the_selection_at_three_funds():
    """A beginner choice tool, not a ten-column statistics dashboard."""
    app = _run("compare")
    assert not app.exception
    picker = app.multiselect[0]
    assert len(picker.value) <= logic.MAX_COMPARE_FUNDS
    assert logic.MAX_COMPARE_FUNDS == 3
    assert picker.proto.max_selections == logic.MAX_COMPARE_FUNDS


def test_compare_view_shows_no_funds_when_the_picker_is_emptied():
    """Clearing the selection must not fall back to showing everything."""
    app = _run("compare")
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.multiselect[0].value == []
    assert not app.dataframe
    assert any("at least one fund" in str(i.value).lower() for i in app.info)


def test_allocation_view_rejects_weights_that_do_not_total_one_hundred():
    app = _run("allocate")
    assert not app.exception
    assert not app.error                                  # even split starts valid

    app.number_input[1].set_value(10.0).run()             # break the total
    assert not app.exception
    assert app.error, "an invalid total must raise a visible error"
    joined = " ".join(str(e.value) for e in app.error)
    assert "100%" in joined
    assert "never adjusted for you" in joined


def test_allocation_view_shows_a_valid_plan_and_look_through():
    app = _run("allocate")
    assert not app.exception
    assert app.success
    text = _text_of(app).lower()
    # The look-through result now leads with a plain-English answer.
    assert "where your money would sit" in text
    assert "biggest exposure is" in text
    # The worked example replaces the formula in the default view.
    assert "10% of your overall plan is exposed to healthcare" in text
    # The equation and the "does not predict" caveat stay one click away.
    labels = _expander_labels(app).lower()
    assert "show the calculation" in labels
    assert "what this tool does not do" in labels
    assert "does not forecast a return" in text


@pytest.mark.parametrize(
    ("view", "expected"),
    [
        ("compare", "lightrade_fund_comparison.csv"),
        ("factsheet", "lightrade_holdings_"),
        ("allocate", "lightrade_allocation_plan.csv"),
        ("sentiment", "lightrade_sector_sentiment.csv"),
    ],
)
def test_download_filenames_use_the_product_slug(view, expected):
    """Branded downloads follow PRODUCT_SLUG, not a hard-coded name."""
    source = (ROOT / "src" / "app_views.py").read_text(encoding="utf-8")
    assert "PRODUCT_SLUG" in source
    assert f'"{app_data.PRODUCT_SLUG}_' not in source, (
        "filenames should interpolate PRODUCT_SLUG, not hard-code the slug"
    )

    app = _run(view)
    assert not app.exception
    # AppTest does not expose download_button file_name, so the rendered
    # f-string is reconstructed from the slug and checked against the source.
    assert expected.startswith(app_data.PRODUCT_SLUG)
    assert RETIRED_BRAND not in source.lower()


def test_sentiment_view_explains_its_limits():
    app = _run("sentiment")
    text = _text_of(app).lower()
    # The top-level answer states what the score is not.
    assert "not a forecast" in text
    assert "tone of the words" in text
    # The lag caveat is in the always-rendered detail table note.
    detail = " ".join(str(m.value) for e in app.expander for m in e.markdown).lower()
    assert "lagged" in detail
    # The neutral-fill caveat sits in the coverage section, which loads on demand.
    opened = _run_open("sentiment", "sentiment_coverage")
    coverage = next(e for e in opened.expander if e.label == "How news coverage varies")
    assert "neutral" in " ".join(str(m.value) for m in coverage.markdown).lower()


# ---------------------------------------------------------------------------
# VADER vs FinVADER research comparison
# ---------------------------------------------------------------------------

def test_sentiment_view_renders_the_model_comparison():
    # Closed by default, so the study never greets a beginner unasked.
    closed = _run("sentiment")
    assert "Research lab" in _expander_labels(closed)
    assert not next(e for e in closed.expander if "Research lab" in e.label).proto.expanded

    # Opened, it renders in full.
    app = _run_open("sentiment", "sentiment_research")
    assert not app.exception
    text = _text_of(app)
    assert app_data.BASELINE_MODEL in text
    assert app_data.RESEARCH_MODEL in text
    assert next(e for e in app.expander if "Research lab" in e.label).proto.expanded


def test_model_comparison_labels_which_model_is_published():
    text = _text_of(_run_open("sentiment", "sentiment_research")).lower()
    assert app_data.BASELINE_MODEL_ROLE in text
    assert app_data.RESEARCH_MODEL_ROLE in text
    # The baseline claim must be explicit, not left to inference.
    assert "published sentiment baseline" in text


def test_model_comparison_scopes_sentiment_to_the_two_things_that_use_it():
    """Only the standalone index and the tilted fund consume a sentiment score.

    The earlier copy said "every fund on this site" uses VADER, which was wrong:
    every fund but one is return-only.
    """
    text = _text_of(_run_open("sentiment", "sentiment_research")).lower()
    assert "standalone sector sentiment index" in text
    assert app_data.FUSED_FUND.lower() in text
    assert f"the other {app_data.RETURN_ONLY_FUNDS} funds are return-only" in text
    assert "do not use either sentiment model" in text
    # And the discredited overstatement must not come back.
    for overstated in ("every fund on this site", "all ten funds use",
                       "ten funds, all built on"):
        assert overstated not in text, overstated


def test_no_source_file_claims_every_fund_uses_a_sentiment_model():
    for name in ("app_data.py", "app_logic.py", "app_charts.py", "app_views.py"):
        source = (ROOT / "src" / name).read_text(encoding="utf-8").lower()
        for overstated in ("every fund on this site", "baseline behind every\n# fund",
                           "ten funds, all built on"):
            assert overstated not in source, f"{name}: {overstated}"


def test_model_comparison_shows_the_zero_score_coverage_difference():
    row = app_data.read_artifacts().model_comparison.iloc[0]
    app = _run_open("sentiment", "sentiment_research")
    metrics = {m.label: m.value for m in app.metric}
    assert f"{app_data.BASELINE_MODEL} scores exactly zero" in metrics
    assert f"{app_data.RESEARCH_MODEL} scores exactly zero" in metrics
    assert metrics[f"{app_data.BASELINE_MODEL} scores exactly zero"] == (
        f"{row['vader_exact_zero_pct']:.2f}%"
    )
    assert metrics[f"{app_data.RESEARCH_MODEL} scores exactly zero"] == (
        f"{row['finvader_exact_zero_pct']:.2f}%"
    )


def test_model_comparison_refuses_to_claim_accuracy():
    """Coverage is reported; accuracy is explicitly disclaimed."""
    text = _text_of(_run_open("sentiment", "sentiment_research")).lower()
    assert "better coverage is not better accuracy" in text
    assert "accuracy can be measured" in text or "accuracy cannot" in text
    for forbidden in ("more accurate", "predicts", "causes", "will outperform",
                      "proves that"):
        assert forbidden not in text, forbidden


def test_model_comparison_reports_the_portfolio_conclusion_honestly():
    text = _text_of(_run_open("sentiment", "sentiment_research")).lower()
    # It must say the tilt still loses to the untilted fund, not just that it beats VADER.
    assert "did the better lexicon change the portfolio conclusion?** no" in text
    assert "below the untilted base fund" in text
    assert "turns over" in text


def test_research_scenario_is_declared_not_a_fund():
    text = _text_of(_run_open("sentiment", "sentiment_research")).lower()
    assert "not an investable fund" in text
    assert "not investable" in text
    # The catalogue line states the return-only/tilted split rather than implying
    # every fund is sentiment-driven.
    assert f"same {app_data.EXPECTED_FUNDS} funds" in text
    assert f"{app_data.RETURN_ONLY_FUNDS} return-only base funds" in text
    assert f"one published {app_data.BASELINE_MODEL.lower()}-tilted fund" in text
    assert "non-investable research scenario" in text


# The research scenario used to be called "an eleventh fund". Numbering it invited the
# reader to count it as one, and the ordinal went stale the moment the shelf grew.
STALE_FUND_COUNT_PHRASES = (
    "eleventh fund", "fourteenth fund", "ten published funds", "one of the ten",
    "additional fund", "extra fund",
)


def test_the_research_scenario_is_never_given_a_fund_number():
    app = _run_open("sentiment", "sentiment_research")
    on_screen = (_text_of(app) + " " + _expander_labels(app)).lower()
    for phrase in STALE_FUND_COUNT_PHRASES:
        assert phrase not in on_screen, phrase
    # What it says instead: non-investable, and the shelf size stated as a number
    # that comes from the artifacts rather than from prose.
    assert "not an investable fund" in on_screen
    assert f"same {app_data.EXPECTED_FUNDS} funds" in on_screen
    assert app_data.EXPECTED_FUNDS == 13


@pytest.mark.parametrize("view", ["overview", "compare", "factsheet", "allocate",
                                  "sentiment", "method", "advanced"])
def test_no_route_numbers_the_research_scenario(view):
    # Every collapsed section opened too: the phrase must not hide behind one.
    app = _run_open(view, *views.LAZY_SECTIONS)
    on_screen = (_text_of(app) + " " + _expander_labels(app)).lower()
    for phrase in STALE_FUND_COUNT_PHRASES:
        assert phrase not in on_screen, f"{view}: {phrase}"


def test_sign_disagreement_quotes_both_denominators():
    """5.3% of all rows and 10.5% of the both-non-zero subset are different claims."""
    row = app_data.read_artifacts().model_comparison.iloc[0]
    text = _text_of(_run_open("sentiment", "sentiment_research"))
    assert f"{row['sign_flips_both_nonzero_pct_of_all_rows']:.1f}%" in text
    assert f"{row['sign_flips_pct_of_both_nonzero']:.1f}%" in text
    lowered = text.lower()
    assert "of all aligned headlines" in lowered
    assert "where both models produce non-zero scores" in lowered
    # The two figures must not be equal, or the wording would be untestable.
    assert row["sign_flips_pct_of_both_nonzero"] > row[
        "sign_flips_both_nonzero_pct_of_all_rows"
    ]


def test_scenario_table_formats_each_metric_in_its_own_unit():
    """Percentages render as percentages and the Sharpe ratio as a decimal."""
    row = app_data.read_artifacts().finvader_fusion.set_index("metric")
    app = _run_open("sentiment", "sentiment_research")
    rendered = [df.value for df in app.dataframe]
    table = next(
        frame for frame in rendered
        if "Measure" in getattr(frame, "columns", [])
    )
    values = table.set_index("Measure")
    base_column = next(c for c in values.columns if "base fund" in c)

    assert values.loc["Annualised return", base_column] == logic.format_percent(
        row.loc["annualised_return", "published_base"]
    )
    assert values.loc["Average turnover", base_column] == logic.format_percent(
        row.loc["average_turnover", "published_base"]
    )
    assert values.loc["Sharpe ratio", base_column] == logic.format_ratio(
        row.loc["sharpe_ratio", "published_base"]
    )
    # Concretely: the units must be visibly different in the same column.
    assert values.loc["Annualised return", base_column].endswith("%")
    assert values.loc["Average turnover", base_column].endswith("%")
    assert not values.loc["Sharpe ratio", base_column].endswith("%")


def test_research_scenario_never_appears_in_the_fund_lineup(data):
    assert app_data.RESEARCH_SCENARIO_FUND not in data.fund_names
    assert len(data.fund_names) == EXPECTED_FUNDS
    for view in ("overview", "compare", "factsheet", "allocate"):
        text = _text_of(_run(view))
        assert app_data.RESEARCH_SCENARIO_FUND not in text, view
        assert app_data.RESEARCH_MODEL not in text, view


def test_every_view_still_renders_with_the_new_artifacts():
    for view in views.VIEWS:
        app = _run(view)
        assert not app.exception, view


def test_validation_rejects_the_research_scenario_in_a_published_artifact(data):
    frames = {
        "fund_returns": data.fund_returns, "fact_sheet": data.fact_sheet,
        "holdings": data.holdings, "allocations": data.allocations,
        "sentiment": data.sentiment, "fusion_comparison": data.fusion_comparison,
        "fusion_sensitivity": data.fusion_sensitivity,
        "model_comparison": data.model_comparison,
        "finvader_fusion": data.finvader_fusion,
        "diagnostics": data.diagnostics,
    }
    # Rename one fund to the scenario across every artifact, so the fund universe stays
    # self-consistent and the scenario guard is what fires rather than the universe check.
    victim = data.fact_sheet["fund_name"].iloc[0]
    smuggled = {
        name: frames[name].assign(
            fund_name=frames[name]["fund_name"].replace(
                {victim: app_data.RESEARCH_SCENARIO_FUND}
            )
        )
        for name in ("fact_sheet", "fund_returns", "holdings", "allocations")
    }
    with pytest.raises(app_data.ArtifactError, match="research scenario appears"):
        app_data.validate({**frames, **smuggled})

    wrong_sample = data.model_comparison.copy()
    wrong_sample.loc[wrong_sample.index[0], "aligned_headline_rows"] = 1
    with pytest.raises(app_data.ArtifactError, match="aligned headlines"):
        app_data.validate(dict(frames, model_comparison=wrong_sample))


def test_the_app_reads_precomputed_artifacts_only():
    """The research comparison must not add a scoring dependency to the app."""
    source = (ROOT / "src" / "app_views.py").read_text(encoding="utf-8")
    for forbidden in ("finvader_compat", "finvader_study", "nltk", "polarity_scores"):
        assert forbidden not in source, forbidden


# ---------------------------------------------------------------------------
# Beginner-first journey, progressive disclosure, and guidance
# ---------------------------------------------------------------------------

BEGINNER_JOURNEY = ("overview", "compare", "factsheet", "allocate")


def test_the_four_stage_journey_is_the_visible_structure():
    assert [route for route, _, _, _ in views.JOURNEY] == [
        "overview", "compare", "allocate", "sentiment"
    ]
    assert [label for _, _, label, _ in views.JOURNEY] == [
        "Start here", "Choose a fund", "Build my plan", "Learn"
    ]
    # The two secondary routes belong to a stage but are not stages themselves.
    assert dict(views.SECONDARY) == {
        "factsheet": "Fund details",
        "advanced": "Advanced fund explorer",
        "rewards": "Responsible Rewards",
        "method": "How it works",
    }
    assert views.STAGE_OF["factsheet"] == "compare"
    assert views.STAGE_OF["method"] == "sentiment"
    # The advanced explorer is another way to choose a fund, not a fifth stage.
    assert views.STAGE_OF["advanced"] == "compare"
    assert len(views.JOURNEY) == 4
    # Every route still maps to a stage, so nothing is orphaned.
    assert set(views.STAGE_OF) == set(views.VIEWS)


def test_sidebar_separates_the_journey_from_the_secondary_links():
    app = _run("overview")
    labels = [b.label for b in app.sidebar.button]
    for _, number, label, _ in views.JOURNEY:
        assert any(f"{number}. {label}" in candidate for candidate in labels), label
    for _, label in views.SECONDARY:
        assert label in labels, label
    # The active stage is the only primary-styled nav button.
    primaries = [b for b in app.sidebar.button if b.proto.type == "primary"]
    assert len(primaries) == 1
    assert "Start here" in primaries[0].label


@pytest.mark.parametrize("view", list(views.VIEWS))
def test_every_view_has_exactly_one_dominant_action(view):
    """One primary button in the main area, so the next step is never ambiguous."""
    app = _run(view)
    assert not app.exception, view
    main_primary = [
        b for b in app.button
        if b.proto.type == "primary" and not any(b.key == s.key for s in app.sidebar.button)
    ]
    assert len(main_primary) == 1, f"{view}: {[b.label for b in main_primary]}"


@pytest.mark.parametrize(
    ("view", "label", "target"),
    [
        ("overview", "Start building my plan", "compare"),
        ("compare", "Build my plan with these", "allocate"),
        ("factsheet", "Add to my plan", "allocate"),
        ("allocate", "Explore market mood", "sentiment"),
        ("sentiment", "See how it all works", "method"),
        ("method", "Back to building my plan", "allocate"),
    ],
)
def test_each_primary_cta_moves_to_the_next_task(view, label, target):
    app = _run(view)
    button = next(b for b in app.button if b.label == label)
    button.click().run()
    assert not app.exception
    assert app.session_state["view"] == target
    assert _param(app, "view") == target


def test_preference_cards_lead_into_the_shortlist():
    app = _run("overview")
    for spec in logic.RISK_PREFERENCES.values():
        assert spec["label"] in _text_of(app), spec["label"]

    chooser = next(b for b in app.button if b.key == "pref_steady")
    chooser.click().run()
    assert not app.exception
    assert app.session_state["view"] == "compare"
    assert app.session_state["pref"] == "steady"

    text = _text_of(app)
    assert "i prefer a steadier ride" in text.lower()
    shortlist = logic.preference_shortlist(app_data.read_artifacts().fact_sheet, "steady")
    assert set(app.multiselect[0].value) == set(shortlist["fund_name"])


def test_the_shortlist_explains_itself_and_is_never_called_a_recommendation():
    app = _run("overview")
    next(b for b in app.button if b.key == "pref_adventurous").click().run()
    text = _text_of(app).lower()
    assert "why these may match what you chose" in text
    assert logic.NOT_A_RECOMMENDATION.lower() in text
    assert "not a recommendation" in text
    for banned in ("we recommend", "you should buy", "suitable for you",
                   "right for you", "best fund for you"):
        assert banned not in text, banned


@pytest.mark.parametrize("view", BEGINNER_JOURNEY)
def test_no_formula_is_visible_in_the_beginner_journey(view):
    """Equations exist, but never before the user opens something."""
    app = _run(view)
    assert not app.exception, view
    assert _visible_latex(app) == [], f"{view} shows a formula by default"


def test_the_look_through_formula_is_collapsed_but_present():
    app = _run("allocate")
    calculation = next(e for e in app.expander if e.label == "Show the calculation")
    assert not calculation.proto.expanded
    formulas = [latex.value for latex in calculation.latex]
    assert any("exposure" in f for f in formulas)


def test_method_shows_analogies_first_and_hides_the_maths():
    app = _run("method")
    text = _text_of(app)
    for analogy in ("Give every asset the same slice.",
                    "Try to reduce the portfolio's overall movement.",
                    "Spread the sources of risk more evenly."):
        assert analogy in text, analogy
    assert _visible_latex(app) == []

    labels = _expander_labels(app)
    for section in ("Show the maths", "See the full backtest design",
                    "See how the sentiment signal works",
                    "Read the complete disclosures", "See how Project A connects",
                    "Data sources and sample"):
        assert section in labels, section
    # Every technical expander is collapsed, and the maths is genuinely inside one.
    maths = next(e for e in app.expander if e.label == "Show the maths")
    assert not maths.proto.expanded
    assert len(maths.latex) >= 2
    assert any("Sigma" in f.value for f in maths.latex)


def test_technical_sections_open_with_plain_english_before_an_equation():
    app = _run("method")
    for label in ("Show the maths", "See the full backtest design",
                  "See how the sentiment signal works"):
        section = next(e for e in app.expander if e.label == label)
        blocks = list(section.markdown)
        assert blocks, label
        assert len(str(blocks[0].value).split()) >= 12, label


def test_every_material_disclosure_is_still_reachable():
    app = _run("method")
    disclosures = next(e for e in app.expander if e.label == "Read the complete disclosures")
    body = " ".join(str(m.value) for m in disclosures.markdown).lower()
    for fragment in ("past results do not indicate future returns", "gross",
                     "zero risk-free rate", "252", "365", "target weights",
                     "not financial advice", "no money is managed"):
        assert fragment in body, fragment


def test_the_project_a_product_description_survives_the_redesign():
    """The tagline left the opening screen; it must not have left the app."""
    app = _run("method")
    disclosures = next(e for e in app.expander if e.label == "Read the complete disclosures")
    body = " ".join(str(m.value) for m in disclosures.markdown)
    assert f"About {app_data.PRODUCT_NAME}" in body
    assert app_data.PRODUCT_TAGLINE in body


def test_the_standing_line_replaces_the_sidebar_disclosure_paragraph():
    app = _run("overview")
    sidebar = _sidebar_text(app)
    assert views.STANDING_NOTE in sidebar
    # The full paragraph is no longer repeated in the permanent chrome.
    assert views.NOT_ADVICE not in sidebar
    assert "Read the complete disclosures" in _expander_labels(app)


def test_market_mood_answers_one_question_first():
    """The headline now reports the classified market-wide reading itself."""
    app = _run("sentiment")
    text = _text_of(app)
    assert "the market-wide news tone was" in text
    assert "positive" in text
    # The latest observation date is on the surface.
    latest = app_data.read_artifacts().sentiment["date"].max()
    assert pd.Timestamp(latest).strftime("%d %b %Y") in text


def test_mood_band_thresholds():
    assert logic.mood_band(0.30)[1] == "Mostly positive"
    assert logic.mood_band(-0.30)[1] == "Mostly negative"
    assert logic.mood_band(0.0)[1] == "Mostly neutral"
    assert logic.mood_band(float("nan"))[0] == "neutral"
    # Scope-free wording: the same helper describes one sector and the average
    # across all ten, so it must not claim "for this sector".
    assert logic.relative_mood(90.0) == "higher than usual"
    assert logic.relative_mood(10.0) == "lower than usual"
    assert logic.relative_mood(50.0) == "about usual"
    assert "sector" not in logic.relative_mood(90.0)
    assert logic.relative_mood(float("nan")) == "not enough history to compare"


def test_preference_bands_are_ordered_by_realised_volatility():
    fact_sheet = app_data.read_artifacts().fact_sheet
    bands = logic.preference_bands(fact_sheet)
    vols = fact_sheet.set_index("fund_name")["annualised_volatility"]
    steady = [f for f in bands.index if bands[f] == "steady"]
    adventurous = [f for f in bands.index if bands[f] == "adventurous"]
    assert steady and adventurous
    assert max(vols[steady]) < min(vols[adventurous])

    for preference in logic.PREFERENCE_ORDER:
        shortlist = logic.preference_shortlist(fact_sheet, preference)
        assert len(shortlist) <= logic.SHORTLIST_SIZE
        assert (shortlist["fund_name"].map(bands) == preference).all()
        assert shortlist["match_reason"].str.startswith("Historically").all()
    with pytest.raises(KeyError, match="unknown preference"):
        logic.preference_shortlist(fact_sheet, "aggressive")


def test_plain_exposure_summary_names_the_largest_holdings():
    data = app_data.read_artifacts()
    weights = {data.fund_names[0]: 50.0, data.fund_names[1]: 50.0}
    exposure = logic.look_through_exposure(weights, data.allocations, amount=1000.0)
    summary = logic.plain_exposure_summary(exposure)
    biggest = exposure.sort_values("exposure_share", ascending=False).iloc[0]
    assert biggest["sector_or_asset_class"] in summary
    assert summary.startswith("Your biggest exposure is")
    assert logic.plain_exposure_summary(exposure.iloc[0:0]).startswith("This plan has no")


def test_beginner_metric_labels_replace_the_technical_names():
    app = _run("compare")
    text = _text_of(app)
    assert logic.BEGINNER_METRIC_LABELS == {
        "annualised_return": "Historical return",
        "annualised_volatility": "How much it moved",
        "max_drawdown": "Biggest historical fall",
        "average_turnover": "Trading activity",
    }
    # The technical terms stay available as the explanation beneath the table.
    assert "annualised volatility" in text.lower()
    assert "maximum drawdown" in text.lower()
    assert "turnover" in text.lower()


def test_sharpe_is_explained_in_plain_english_wherever_it_appears():
    assert logic.SHARPE_IN_PLAIN_ENGLISH == (
        "Return earned for the amount of risk taken."
    )
    evidence = next(
        e for e in _run_open("compare", "compare_evidence").expander
        if e.label == "See more evidence"
    )
    body = " ".join(str(m.value) for m in evidence.markdown)
    assert logic.SHARPE_IN_PLAIN_ENGLISH in body


@pytest.mark.parametrize("view", list(views.VIEWS))
def test_no_view_promises_advice_or_guaranteed_returns(view):
    text = _text_of(_run(view)).lower() + " " + _expander_labels(_run(view)).lower()
    for banned in (
        "we recommend", "you should buy", "you should invest", "guaranteed",
        "will return", "will outperform", "risk-free profit", "personalised advice",
        "financial advice for you", "suitable for you", "best for you",
        "expected future return", "we predict",
    ):
        assert banned not in text, f"{view}: {banned}"


def test_deep_links_still_open_the_right_screen_after_the_redesign():
    for view in views.VIEWS:
        app = _run(view)
        assert app.session_state["view"] == view
        assert _param(app, "view") == view

    # Both parameters must be set before the first run: the URL only seeds
    # session state on initial load, which is exactly the shared-link case.
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "factsheet"
    app.query_params["fund"] = "Crypto Risk Parity"
    app.run()
    assert not app.exception
    assert app.session_state["view"] == "factsheet"
    assert app.session_state["fund"] == "Crypto Risk Parity"
    assert _param(app, "fund") == "Crypto Risk Parity"


def test_navigation_buttons_update_the_url_for_back_and_forward():
    app = _run("overview")
    nav = next(b for b in app.sidebar.button if b.key == "nav_allocate")
    nav.click().run()
    assert app.session_state["view"] == "allocate"
    assert _param(app, "view") == "allocate"
    # Leaving the fact sheet clears the fund parameter, so no stale deep link.
    assert "fund" not in app.query_params


# ---------------------------------------------------------------------------
# Plan continuity between screens
# ---------------------------------------------------------------------------

def test_sanitise_plan_keeps_order_drops_unknowns_and_deduplicates(data):
    names = data.fund_names
    picked = [names[4], names[1], names[7]]
    assert logic.sanitise_plan(picked, names) == picked          # order preserved

    assert logic.sanitise_plan([names[2], "Ghost Fund", names[0]], names) == [
        names[2], names[0]
    ]
    assert logic.sanitise_plan([names[3], names[3], names[1]], names) == [
        names[3], names[1]
    ]
    assert logic.sanitise_plan(None, names) == []
    assert logic.sanitise_plan([], names) == []
    assert logic.sanitise_plan(["Ghost Fund"], names) == []
    # Never returns more funds than the allocation maths accepts.
    assert len(logic.sanitise_plan(names, names)) == logic.MAX_ALLOCATION_FUNDS


def test_add_to_plan_appends_without_duplicating(data):
    names = data.fund_names
    assert logic.add_to_plan([], names[0], names) == [names[0]]
    assert logic.add_to_plan([names[0]], names[3], names) == [names[0], names[3]]
    # Idempotent: adding a fund already in the plan changes nothing.
    plan = [names[0], names[3]]
    assert logic.add_to_plan(plan, names[3], names) == plan
    # A full plan makes room rather than silently ignoring the request.
    full = names[: logic.MAX_ALLOCATION_FUNDS]
    grown = logic.add_to_plan(full, names[9], names)
    assert len(grown) == logic.MAX_ALLOCATION_FUNDS
    assert grown[-1] == names[9]
    assert len(set(grown)) == len(grown)
    with pytest.raises(KeyError, match="unknown fund"):
        logic.add_to_plan([], "Ghost Fund", names)


def test_plan_readiness_matches_the_allocation_bounds(data):
    names = data.fund_names
    assert not logic.plan_is_ready([])
    assert logic.plan_is_ready(names[:1])            # one fund is now a valid plan
    assert logic.plan_is_ready(names[:2])
    assert logic.plan_is_ready(names[: logic.MAX_ALLOCATION_FUNDS])
    assert not logic.plan_is_ready(names[: logic.MAX_ALLOCATION_FUNDS + 1])
    assert logic.default_plan(names) == names[: logic.DEFAULT_PLAN_SIZE]


def test_compare_cta_carries_the_selected_funds_into_the_plan(data):
    """A non-default comparison selection must survive the jump."""
    chosen = [data.fund_names[5], data.fund_names[2]]
    app = _run("compare")
    app.multiselect[0].set_value(chosen).run()
    assert app.multiselect[0].value == chosen

    next(b for b in app.button if b.key == "cta_compare_plan").click().run()
    assert not app.exception
    assert app.session_state["view"] == "allocate"
    assert app.session_state[views.PLAN_STATE] == chosen
    # And the allocation multiselect actually shows them, in that order.
    assert app.multiselect[0].value == chosen


def test_preference_shortlist_survives_the_cta_into_the_plan(data):
    app = _run("overview")
    next(b for b in app.button if b.key == "pref_adventurous").click().run()
    shortlist = list(app.multiselect[0].value)
    assert shortlist == list(
        logic.preference_shortlist(data.fact_sheet, "adventurous")["fund_name"]
    )
    next(b for b in app.button if b.key == "cta_compare_plan").click().run()
    assert app.session_state["view"] == "allocate"
    assert app.multiselect[0].value == shortlist


def test_factsheet_cta_carries_that_exact_fund(data):
    from streamlit.testing.v1 import AppTest

    target = "Crypto Risk Parity"
    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "factsheet"
    app.query_params["fund"] = target
    app.run()
    assert app.session_state["fund"] == target

    next(b for b in app.button if b.key == "cta_factsheet").click().run()
    assert not app.exception
    assert app.session_state["view"] == "allocate"
    assert target in app.session_state[views.PLAN_STATE]
    assert target in app.multiselect[0].value


def test_adding_a_fund_preserves_an_existing_plan_without_duplicates(data):
    """Compare -> plan, then Fund details -> add: both funds must be present."""
    chosen = [data.fund_names[1], data.fund_names[4]]
    app = _run("compare")
    app.multiselect[0].set_value(chosen).run()
    next(b for b in app.button if b.key == "cta_compare_plan").click().run()
    assert app.multiselect[0].value == chosen

    # Go to a third fund's details and add it.
    extra = data.fund_names[8]
    next(b for b in app.sidebar.button if b.key == "nav2_factsheet").click().run()
    app.selectbox[0].set_value(extra).run()
    next(b for b in app.button if b.key == "cta_factsheet").click().run()

    plan = app.session_state[views.PLAN_STATE]
    assert plan == [*chosen, extra]
    assert len(set(plan)) == len(plan)

    # Adding the same fund again is a no-op, not a duplicate.
    next(b for b in app.sidebar.button if b.key == "nav2_factsheet").click().run()
    app.selectbox[0].set_value(extra).run()
    next(b for b in app.button if b.key == "cta_factsheet").click().run()
    assert app.session_state[views.PLAN_STATE] == [*chosen, extra]


def test_adding_one_fund_produces_a_complete_single_fund_plan(data):
    """One fund from Fund details is a finished plan, not a blocked one."""
    from streamlit.testing.v1 import AppTest

    target = "Equity Minimum Variance"
    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "factsheet"
    app.query_params["fund"] = target
    app.run()
    next(b for b in app.button if b.key == "cta_factsheet").click().run()

    assert app.session_state["view"] == "allocate"
    assert app.multiselect[0].value == [target]      # exactly one, nothing invented
    # The plan completes rather than blocking.
    assert app.success
    assert "100.00%" in " ".join(str(s.value) for s in app.success)
    assert app.number_input[1].value == pytest.approx(100.0)

    text = _text_of(app).lower()
    assert "add at least" not in text
    assert "where your money would sit" in text


def test_direct_allocation_link_gets_the_documented_fallback(data):
    app = _run("allocate")
    assert not app.exception
    assert app.multiselect[0].value == logic.default_plan(data.fund_names)
    assert app.session_state[views.PLAN_WIDGET] == logic.default_plan(data.fund_names)


def test_a_stale_or_invalid_stored_plan_is_cleaned_not_trusted(data):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "allocate"
    app.session_state[views.PLAN_STATE] = ["Ghost Fund", data.fund_names[6], "Another Ghost"]
    app.run()
    assert not app.exception
    assert app.multiselect[0].value == [data.fund_names[6]]

    # A wholly invalid stored plan falls back rather than rendering nothing.
    app2 = AppTest.from_file(APP_FILE, default_timeout=90)
    app2.query_params["view"] = "allocate"
    app2.session_state[views.PLAN_STATE] = ["Ghost Fund", "Another Ghost"]
    app2.run()
    assert not app2.exception
    assert app2.multiselect[0].value == logic.default_plan(data.fund_names)


def test_a_user_edit_is_not_overwritten_by_the_fallback(data):
    """Once the user edits the plan, nothing silently resets it."""
    app = _run("allocate")
    edited = [data.fund_names[7], data.fund_names[9]]
    app.multiselect[0].set_value(edited).run()
    assert app.multiselect[0].value == edited
    # A rerun triggered by another control must leave the selection alone.
    app.number_input[0].set_value(50_000.0).run()
    assert app.multiselect[0].value == edited


def test_allocation_cta_label_matches_its_destination():
    app = _run("allocate")
    button = next(b for b in app.button if b.key == "cta_allocate")
    assert button.label == "Explore market mood"
    # The label must not promise exposure analysis on a sentiment page.
    assert "exposure" not in button.label.lower()
    button.click().run()
    assert app.session_state["view"] == "sentiment"
    assert _param(app, "view") == "sentiment"


# ---------------------------------------------------------------------------
# Lazy rendering of expensive collapsed sections
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("view", "section", "label"),
    [
        ("compare", "compare_evidence", "See more evidence"),
        ("factsheet", "factsheet_drawdown", "See the falls along the way"),
        ("factsheet", "factsheet_holdings", "What it holds right now"),
        ("sentiment", "sentiment_coverage", "How news coverage varies"),
        ("sentiment", "sentiment_research", "Research lab"),
        ("method", "method_signal", "See how the sentiment signal works"),
    ],
)
def test_expensive_sections_are_closed_and_empty_until_opened(view, section, label):
    closed = _run(view)
    box = next(e for e in closed.expander if label in e.label)
    assert not box.proto.expanded
    # A closed section shows only its one-line placeholder.
    assert not box.dataframe
    assert "Opens on click" in " ".join(str(c.value) for c in box.caption)

    opened = _run_open(view, section)
    box = next(e for e in opened.expander if label in e.label)
    assert box.proto.expanded
    assert "Opens on click" not in " ".join(str(c.value) for c in box.caption)


def test_charts_are_not_built_for_closed_sections(monkeypatch):
    """The chart functions must not even be called while a section is shut."""
    calls: list[str] = []
    for name in ("risk_return_scatter", "growth_chart", "drawdown_chart",
                 "comparison_bar", "coverage_chart", "holdings_bar",
                 "fusion_effect_chart", "sensitivity_chart", "allocation_bar"):
        original = getattr(ch, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(ch, name, spy)

    calls.clear()
    _run("compare")
    # The compare screen draws no chart at all until "See more evidence" is opened.
    assert calls == [], calls

    calls.clear()
    _run_open("compare", "compare_evidence")
    assert "risk_return_scatter" in calls
    assert "growth_chart" in calls

    calls.clear()
    _run("method")
    assert "fusion_effect_chart" not in calls
    assert "sensitivity_chart" not in calls

    calls.clear()
    _run_open("method", "method_signal")
    assert "fusion_effect_chart" in calls
    assert "sensitivity_chart" in calls


def test_lazy_sections_do_not_leak_formulas_into_the_beginner_journey():
    """Lazy rendering must not change the progressive-disclosure guarantee."""
    for view in BEGINNER_JOURNEY:
        assert _visible_latex(_run(view)) == [], view
    # Opening a lazy section is a deliberate act, and only then may maths appear.
    opened = _run_open("method", "method_signal")
    signal = next(e for e in opened.expander
                  if e.label == "See how the sentiment signal works")
    assert signal.latex


def test_every_lazy_key_is_used_exactly_once():
    source = (ROOT / "src" / "app_views.py").read_text(encoding="utf-8")
    for name, key in views.LAZY_SECTIONS.items():
        assert source.count(f'LAZY_SECTIONS["{name}"]') == 1, name
        assert key.startswith("lazy_")
    assert len(set(views.LAZY_SECTIONS.values())) == len(views.LAZY_SECTIONS)


# ---------------------------------------------------------------------------
# One-to-five fund plans
# ---------------------------------------------------------------------------

def test_step_two_heading_states_one_to_five():
    text = _text_of(_run("allocate"))
    assert "Step 2 · Pick 1 to 5 funds" in text
    assert "Pick 2 to 5" not in text


def test_single_fund_plan_is_accepted_end_to_end(data):
    app = _run("allocate")
    solo = data.fund_names[3]
    app.multiselect[0].set_value([solo]).run()
    assert not app.exception

    assert app.multiselect[0].value == [solo]        # no second fund invented
    assert app.number_input[1].label == solo
    assert app.number_input[1].value == pytest.approx(100.0)
    assert app.success
    assert "100.00%" in " ".join(str(s.value) for s in app.success)
    assert not app.error


def test_single_fund_explanation_is_shown_and_non_blocking(data):
    app = _run("allocate")
    app.multiselect[0].set_value([data.fund_names[2]]).run()
    text = _text_of(app)

    assert ("Your plan uses one fund, so there is no diversification across Lightrade "
            "funds. The fund itself may still hold many underlying assets.") in text
    # Non-blocking: the results and the exposure chart are still rendered.
    assert "Here is where your money would sit" in text
    assert app.success
    assert not app.error
    # And the old blocking message is gone.
    assert "Add at least 1 more fund" not in text
    assert "we will not pick one for you" not in text


def test_single_fund_look_through_equals_that_funds_own_exposure(data):
    """A 100% one-fund plan must reproduce the fund's published allocation."""
    solo = data.fund_names[6]
    exposure = logic.look_through_exposure({solo: 100.0}, data.allocations, amount=10_000.0)
    published = logic.fund_allocation(data.allocations, solo)

    left = exposure.set_index("sector_or_asset_class")["exposure_share"].sort_index()
    right = published.set_index("sector_or_asset_class")["target_weight"].sort_index()
    assert list(left.index) == list(right.index)
    assert np.allclose(left.to_numpy(), right.to_numpy(), rtol=0.0, atol=1e-12)
    assert float(exposure["exposure_share"].sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(exposure["amount"].sum()) == pytest.approx(10_000.0, abs=1e-6)


def test_single_fund_plan_shows_crypto_when_the_fund_holds_it(data):
    """A crypto-only fund's plan must surface its crypto exposure."""
    crypto = next(f for f in data.fund_names if f.startswith("Crypto"))
    exposure = logic.look_through_exposure({crypto: 100.0}, data.allocations, amount=1_000.0)
    labels = set(exposure["sector_or_asset_class"])
    assert any("crypto" in str(label).lower() for label in labels)
    summary = logic.plain_exposure_summary(exposure)
    assert "cryptocurrency" in summary.lower()


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_plans_of_one_to_five_funds_all_build(data, count):
    app = _run("allocate")
    chosen = data.fund_names[:count]
    app.multiselect[0].set_value(chosen).run()
    assert not app.exception, count
    assert app.multiselect[0].value == chosen
    assert app.success, count
    assert not app.error, count
    # One weight input per selected fund, and they total 100%.
    weight_inputs = [n for n in app.number_input if n.label in set(chosen)]
    assert len(weight_inputs) == count
    assert sum(n.value for n in weight_inputs) == pytest.approx(100.0, abs=1e-6)


def test_zero_selected_funds_is_handled_safely(data):
    app = _run("allocate")
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.multiselect[0].value == []
    messages = " ".join(str(i.value) for i in app.info).lower()
    assert "pick at least 1 fund" in messages
    # Nothing is computed, and nothing is chosen on the user's behalf.
    assert not app.success
    assert "where your money would sit" not in _text_of(app).lower()


def test_six_funds_cannot_be_selected(data):
    """The cap is enforced by the widget, and by validation if it is bypassed."""
    app = _run("allocate")
    assert app.multiselect[0].proto.max_selections == logic.MAX_ALLOCATION_FUNDS == 5
    six = {fund: 100 / 6 for fund in data.fund_names[:6]}
    check = logic.validate_allocation(six)
    assert not check.valid
    assert "you have selected 6" in check.message


def test_multi_fund_weights_that_miss_one_hundred_are_still_rejected(data):
    app = _run("allocate")
    app.multiselect[0].set_value(data.fund_names[:2]).run()
    assert app.success

    app.number_input[1].set_value(30.0).run()        # 30 + 50 = 80%
    assert not app.exception
    assert app.error
    errors = " ".join(str(e.value) for e in app.error)
    assert "under 100%" in errors
    assert "never adjusted for you" in errors
    assert not app.success


def test_the_five_fund_cap_is_explained_without_promising_diversification():
    text = _text_of(_run("allocate"))
    assert ("Choose up to 5 funds to keep your plan easy to understand. More funds do "
            "not always mean better diversification because some funds hold similar "
            "assets.") in text
    assert ("Not sure? Two or three funds from your shortlist is a simple starting "
            "point, but choosing one fund is also allowed.") in text
    lowered = text.lower()
    for overclaim in ("more funds means better", "guarantees diversification",
                      "you should hold", "we recommend"):
        assert overclaim not in lowered, overclaim


def test_plan_signature_distinguishes_selections(data):
    """Weight boxes are keyed by this, so it must be stable and discriminating."""
    names = data.fund_names
    assert logic.plan_signature([names[0]], names) == "0"
    assert logic.plan_signature(names[:3], names) == "0-1-2"
    # Same funds, different order = different layout = different key.
    assert (logic.plan_signature([names[1], names[0]], names)
            != logic.plan_signature([names[0], names[1]], names))
    # Stable across calls, and defined for the empty case.
    assert logic.plan_signature(names[:2], names) == logic.plan_signature(names[:2], names)
    assert logic.plan_signature([], names) == "empty"
    assert logic.plan_signature(["Ghost Fund"], names) == "empty"


def test_changing_the_selection_reseeds_the_weights(data):
    """Otherwise a new selection inherits the old split and opens on an error.

    Three funds default to 33.34/33.33/33.33. Dropping to one fund must give
    100%, not a stranded 33.34%.
    """
    app = _run("allocate")
    assert len(app.multiselect[0].value) == 3
    assert app.success

    app.multiselect[0].set_value([data.fund_names[0]]).run()
    assert not app.exception
    assert app.number_input[1].value == pytest.approx(100.0)
    assert app.success
    assert not app.error

    # And back up to two funds, which must land on an even 50/50.
    app.multiselect[0].set_value(data.fund_names[:2]).run()
    weights = [n.value for n in app.number_input if n.label in set(data.fund_names[:2])]
    assert weights == [pytest.approx(50.0), pytest.approx(50.0)]
    assert app.success

    # A weight the user typed themselves survives an unrelated rerun.
    app.number_input[1].set_value(70.0).run()
    app.number_input[2].set_value(30.0).run()
    assert app.success
    app.number_input[0].set_value(250_000.0).run()      # change the amount only
    assert app.number_input[1].value == pytest.approx(70.0)
    assert app.number_input[2].value == pytest.approx(30.0)


def test_the_investable_universe_is_untouched(data):
    assert len(data.fund_names) == EXPECTED_FUNDS
    assert logic.MAX_ALLOCATION_FUNDS == 5
    assert logic.MIN_ALLOCATION_FUNDS == 1
    # The plan bounds are a UI rule; they never filter the fund universe.
    app = _run("allocate")
    assert list(app.multiselect[0].proto.options) == data.fund_names


# ---------------------------------------------------------------------------
# Optimiser diagnostics as app data
# ---------------------------------------------------------------------------

def test_diagnostics_load_and_validate(data):
    d = data.diagnostics
    assert len(d) == app_data.EXPECTED_DIAGNOSTIC_ROWS == 324
    assert not d.duplicated(["fund_name", "rebalance_date"]).any()

    ms = d[d["method"] == app_data.ADVANCED_METHOD]
    assert len(ms) == app_data.EXPECTED_MAX_SHARPE_ROWS == 108
    assert ms.groupby("asset_family").size().to_dict() == {
        "Combined": 36, "Equity": 36, "Crypto": 36
    }
    assert (ms["requested_method"] == app_data.ADVANCED_METHOD).all()

    fallback = ms[ms["used_defensive_fallback"]]
    normal = ms[~ms["used_defensive_fallback"]]
    assert (normal["objective_used"] == app_data.OBJECTIVE_NORMAL).all()
    assert (fallback["objective_used"] == app_data.OBJECTIVE_FALLBACK).all()
    assert fallback["no_positive_feasible_portfolio"].all()
    assert fallback["solver_success"].all()
    assert app_data.RESEARCH_SCENARIO_FUND not in set(d["fund_name"])


def test_diagnostics_health_fields(data):
    h = data.health
    assert h["diagnostic_rows"] == 324
    assert h["max_sharpe_windows"] == 108
    assert h["max_sharpe_fallbacks"] == 7
    assert h["max_sharpe_normal_solves"] == 101
    assert h["max_sharpe_fallbacks_by_family"] == {
        "Combined": 0, "Equity": 0, "Crypto": 7
    }


@pytest.mark.parametrize("broken", [
    "row_count", "duplicate", "objective", "fallback_reason", "solver",
])
def test_diagnostics_validation_rejects_a_corrupted_file(data, broken):
    frames = {name: getattr(data, name) for name in app_data._SPEC}
    d = data.diagnostics.copy()
    ms = d.index[d["method"] == app_data.ADVANCED_METHOD]
    fb = d.index[d["used_defensive_fallback"]]

    if broken == "row_count":
        d = d.iloc[:-1]
        match = "must hold 324 rows"
    elif broken == "duplicate":
        d = pd.concat([d.iloc[:-1], d.iloc[[0]]], ignore_index=True)
        match = "duplicate fund/rebalance"
    elif broken == "objective":
        d.loc[ms[0], "objective_used"] = "something_else"
        match = "does not report"
    elif broken == "fallback_reason":
        d.loc[fb[0], "no_positive_feasible_portfolio"] = False
        match = "no-positive-feasible"
    else:
        d.loc[fb[0], "solver_success"] = False
        match = "unsuccessful solver"

    with pytest.raises(app_data.ArtifactError, match=match):
        app_data.validate({**frames, "diagnostics": d})


def test_the_app_never_runs_an_optimiser(data):
    """The diagnostics are read; nothing recomputes them at request time.

    Checks the IMPORTS rather than the text, so an English sentence mentioning
    "identical portfolios" does not read as a dependency on the optimiser.
    """
    import ast

    banned = {"src.portfolios", "portfolios", "scipy", "scipy.optimize",
              "src.foundation", "src.fusion"}
    for name in ("app_data.py", "app_logic.py", "app_charts.py", "app_views.py"):
        tree = ast.parse((ROOT / "src" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in banned, f"{name}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "") not in banned, f"{name}: from {node.module}"
                if node.module == "src":
                    for alias in node.names:
                        assert alias.name not in banned, f"{name}: {alias.name}"


# ---------------------------------------------------------------------------
# Advanced lenses
# ---------------------------------------------------------------------------

def test_the_three_lenses_are_declared_separately():
    assert list(logic.ADVANCED_LENS_ORDER) == ["return", "sharpe", "volatility"]
    metrics = {k: v["metric"] for k, v in logic.ADVANCED_LENSES.items()}
    assert metrics == {
        "return": "annualised_return",
        "sharpe": "sharpe_ratio",
        "volatility": "annualised_volatility",
    }
    # All three are descending, and each has its own explanation and caveat.
    for key, spec in logic.ADVANCED_LENSES.items():
        assert spec["ascending"] is False, key
        assert spec["label"]
        text = f"{spec['explains']} {spec['does_not_mean']}".lower()
        assert "historical" in text or "in this sample" in text, key
        # Predictive CLAIMS are banned; a negation such as "it does not mean the
        # fund will return more" is exactly what these caveats are for.
        for banned in ("best fund", "we recommend", "suitable for", "you should",
                       "will outperform", "we predict", "expect it to"):
            assert banned not in text, (key, banned)
        assert "does not mean" in spec["does_not_mean"].lower(), key


def test_there_is_no_composite_aggressive_score():
    """Three questions, three answers - never averaged into one ranking."""
    # Look for a composite being COMPUTED, not for the comment forbidding one.
    source = (ROOT / "src" / "app_logic.py").read_text(encoding="utf-8").lower()
    for banned in ("aggressive_score", "combined_score", "overall_score",
                   "composite_score", "def composite"):
        assert banned not in source, banned
    # Each lens ranks on exactly one published column.
    assert len({v["metric"] for v in logic.ADVANCED_LENSES.values()}) == 3


@pytest.mark.parametrize("lens", ["return", "sharpe", "volatility"])
def test_each_lens_ranks_all_thirteen_funds_descending(data, lens):
    table = logic.rank_by_lens(data.fact_sheet, lens)
    assert len(table) == EXPECTED_FUNDS
    assert list(table.columns) == logic.ADVANCED_TABLE_COLUMNS
    assert list(table["historical_rank"]) == list(range(1, EXPECTED_FUNDS + 1))

    metric = logic.ADVANCED_LENSES[lens]["metric"]
    values = table["ranking_metric"].to_numpy()
    assert (np.diff(values) <= 1e-12).all(), "not descending"
    assert np.allclose(values, table[metric].to_numpy(), rtol=0.0)


def test_the_three_lenses_disagree(data):
    """The whole point of keeping them separate."""
    tops = {lens: logic.rank_by_lens(data.fact_sheet, lens)["fund_name"].iloc[0]
            for lens in logic.ADVANCED_LENS_ORDER}
    assert len(set(tops.values())) > 1, tops


def test_lens_ranking_is_deterministic_and_filterable(data):
    first = logic.rank_by_lens(data.fact_sheet, "sharpe")
    for _ in range(3):
        again = logic.rank_by_lens(data.fact_sheet, "sharpe")
        assert first.equals(again)

    equity = logic.rank_by_lens(data.fact_sheet, "sharpe", families=["Equity"])
    assert len(equity) == 5
    assert set(equity["asset_family"]) == {"Equity"}
    assert list(equity["historical_rank"]) == [1, 2, 3, 4, 5]

    ms = logic.rank_by_lens(data.fact_sheet, "return", methods=[app_data.ADVANCED_METHOD])
    assert len(ms) == 3
    assert set(ms["method"]) == {app_data.ADVANCED_METHOD}

    both = logic.rank_by_lens(data.fact_sheet, "return", families=["Crypto"],
                              methods=[app_data.ADVANCED_METHOD])
    assert list(both["fund_name"]) == ["Crypto Maximum Sharpe"]


def test_lens_filters_can_empty_the_table_and_unknown_lenses_are_rejected(data):
    empty = logic.rank_by_lens(data.fact_sheet, "return", families=[])
    assert empty.empty
    assert list(empty.columns) == logic.ADVANCED_TABLE_COLUMNS
    assert logic.rank_by_lens(data.fact_sheet, "return", methods=["Nope"]).empty

    with pytest.raises(KeyError, match="unknown lens"):
        logic.rank_by_lens(data.fact_sheet, "aggressive")


def test_lens_ties_break_deterministically():
    frame = pd.DataFrame({
        "fund_name": ["Zeta", "Alpha", "Mid"],
        "asset_family": ["Equity"] * 3, "method": ["Equal Weight"] * 3,
        "annualised_return": [0.10, 0.10, 0.05],
        "annualised_volatility": [0.2, 0.2, 0.2], "sharpe_ratio": [0.5, 0.5, 0.5],
        "max_drawdown": [-0.1] * 3, "average_turnover": [0.03] * 3,
    })
    table = logic.rank_by_lens(frame, "return")
    assert list(table["fund_name"]) == ["Alpha", "Zeta", "Mid"]


# ---------------------------------------------------------------------------
# Corrected preference shortlist
# ---------------------------------------------------------------------------

def test_adventurous_leads_with_the_highest_volatility_funds(data):
    bands = logic.preference_bands(data.fact_sheet)
    vols = data.fact_sheet.set_index("fund_name")["annualised_volatility"]
    band = sorted((f for f in bands.index if bands[f] == "adventurous"),
                  key=lambda f: -vols[f])

    shortlist = logic.preference_shortlist(data.fact_sheet, "adventurous")
    assert list(shortlist["fund_name"]) == band[:logic.SHORTLIST_SIZE]
    listed = shortlist["annualised_volatility"].to_numpy()
    assert (np.diff(listed) <= 0).all(), "not descending by volatility"


def test_steady_leads_with_the_lowest_volatility_funds(data):
    bands = logic.preference_bands(data.fact_sheet)
    vols = data.fact_sheet.set_index("fund_name")["annualised_volatility"]
    band = sorted((f for f in bands.index if bands[f] == "steady"), key=lambda f: vols[f])

    shortlist = logic.preference_shortlist(data.fact_sheet, "steady")
    assert list(shortlist["fund_name"]) == band[:logic.SHORTLIST_SIZE]
    listed = shortlist["annualised_volatility"].to_numpy()
    assert (np.diff(listed) >= 0).all(), "not ascending by volatility"


def test_balanced_is_centred_not_biased_to_the_lower_edge(data):
    bands = logic.preference_bands(data.fact_sheet)
    vols = data.fact_sheet.set_index("fund_name")["annualised_volatility"]
    band = [f for f in bands.index if bands[f] == "balanced"]
    centre = float(np.median([vols[f] for f in band]))

    shortlist = logic.preference_shortlist(data.fact_sheet, "balanced")
    chosen = [abs(vols[f] - centre) for f in shortlist["fund_name"]]
    others = sorted(abs(vols[f] - centre) for f in band)[:logic.SHORTLIST_SIZE]
    assert sorted(chosen) == pytest.approx(others)
    # And the lead fund is not simply the calmest of the band.
    calmest = min(band, key=lambda f: vols[f])
    if len(band) > logic.SHORTLIST_SIZE:
        assert shortlist["fund_name"].iloc[0] != calmest


def test_every_shortlist_keeps_its_size_and_band(data):
    bands = logic.preference_bands(data.fact_sheet)
    for preference in logic.PREFERENCE_ORDER:
        shortlist = logic.preference_shortlist(data.fact_sheet, preference)
        assert len(shortlist) == logic.SHORTLIST_SIZE == 3, preference
        assert (shortlist["fund_name"].map(bands) == preference).all(), preference


def test_the_preference_cards_never_blend_return_sharpe_and_volatility(data):
    """The card promises tolerance for movement, so only volatility may order it."""
    for preference in logic.PREFERENCE_ORDER:
        shortlist = logic.preference_shortlist(data.fact_sheet, preference)
        # Reordering the fact sheet by return or Sharpe must not change the result.
        by_return = data.fact_sheet.sort_values("annualised_return")
        by_sharpe = data.fact_sheet.sort_values("sharpe_ratio", ascending=False)
        for reordered in (by_return, by_sharpe):
            other = logic.preference_shortlist(reordered.reset_index(drop=True), preference)
            assert list(other["fund_name"]) == list(shortlist["fund_name"]), preference
    # The reason text describes movement, never performance.
    reason = logic.preference_shortlist(data.fact_sheet, "adventurous")["match_reason"].iloc[0]
    assert "moved about" in reason
    assert "return" not in reason.lower()


# ---------------------------------------------------------------------------
# Maximum Sharpe disclosure logic
# ---------------------------------------------------------------------------

def test_fallback_and_normal_counts_come_from_the_diagnostics(data):
    fund = "Crypto Maximum Sharpe"
    assert logic.fallback_rebalances(data.diagnostics, fund) == 7
    assert logic.normal_rebalances(data.diagnostics, fund) == 29
    assert logic.total_rebalances(data.diagnostics, fund) == 36
    for other in ("Combined Maximum Sharpe", "Equity Maximum Sharpe"):
        assert logic.fallback_rebalances(data.diagnostics, other) == 0
        assert logic.total_rebalances(data.diagnostics, other) == 36


def test_latest_crypto_share_of_the_combined_maximum_sharpe_fund(data):
    share = logic.latest_crypto_share(data.allocations, "Combined Maximum Sharpe")
    assert share == pytest.approx(0.1567, abs=5e-4)
    # An equity-only fund holds none.
    assert logic.latest_crypto_share(data.allocations, "Equity Maximum Sharpe") == 0.0
    # A crypto-only fund is entirely crypto.
    assert logic.latest_crypto_share(
        data.allocations, "Crypto Maximum Sharpe") == pytest.approx(1.0, abs=1e-9)


def test_combined_and_equity_maximum_sharpe_overlap(data):
    overlap = logic.holdings_overlap(
        data.holdings, "Combined Maximum Sharpe", "Equity Maximum Sharpe")
    assert overlap == pytest.approx(0.8412, abs=5e-4)
    # A fund overlaps itself completely.
    assert logic.holdings_overlap(
        data.holdings, "Equity Maximum Sharpe", "Equity Maximum Sharpe"
    ) == pytest.approx(1.0, abs=1e-9)
    # Disjoint universes share nothing.
    assert logic.holdings_overlap(
        data.holdings, "Crypto Maximum Sharpe", "Equity Maximum Sharpe"
    ) == pytest.approx(0.0, abs=1e-9)


def test_maximum_sharpe_turnover_is_materially_higher_than_risk_parity(data):
    for family in ("Combined", "Equity", "Crypto"):
        result = logic.turnover_comparison(
            data.fact_sheet, f"{family} Maximum Sharpe", f"{family} Risk Parity")
        assert result["fund_turnover"] > result["versus_turnover"], family
        assert result["ratio"] > 2.0, family
        assert result["difference"] > 0.05, family


# ---------------------------------------------------------------------------
# The corrected "How it works" view
# ---------------------------------------------------------------------------

def test_how_it_works_names_four_core_methods():
    app = _run("method")
    text = _text_of(app)
    assert app_data.CORE_METHODS == (
        "Equal Weight", "Minimum Variance", "Risk Parity", "Maximum Sharpe")
    for method in app_data.CORE_METHODS:
        assert method in text, method
    # The stale "three methods" framing must be gone.
    lowered = text.lower()
    assert "three ways of deciding" not in lowered
    assert "four ways of deciding" in lowered or "four core" in lowered
    assert "the other two have to beat" not in lowered


def test_maximum_sharpe_is_explained_in_plain_english_first():
    text = _text_of(_run("method"))
    assert ("Use past returns and co-movements to look for the highest estimated "
            "return per unit of risk.") in text
    lowered = text.lower()
    for clarification in ("estimate, not the sharpe ratio it went on to earn",
                          "estimates move around a lot",
                          "concentrates at the per-asset weight limit",
                          "trades substantially more",
                          "not always lead its family"):
        assert clarification in lowered, clarification


def test_the_maximum_sharpe_equation_stays_inside_the_maths_expander():
    app = _run("method")
    assert _visible_latex(app) == []
    maths = next(e for e in app.expander if e.label == "Show the maths")
    assert not maths.proto.expanded
    formulas = " ".join(latex.value for latex in maths.latex)
    assert r"\frac{w'\mu}{\sqrt{w'\Sigma w}}" in formulas
    body = " ".join(str(m.value) for m in maths.markdown).lower()
    assert "risk-free rate is zero" in body
    assert "historical estimation window only" in body


def test_the_defensive_fallback_is_explained_and_counted_from_data(data):
    app = _run("method")
    maths = next(e for e in app.expander if e.label == "Show the maths")
    body = " ".join(str(m.value) for m in maths.markdown)
    assert ("If the weight limits leave no portfolio with a positive estimated return, "
            "the fund temporarily uses Minimum Variance instead of chasing a "
            "less-negative Sharpe ratio by taking more risk.") in body

    captions = " ".join(str(c.value) for c in maths.markdown)
    fallbacks = data.health["max_sharpe_fallbacks_by_family"]["Crypto"]
    assert f"{fallbacks} of 36 Crypto rebalances" in captions
    assert fallbacks == 7


# ---------------------------------------------------------------------------
# Maximum Sharpe fact-sheet disclosures
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Fund details: how market news connects to this fund
# ---------------------------------------------------------------------------

SENTIMENT_HEADING = "How market news connects to this fund"
SENTIMENT_EXPANDER = "See the news connection and history"
DIRECT_HEADLINE = "News sentiment helps set this fund's weights."
EXPOSURE_HEADLINE = "News sentiment does not set this fund's weights."
NO_LINK_HEADLINE = "This fund has no supported news-sentiment link."


def _factsheet_open(fund: str):
    """Fund details with the sentiment section expanded."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "factsheet"
    app.query_params["fund"] = fund
    app.session_state[views.LAZY_SECTIONS["factsheet_sentiment"]] = True
    app.run()
    return app


def _link_row(fund: str):
    return app_data.read_artifacts().sentiment_fund_links.set_index("fund_name").loc[fund]


@pytest.mark.parametrize("fund", ALL_FUNDS)
def test_every_fund_details_page_renders_the_connection_section(fund):
    app = _factsheet(fund)
    assert not app.exception
    text = _text_of(app)
    assert SENTIMENT_HEADING in text
    assert SENTIMENT_EXPANDER in _expander_labels(app)


def test_the_direct_fund_says_the_score_helps_set_its_weights():
    text = _text_of(_factsheet(app_data.FUSED_FUND))
    assert DIRECT_HEADLINE in text
    assert "only published fund whose weights use the sector news score" in text
    assert "monthly rebalance" in text
    assert "not an expected return" in text
    assert EXPOSURE_HEADLINE not in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS
                                  if not f.startswith("Crypto") and f != app_data.FUSED_FUND])
def test_every_exposure_fund_says_the_score_does_not_set_its_weights(fund):
    text = _text_of(_factsheet(fund))
    assert EXPOSURE_HEADLINE in text
    assert "did not choose or change these weights" in text
    assert DIRECT_HEADLINE not in text
    assert NO_LINK_HEADLINE not in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS
                                  if not f.startswith("Crypto") and f != app_data.FUSED_FUND])
def test_the_displayed_mapped_share_matches_the_artifact(fund):
    text = _text_of(_factsheet(fund))
    share = float(_link_row(fund)["mapped_weight_share_latest"])
    assert f"{share * 100:.1f}%" in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS if f.startswith("Combined")])
def test_combined_funds_explain_the_uncovered_crypto_sleeve(fund):
    text = _text_of(_factsheet(fund))
    unmapped = float(_link_row(fund)["unmapped_weight_share_latest"])
    assert f"{unmapped * 100:.1f}%" in text
    assert "cryptocurrencies, which the equity-news dataset does not cover" in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS if f.startswith("Crypto")])
def test_every_crypto_fund_states_it_has_no_supported_link(fund):
    text = _text_of(_factsheet(fund))
    assert NO_LINK_HEADLINE in text
    assert "no supported holding-level news signal" in text
    assert "covers the equity sectors, not cryptocurrencies" in text
    assert "Not covered does not mean neutral" in text
    assert "positive or negative either" in text


@pytest.mark.parametrize("fund", ALL_FUNDS)
def test_no_fund_details_page_shows_internal_or_research_labels(fund):
    app = _factsheet(fund)
    surface = (_text_of(app) + " " + _expander_labels(app))
    assert "[Research]" not in surface
    row = _link_row(fund)
    scenario = str(row["overlay_scenario_name"] or "").strip()
    if scenario and scenario.lower() != "nan":
        assert scenario not in surface
    for internal in ("connection_class", "sets_weights", "mapped_weight_share",
                     "overlay_scenario_name"):
        assert internal not in surface
    for raw in ("class: direct", "class: exposure", "class: none",
                "connection: direct", "connection: exposure"):
        assert raw not in surface


@pytest.mark.parametrize("fund", ALL_FUNDS)
def test_the_connection_section_uses_no_advice_or_forecast_language(fund):
    text = _text_of(_factsheet(fund)).lower()
    for banned in ("we recommend", "you should buy", "you should sell", "will outperform",
                   "expected to rise", "expected to fall", "significant at",
                   "statistically significant", "predicts"):
        assert banned not in text, banned


def test_the_old_news_tilted_card_is_gone():
    """Its role is covered more accurately by the generic connection section."""
    text = _text_of(_factsheet(app_data.FUSED_FUND))
    assert "This is the news-tilted fund" not in text
    source = (ROOT / "src" / "app_views.py").read_text(encoding="utf-8")
    assert "This is the news-tilted fund" not in source


def test_the_sentiment_expander_is_closed_by_default_on_every_fund():
    for fund in ALL_FUNDS:
        app = _factsheet(fund)
        box = next(e for e in app.expander if e.label == SENTIMENT_EXPANDER)
        assert not box.proto.expanded, fund
        assert "Current news coverage, historical mood periods, and uncertainty." in (
            _text_of(app) + " " + " ".join(c.value for c in app.caption))


def test_no_sentiment_chart_is_built_while_the_expander_is_closed(monkeypatch):
    """The three builders are the expensive part; a closed section must skip them."""
    from src import app_charts

    calls = []
    for name in ("sentiment_exposure_bar", "mood_period_return_bar",
                 "mood_contrast_interval_chart"):
        original = getattr(app_charts, name)

        def recorder(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(app_charts, name, recorder)

    _factsheet("Combined Risk Parity")
    assert calls == []

    _factsheet_open("Combined Risk Parity")
    assert sorted(set(calls)) == ["mood_contrast_interval_chart",
                                  "mood_period_return_bar", "sentiment_exposure_bar"]


@pytest.mark.parametrize("fund", ALL_FUNDS)
def test_opening_the_section_renders_all_three_charts(fund):
    app = _factsheet_open(fund)
    assert not app.exception
    text = _text_of(app)
    assert "Current news coverage" in text
    assert "Historical mood periods" in text
    assert "Uncertainty check" in text
    # AppTest exposes no plotly accessor, so the three figures are proven two
    # ways: their headings and captions here, and the builder-call recorder in
    # `test_no_sentiment_chart_is_built_while_the_expander_is_closed`.
    assert "Teal marks an equity sector" in text
    assert "95% resampled interval" in text


def test_the_opened_section_keeps_low_apart_from_negative():
    text = _text_of(_factsheet_open("Equity Risk Parity"))
    assert "Low means low relative to prior history, not negative news" in text
    assert "low and still positive" in text
    assert "before</b> that date" in text or "before" in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS if f.startswith("Crypto")])
def test_crypto_funds_explain_the_earlier_date_alignment(fund):
    text = _text_of(_factsheet_open(fund))
    assert "trade at weekends" in text
    assert "most recent earlier equity trading date" in text
    assert "same equity trading date" not in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS if not f.startswith("Crypto")])
def test_equity_calendar_funds_explain_same_date_alignment(fund):
    text = _text_of(_factsheet_open(fund))
    assert "same equity trading date" in text
    assert "most recent earlier equity trading date" not in text


def test_the_opened_section_explains_the_three_charts():
    text = _text_of(_factsheet_open("Combined Equal Weight"))
    assert "Teal marks an equity sector the news dataset covers" in text
    assert "does not mean sentiment selected the weight" in text
    assert "95% resampled interval" in text
    assert "marks no historical difference" in text
    assert "wider line means more uncertainty" in text
    assert "not a forecast" in text
    for banned in ("significant", "p-value", "verdict"):
        assert banned not in text.lower()


def test_the_section_appears_on_no_other_route():
    for view in ("overview", "compare", "allocate", "sentiment", "method", "advanced"):
        app = _run_open(view, *views.LAZY_SECTIONS)
        text = _text_of(app) + " " + _expander_labels(app)
        assert SENTIMENT_HEADING not in text, view
        assert SENTIMENT_EXPANDER not in text, view


def test_the_fund_deep_link_and_plan_button_still_work():
    app = _factsheet("Crypto Risk Parity")
    assert app.session_state["fund"] == "Crypto Risk Parity"
    assert _param(app, "fund") == "Crypto Risk Parity"
    assert app.selectbox(key="fund").value == "Crypto Risk Parity"

    button = next(b for b in app.button if b.key == "cta_factsheet")
    button.click().run()
    assert app.session_state["view"] == "allocate"
    assert "Crypto Risk Parity" in app.session_state[views.PLAN_STATE]


def test_the_fund_selector_still_switches_funds():
    app = _factsheet("Equity Equal Weight")
    app.selectbox(key="fund").set_value("Equity Minimum Variance").run()
    assert not app.exception
    text = _text_of(app)
    assert "Equity Minimum Variance" in text
    assert SENTIMENT_HEADING in text


# ---------------------------------------------------------------------------
# Market mood: the current reading, and how it connects to one fund
# ---------------------------------------------------------------------------

MOOD_CONNECTION_HEADING = "How does this connect to a fund?"


def _mood(fund: str | None = None, **params):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "sentiment"
    if fund is not None:
        app.query_params["fund"] = fund
    for key, value in params.items():
        app.query_params[key] = value
    app.run()
    return app


def test_the_market_mood_headline_reports_the_classified_reading():
    text = _text_of(_mood())
    assert "29 Dec 2023" in text
    assert "+0.061" in text
    assert "positive" in text
    assert "low relative to prior history" in text.lower()


def test_the_headline_separates_positive_from_low():
    text = _text_of(_mood())
    assert "above zero" in text
    assert "bottom third of everything observed" in text
    assert "A low reading can still be a positive one" in text
    # The page DENIES the reading is bad; only an assertive form would be wrong.
    assert "Low does not mean negative, and it does not mean bad news" in text
    for banned in ("bearish", "unfavourable", "unfavorable", "is bad news",
                   "means bad news"):
        assert banned not in text.lower(), banned


def test_the_headline_explains_the_one_day_lag():
    text = _text_of(_mood())
    assert "lagged by one trading day" in text
    assert "never be paired with the same" in text


def test_the_page_separates_the_raw_sector_series_from_the_lagged_one():
    text = _text_of(_mood())
    assert "raw same-day" in text
    assert "one-day-lagged, market-wide" in text
    assert "news it could not have seen" in text


def test_the_three_connection_counts_come_from_the_link_table():
    app = _mood()
    counts = {metric.label: metric.value for metric in app.metric}
    assert counts["News helps set weights"] == "1"
    assert counts["News describes holdings only"] == "8"
    assert counts["No supported link"] == "4"

    links = app_data.read_artifacts().sentiment_fund_links
    observed = links["connection_class"].value_counts().to_dict()
    assert int(counts["News helps set weights"]) == observed["direct"]
    assert int(counts["News describes holdings only"]) == observed["exposure"]
    assert int(counts["No supported link"]) == observed["none"]
    assert MOOD_CONNECTION_HEADING in _text_of(app)


def test_the_mood_selector_lists_every_fund_in_canonical_order():
    app = _mood()
    selector = app.selectbox(key=views.SENTIMENT_FUND_WIDGET)
    assert list(selector.options) == app_data.read_artifacts().fund_names
    assert len(selector.options) == EXPECTED_FUNDS


@pytest.mark.parametrize("fund", ALL_FUNDS)
def test_a_fund_deep_link_seeds_the_mood_selector(fund):
    app = _mood(fund)
    assert not app.exception
    assert app.session_state[views.SENTIMENT_FUND_WIDGET] == fund
    assert app.selectbox(key=views.SENTIMENT_FUND_WIDGET).value == fund
    assert _param(app, "fund") == fund


def test_choosing_another_fund_updates_the_url_without_bouncing():
    app = _mood("Equity Equal Weight")
    app.selectbox(key=views.SENTIMENT_FUND_WIDGET).set_value("Crypto Risk Parity").run()
    assert app.session_state[views.SENTIMENT_FUND_WIDGET] == "Crypto Risk Parity"
    assert _param(app, "fund") == "Crypto Risk Parity"
    assert "no supported holding-level signal" in _text_of(app)

    app.run()      # an ordinary rerun must not revert the selection
    assert app.session_state[views.SENTIMENT_FUND_WIDGET] == "Crypto Risk Parity"
    assert _param(app, "fund") == "Crypto Risk Parity"


def test_an_external_url_change_moves_the_mood_selector():
    app = _mood("Equity Equal Weight")
    app.query_params["fund"] = "Combined Risk Parity"
    app.run()
    assert app.session_state[views.SENTIMENT_FUND_WIDGET] == "Combined Risk Parity"
    assert _param(app, "fund") == "Combined Risk Parity"


@pytest.mark.parametrize("bad", ["Ghost Fund", "", "Equity Risk Parity;drop"])
def test_an_invalid_fund_parameter_is_corrected(bad):
    app = _mood(bad)
    assert not app.exception
    selected = app.session_state[views.SENTIMENT_FUND_WIDGET]
    assert selected in app_data.read_artifacts().fund_names
    assert _param(app, "fund") == selected


def test_the_direct_fund_copy_on_market_mood():
    text = _text_of(_mood(app_data.FUSED_FUND))
    assert "News sentiment helps set this fund's weights." in text
    assert "only published fund whose monthly weights use the news score" in text
    assert "changes how the fund is built" in text
    assert "does not imply higher future returns" in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS
                                  if not f.startswith("Crypto") and f != app_data.FUSED_FUND])
def test_the_exposure_copy_on_market_mood(fund):
    text = _text_of(_mood(fund))
    links = app_data.read_artifacts().sentiment_fund_links.set_index("fund_name")
    mapped = float(links.loc[fund, "mapped_weight_share_latest"])
    assert "News sentiment does not set this fund's weights." in text
    assert f"{mapped * 100:.1f}%" in text
    assert "did not select or change these weights" in text
    assert "which holdings can be discussed using sector news" in text
    if fund.startswith("Combined"):
        unmapped = float(links.loc[fund, "unmapped_weight_share_latest"])
        assert f"{unmapped * 100:.1f}%" in text
        assert "in cryptocurrencies, which this dataset does not cover" in text


@pytest.mark.parametrize("fund", [f for f in ALL_FUNDS if f.startswith("Crypto")])
def test_the_no_link_copy_on_market_mood(fund):
    text = _text_of(_mood(fund))
    assert "This fund has no supported news-sentiment link." in text
    assert "equity-sector news, not cryptocurrency news" in text
    assert "no supported holding-level signal" in text
    assert "Not covered does not mean neutral" in text


@pytest.mark.parametrize("fund", ALL_FUNDS)
def test_market_mood_shows_the_snapshot_date_and_no_internal_labels(fund):
    app = _mood(fund)
    surface = _text_of(app) + " " + _expander_labels(app)
    assert "01 Dec 2023" in surface
    assert "[Research]" not in surface
    row = app_data.read_artifacts().sentiment_fund_links.set_index("fund_name").loc[fund]
    scenario = str(row["overlay_scenario_name"] or "").strip()
    if scenario and scenario.lower() != "nan":
        assert scenario not in surface
    for internal in ("connection_class", "sets_weights", "overlay_scenario_name"):
        assert internal not in surface
    for banned in ("we recommend", "you should buy", "you should sell", "will outperform",
                   "expected to rise", "ranked", "top pick"):
        assert banned not in surface.lower(), banned


def test_the_mood_button_opens_the_fact_sheet_for_that_fund():
    app = _mood("Combined Maximum Sharpe")
    button = next(b for b in app.button if b.key == "cta_mood_factsheet")
    button.click().run()
    assert app.session_state["view"] == "factsheet"
    assert app.session_state["fund"] == "Combined Maximum Sharpe"
    assert _param(app, "fund") == "Combined Maximum Sharpe"
    assert "How market news connects to this fund" in _text_of(app)


def _plan_of(app):
    """AppTest's session state has no .get(), so read it defensively."""
    return (list(app.session_state[views.PLAN_STATE])
            if views.PLAN_STATE in app.session_state else None)


def test_the_mood_button_does_not_touch_the_plan():
    app = _mood("Combined Maximum Sharpe")
    before = _plan_of(app)
    next(b for b in app.button if b.key == "cta_mood_factsheet").click().run()
    after = _plan_of(app)
    assert after == before
    assert "Combined Maximum Sharpe" not in (after or [])


def test_market_mood_builds_none_of_the_three_detailed_charts(monkeypatch):
    """Those stay behind progressive disclosure on Fund details."""
    from src import app_charts

    calls = []
    for name in ("sentiment_exposure_bar", "mood_period_return_bar",
                 "mood_contrast_interval_chart"):
        original = getattr(app_charts, name)

        def recorder(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(app_charts, name, recorder)

    _run_open("sentiment", *views.LAZY_SECTIONS)
    assert calls == []


def test_the_fund_parameter_is_dropped_when_leaving_market_mood():
    app = _mood("Crypto Equal Weight")
    assert _param(app, "fund") == "Crypto Equal Weight"
    next(b for b in app.sidebar.button if b.key == "nav_allocate").click().run()
    assert app.session_state["view"] == "allocate"
    assert "fund" not in app.query_params


def test_the_fund_parameter_survives_a_move_to_fund_details():
    app = _mood("Crypto Equal Weight")
    next(b for b in app.button if b.key == "cta_mood_factsheet").click().run()
    assert app.session_state["view"] == "factsheet"
    assert _param(app, "fund") == "Crypto Equal Weight"


def test_the_existing_market_mood_controls_still_work():
    app = _mood()
    assert not app.exception
    sectors = app.multiselect[0]
    assert len(sectors.value) == 3
    sectors.set_value([]).run()
    assert "Pick at least one sector." in _text_of(app)
    assert MOOD_CONNECTION_HEADING not in _text_of(app)

    app = _mood()
    labels = _expander_labels(app)
    for expected in ("Sector-by-sector detail", "How news coverage varies", "Research lab"):
        assert any(expected in label for label in [labels]), expected
    assert "What this score does and does not tell you" in _text_of(app)
    assert any(b.key == "cta_sentiment" for b in app.button)


def test_the_connection_section_is_only_on_market_mood():
    for view in ("overview", "compare", "allocate", "method", "advanced", "factsheet"):
        app = _run_open(view, *views.LAZY_SECTIONS)
        assert MOOD_CONNECTION_HEADING not in _text_of(app), view


def test_fund_details_and_advanced_links_still_behave():
    sheet = _factsheet("Equity Minimum Variance")
    assert sheet.session_state["fund"] == "Equity Minimum Variance"
    assert _param(sheet, "fund") == "Equity Minimum Variance"
    assert "lens" not in sheet.query_params

    advanced = _advanced("volatility")
    assert advanced.session_state[views.LENS_WIDGET] == "volatility"
    assert _param(advanced, "lens") == "volatility"
    assert "fund" not in advanced.query_params


def _factsheet(fund: str):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "factsheet"
    app.query_params["fund"] = fund
    app.run()
    return app


@pytest.mark.parametrize("fund", ["Combined Maximum Sharpe", "Equity Maximum Sharpe",
                                  "Crypto Maximum Sharpe"])
def test_maximum_sharpe_fact_sheets_carry_the_method_disclosure(fund, data):
    text = _text_of(_factsheet(fund))
    assert "How this Maximum Sharpe fund was built" in text
    lowered = text.lower()
    assert "highest <b>estimated</b> return".replace("<b>", "").replace("</b>", "") \
        in lowered.replace("<b>", "").replace("</b>", "")
    assert "historical evidence only" in lowered
    assert "not a prediction and not a recommendation" in lowered
    # The realised record, the fallback count, and the concentration are all stated.
    row = logic.fact_sheet_row(data.fact_sheet, fund)
    assert logic.format_percent(row["annualised_return"], 1).replace("%", "") in text
    assert f"{row['sharpe_ratio']:.3f}" in text
    fallbacks = logic.fallback_rebalances(data.diagnostics, fund)
    assert (f"{fallbacks} of 36" in text) if fallbacks else ("all 36 rebalances" in text)


def test_only_the_combined_maximum_sharpe_sheet_explains_the_crypto_sleeve(data):
    combined = _text_of(_factsheet("Combined Maximum Sharpe"))
    assert "What “Combined” means here" in combined
    assert "opportunity set" in combined
    assert "does not guarantee a fixed cryptocurrency allocation" in combined
    share = logic.latest_crypto_share(data.allocations, "Combined Maximum Sharpe")
    overlap = logic.holdings_overlap(
        data.holdings, "Combined Maximum Sharpe", "Equity Maximum Sharpe")
    assert logic.format_percent(share, 1) in combined
    assert logic.format_percent(overlap, 1) in combined

    for other in ("Equity Maximum Sharpe", "Crypto Maximum Sharpe"):
        assert "What “Combined” means here" not in _text_of(_factsheet(other))


@pytest.mark.parametrize("fund", ["Equity Risk Parity", "Combined Equal Weight",
                                  "Crypto Minimum Variance",
                                  "Equity Risk Parity + Sentiment"])
def test_non_maximum_sharpe_fact_sheets_have_no_method_card(fund):
    text = _text_of(_factsheet(fund))
    assert "How this Maximum Sharpe fund was built" not in text
    assert "What “Combined” means here" not in text


# ---------------------------------------------------------------------------
# Copy hygiene
# ---------------------------------------------------------------------------

def test_the_product_audience_describes_a_two_layer_product():
    audience = app_data.PRODUCT_AUDIENCE
    assert "everyday investors" in audience
    assert "guided plain-English journey" in audience
    assert "experienced investors" in audience
    assert "detailed evidence and controls" in audience
    # The guided journey is still the default: no advanced route exists yet.
    assert views.DEFAULT_VIEW == "overview"
    assert set(views.VIEWS) == {"overview", "compare", "factsheet", "allocate",
                                "sentiment", "method", "advanced", "rewards"}
    assert len(views.VIEWS) == 8


def test_no_stale_fund_counts_or_three_method_copy_remain():
    for name in ("app_data.py", "app_logic.py", "app_charts.py", "app_views.py"):
        source = (ROOT / "src" / name).read_text(encoding="utf-8")
        lowered = source.lower()
        for stale in ("three methods", "ten funds", "nine funds",
                      "nine return-only", "week 9", "eleventh fund",
                      "fourteenth fund", "ten published funds", "one of the ten"):
            assert stale not in lowered, f"{name}: {stale}"


def test_no_assignment_or_marking_language_in_the_app():
    for name in ("app_data.py", "app_logic.py", "app_charts.py", "app_views.py"):
        lowered = (ROOT / "src" / name).read_text(encoding="utf-8").lower()
        # Word boundaries: "marker" is chart vocabulary, "marking" would not be.
        for banned in ("rubric", "marking", "grade", "teacher", "assignment",
                       "coursework", "submission"):
            assert not re.search(rf"\b{banned}\b", lowered), f"{name}: {banned}"


# ---------------------------------------------------------------------------
# Advanced fund explorer
# ---------------------------------------------------------------------------

def _advanced(lens: str | None = None, **params):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.query_params["view"] = "advanced"
    if lens is not None:
        app.query_params["lens"] = lens
    for key, value in params.items():
        app.query_params[key] = value
    app.run()
    return app


def test_the_advanced_route_is_reachable_and_secondary():
    app = _advanced()
    assert not app.exception
    assert app.session_state["view"] == "advanced"
    assert _param(app, "view") == "advanced"
    assert views.VIEWS["advanced"] == "Advanced fund explorer"

    labels = [b.label for b in app.sidebar.button]
    assert "Advanced fund explorer" in labels
    # It lights the Choose-a-fund stage rather than adding a fifth stage.
    primaries = [b for b in app.sidebar.button if b.proto.type == "primary"]
    assert len(primaries) == 1
    assert "Choose a fund" in primaries[0].label


def test_the_default_landing_page_is_still_the_everyday_overview():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_FILE, default_timeout=90)
    app.run()
    assert app.session_state["view"] == "overview"
    assert views.PROMISE in _text_of(app)


def test_compare_offers_a_subtle_way_into_the_advanced_explorer():
    app = _run("compare")
    button = next(b for b in app.button if b.key == "cta_compare_advanced")
    assert button.label == "I know what I'm looking for"
    assert button.proto.type == "tertiary"          # subtle, not a second CTA
    button.click().run()
    assert app.session_state["view"] == "advanced"


def test_the_advanced_page_offers_a_way_back_to_the_guided_chooser():
    app = _advanced()
    button = next(b for b in app.button if b.key == "cta_advanced_back")
    assert button.label == "Back to the guided fund chooser"
    button.click().run()
    assert app.session_state["view"] == "compare"


def test_the_advanced_page_leads_with_its_limits():
    text = _text_of(_advanced()).lower()
    assert "historical out-of-sample evidence" in text
    assert "not a prediction" in text
    assert "not a recommendation" in text
    assert "not an assessment of whether a fund suits you" in text


# --- lens state and deep links ---------------------------------------------

@pytest.mark.parametrize("lens", ["return", "sharpe", "volatility"])
def test_every_lens_deep_link_opens_that_lens(lens):
    app = _advanced(lens)
    assert not app.exception
    assert app.session_state[views.LENS_WIDGET] == lens
    assert _param(app, "lens") == lens
    spec = logic.ADVANCED_LENSES[lens]
    text = _text_of(app)
    assert str(spec["label"]) in text
    assert str(spec["explains"]) in text
    assert str(spec["does_not_mean"]) in text
    # The ranking metric is named the way an investor reads it, never by its
    # dataframe column.
    assert logic.label_for(str(spec["metric"])) in text
    assert str(spec["metric"]) not in text


# --- no raw field names on screen ------------------------------------------

RAW_METRIC_FIELDS = ("annualised_return", "sharpe_ratio", "annualised_volatility")


@pytest.mark.parametrize("lens", ["return", "sharpe", "volatility"])
def test_no_raw_field_names_reach_the_advanced_screen(lens):
    """Column identifiers are an implementation detail, not investor language."""
    app = _advanced(lens)
    frames = [frame.value for frame in app.dataframe]
    on_screen = " ".join([
        _text_of(app), _expander_labels(app),
        *[" ".join(str(c) for c in frame.columns) for frame in frames],
        *[" ".join(str(v) for v in frame["Measure"])
          for frame in frames if "Measure" in frame.columns],
    ])
    # The active lens names its metric in words.
    metric = str(logic.ADVANCED_LENSES[lens]["metric"])
    assert logic.label_for(metric) in on_screen
    # All three identifiers stay off the screen whichever lens is active, and so
    # does every other column name behind the table.
    for field in (*RAW_METRIC_FIELDS, *logic.ADVANCED_TABLE_COLUMNS):
        assert field not in on_screen
    # Each of the three is readable somewhere on the page, under its label.
    for field in RAW_METRIC_FIELDS:
        assert logic.label_for(field) in on_screen


@pytest.mark.parametrize("bad", ["aggressive", "", "RETURN;drop", "best"])
def test_an_invalid_lens_falls_back_safely(bad):
    app = _advanced(bad)
    assert not app.exception
    assert app.session_state[views.LENS_WIDGET] == views.DEFAULT_LENS
    assert views.DEFAULT_LENS in logic.ADVANCED_LENSES


def test_the_first_lens_click_does_not_bounce_back_to_the_url():
    app = _advanced("return")
    assert app.session_state[views.LENS_WIDGET] == "return"

    app.radio(key=views.LENS_WIDGET).set_value("volatility").run()
    assert app.session_state[views.LENS_WIDGET] == "volatility"
    assert _param(app, "lens") == "volatility"
    # A further rerun must not revert to the URL's original value.
    app.run()
    assert app.session_state[views.LENS_WIDGET] == "volatility"


def test_an_external_lens_change_applies_in_an_already_open_tab():
    """A pasted link must work in a tab that already has the explorer open."""
    app = _advanced("return")
    assert app.session_state[views.LENS_WIDGET] == "return"

    app.query_params["lens"] = "volatility"
    app.run()
    assert app.session_state[views.LENS_WIDGET] == "volatility"
    assert _param(app, "lens") == "volatility"
    assert str(logic.ADVANCED_LENSES["volatility"]["explains"]) in _text_of(app)

    # And again, from a lens the user reached by clicking rather than by URL.
    app.radio(key=views.LENS_WIDGET).set_value("sharpe").run()
    app.query_params["lens"] = "return"
    app.run()
    assert app.session_state[views.LENS_WIDGET] == "return"


def test_an_external_invalid_lens_leaves_the_open_lens_alone():
    app = _advanced("volatility")
    app.query_params["lens"] = "best"
    app.run()
    assert not app.exception
    assert app.session_state[views.LENS_WIDGET] == "volatility"
    # The URL is corrected back to the lens actually on screen.
    assert _param(app, "lens") == "volatility"


def test_repeated_reruns_do_not_bounce_the_lens():
    """Only a genuine URL change moves the lens; plain reruns leave it alone."""
    app = _advanced("return")
    app.radio(key=views.LENS_WIDGET).set_value("sharpe").run()
    for _ in range(3):
        app.run()
        assert app.session_state[views.LENS_WIDGET] == "sharpe"
        assert _param(app, "lens") == "sharpe"


def test_the_lens_parameter_does_not_leak_into_other_routes():
    app = _advanced("return")
    assert _param(app, "lens") == "return"
    next(b for b in app.sidebar.button if b.key == "nav_overview").click().run()
    assert app.session_state["view"] == "overview"
    assert "lens" not in app.query_params
    # And the existing fund deep link still works alongside it.
    from streamlit.testing.v1 import AppTest

    other = AppTest.from_file(APP_FILE, default_timeout=90)
    other.query_params["view"] = "factsheet"
    other.query_params["fund"] = "Crypto Risk Parity"
    other.run()
    assert other.session_state["fund"] == "Crypto Risk Parity"
    assert "lens" not in other.query_params


# --- filters, table, rankings ----------------------------------------------

def test_the_ranking_table_is_typed_and_uses_readable_labels(data):
    app = _advanced("sharpe")
    table = next(df.value for df in app.dataframe if "Rank" in getattr(df.value, "columns", []))
    assert list(table.columns) == [
        "Rank", "Fund", "Family", "Method", "Annualised return",
        "Annualised volatility", "Sharpe ratio", "Maximum drawdown", "Average turnover",
    ]
    assert len(table) == EXPECTED_FUNDS
    assert list(table["Rank"]) == list(range(1, EXPECTED_FUNDS + 1))
    assert not any("_" in str(column) for column in table.columns)
    # It matches the pure function exactly - the view re-implements nothing.
    expected = logic.rank_by_lens(data.fact_sheet, "sharpe")
    assert list(table["Fund"]) == list(expected["fund_name"])


# --- the narrow-screen ranking ---------------------------------------------

def _mobile_list(app) -> str:
    """The compact ranking markup, which replaces the table on a phone."""
    # Not merely "lt-rank-row": the stylesheet mentions that class too.
    return next(m.value for m in app.markdown if '<ol class="lt-rank">' in str(m.value))


def test_a_phone_gets_a_compact_ranking_instead_of_nine_columns(data):
    app = _advanced("sharpe")
    markup = _mobile_list(app)
    assert markup.count("lt-rank-row") == EXPECTED_FUNDS

    expected = logic.rank_by_lens(data.fact_sheet, "sharpe")
    top = expected.iloc[0]
    # Rank, fund, family, method, and the lens metric all fit without scrolling.
    assert f'>{int(top["historical_rank"])}<' in markup
    assert str(top["fund_name"]) in markup
    assert str(top["asset_family"]) in markup
    assert str(top["method"]) in markup
    assert "Sharpe ratio" in markup
    assert f'{top["sharpe_ratio"]:.3f}' in markup


@pytest.mark.parametrize("lens", ["return", "sharpe", "volatility"])
def test_the_compact_ranking_shows_the_active_lens_metric(lens, data):
    app = _advanced(lens)
    markup = _mobile_list(app)
    metric = str(logic.ADVANCED_LENSES[lens]["metric"])
    assert logic.label_for(metric) in markup
    top = logic.rank_by_lens(data.fact_sheet, lens).iloc[0]
    shown = (logic.format_percent(top[metric]) if metric in logic.PERCENT_METRICS
             else f"{top[metric]:.3f}")
    assert shown in markup
    # The other two lenses' labels do not clutter the compact row.
    others = {str(s["metric"]) for k, s in logic.ADVANCED_LENSES.items() if k != lens}
    for other in others - {metric}:
        assert logic.label_for(other) not in markup


def test_the_remaining_measures_sit_behind_progressive_disclosure(data):
    app = _advanced("sharpe")
    disclosure = next(e for e in app.expander if e.label == "See all metrics")
    assert not disclosure.proto.expanded
    details = next(m.value for m in app.markdown
                   if '<div class="lt-metrics">' in str(m.value))
    # Every fund, and every measure the desktop table carries, in label form.
    for fund in data.fact_sheet["fund_name"]:
        assert str(fund) in details
    for label in ("Annualised return", "Annualised volatility", "Sharpe ratio",
                  "Maximum drawdown", "Average turnover"):
        assert details.count(f"<dt>{label}</dt>") == EXPECTED_FUNDS
    # Label and value are stacked per line, never in a wide grid.
    assert "<dl" in details and "<table" not in details


def test_the_compact_ranking_obeys_the_filters():
    app = _advanced("sharpe")
    app.multiselect(key=views.ADV_FAMILY_WIDGET).set_value(["Crypto"]).run()
    markup = _mobile_list(app)
    assert 0 < markup.count("lt-rank-row") < EXPECTED_FUNDS
    assert "Equity" not in markup


def test_one_ranking_presentation_is_visible_at_each_width():
    """Both are rendered; CSS decides which one the reader sees."""
    styles = next(m.value for m in _advanced().markdown if "<style>" in str(m.value))
    assert f".st-key-{views.RANK_MOBILE_KEY} {{ display: none; }}" in styles
    narrow = styles.split("@media (max-width: 640px)")[1]
    assert f".st-key-{views.RANK_DESKTOP_KEY} {{ display: none; }}" in narrow
    assert f".st-key-{views.RANK_MOBILE_KEY} {{ display: block; }}" in narrow


def test_the_phone_ranking_keeps_the_risk_and_calendar_disclosures():
    app = _advanced("return")
    text = _text_of(app)
    assert "This ranking mixes calendars" in text
    assert "365" in text and "252" in text
    assert "before transaction costs" in text
    assert "not a “best” fund" in text


def test_the_table_never_calls_the_leader_the_best_fund():
    text = _text_of(_advanced()).lower()
    assert "it is not a “best” fund" in text or "not a “best” fund" in text
    for banned in ("best fund", "we recommend", "you should buy", "suitable for you",
                   "will outperform", "we predict", "guaranteed"):
        assert banned not in text, banned


def test_filtering_by_family_and_method(data):
    app = _advanced()
    families = app.multiselect(key=views.ADV_FAMILY_WIDGET)
    families.set_value(["Equity"]).run()
    table = next(df.value for df in app.dataframe if "Rank" in getattr(df.value, "columns", []))
    assert set(table["Family"]) == {"Equity"}
    assert len(table) == 5

    app.multiselect(key=views.ADV_METHOD_WIDGET).set_value([app_data.ADVANCED_METHOD]).run()
    table = next(df.value for df in app.dataframe if "Rank" in getattr(df.value, "columns", []))
    assert list(table["Fund"]) == ["Equity Maximum Sharpe"]


def test_clearing_a_filter_shows_nothing_and_says_why():
    app = _advanced()
    app.multiselect(key=views.ADV_FAMILY_WIDGET).set_value([]).run()
    assert not app.exception
    assert not any("Rank" in getattr(df.value, "columns", []) for df in app.dataframe)
    messages = " ".join(str(i.value) for i in app.info).lower()
    assert "no funds match those filters" in messages
    # The way back is still there.
    assert any(b.key == "cta_advanced_back" for b in app.button)


def test_the_cross_calendar_warning_appears_only_when_calendars_mix():
    app = _advanced()
    warnings = " ".join(str(w.value) for w in app.warning).lower()
    assert "365" in warnings and "252" in warnings
    assert "indicative rather than strictly like-for-like" in warnings

    app.multiselect(key=views.ADV_FAMILY_WIDGET).set_value(["Equity", "Combined"]).run()
    warnings = " ".join(str(w.value) for w in app.warning).lower()
    assert "365" not in warnings


def test_the_rankings_disagree_panel_names_each_lens_leader(data):
    app = _advanced()
    text = _text_of(app)
    assert "The rankings disagree" in text
    for lens in logic.ADVANCED_LENS_ORDER:
        leader = logic.rank_by_lens(data.fact_sheet, lens)["fund_name"].iloc[0]
        assert leader in text, lens
    assert "answer different questions" in text
    assert "None of the three is the “right” ranking" in text


def test_rankings_are_deterministic_across_reruns(data):
    app = _advanced("return")
    first = next(df.value for df in app.dataframe
                 if "Rank" in getattr(df.value, "columns", []))["Fund"].tolist()
    for _ in range(3):
        app.run()
        again = next(df.value for df in app.dataframe
                     if "Rank" in getattr(df.value, "columns", []))["Fund"].tolist()
        assert again == first


# --- fund selection and hand-offs ------------------------------------------

def test_selecting_funds_shows_a_comparison_and_a_lazy_chart(data):
    app = _advanced()
    picks = ["Combined Risk Parity", "Equity Maximum Sharpe"]
    app.multiselect(key=views.ADV_PICK_WIDGET).set_value(picks).run()
    assert not app.exception
    assert app.multiselect(key=views.ADV_PICK_WIDGET).proto.max_selections == 3
    assert views.MAX_ADVANCED_PICKS == 3

    tables = [df.value for df in app.dataframe if "Fund" in getattr(df.value, "columns", [])]
    assert any(set(t["Fund"]) == set(picks) for t in tables)

    chart = next(e for e in app.expander if e.label == "Risk against return")
    assert not chart.proto.expanded
    assert "Opens on click" in " ".join(str(c.value) for c in chart.caption)

    opened = _run_open("advanced", "advanced_chart")
    opened.multiselect(key=views.ADV_PICK_WIDGET).set_value(picks).run()
    chart = next(e for e in opened.expander if e.label == "Risk against return")
    assert chart.proto.expanded


def test_the_plan_hand_off_carries_the_selected_funds(data):
    app = _advanced()
    picks = ["Crypto Minimum Variance", "Equity Equal Weight"]
    app.multiselect(key=views.ADV_PICK_WIDGET).set_value(picks).run()
    next(b for b in app.button if b.key == "cta_advanced_plan").click().run()

    assert app.session_state["view"] == "allocate"
    assert app.session_state[views.PLAN_STATE] == picks
    assert app.multiselect[0].value == picks
    assert logic.MIN_ALLOCATION_FUNDS <= len(picks) <= logic.MAX_ALLOCATION_FUNDS
    assert app.success


def test_the_fact_sheet_hand_off_opens_the_first_selected_fund():
    app = _advanced()
    app.multiselect(key=views.ADV_PICK_WIDGET).set_value(["Crypto Risk Parity"]).run()
    next(b for b in app.button if b.key == "cta_advanced_details").click().run()
    assert app.session_state["view"] == "factsheet"
    assert app.session_state["fund"] == "Crypto Risk Parity"


def test_filtering_out_a_selected_fund_sanitises_the_selection():
    app = _advanced()
    app.multiselect(key=views.ADV_PICK_WIDGET).set_value(
        ["Crypto Risk Parity", "Equity Equal Weight"]).run()
    assert len(app.multiselect(key=views.ADV_PICK_WIDGET).value) == 2

    # Remove Crypto entirely; the crypto pick must not linger as invalid state.
    app.multiselect(key=views.ADV_FAMILY_WIDGET).set_value(["Equity"]).run()
    assert not app.exception
    assert app.session_state[views.ADV_PICK_WIDGET] == ["Equity Equal Weight"]


# --- Maximum Sharpe evidence -----------------------------------------------

def test_the_maximum_sharpe_evidence_is_collapsed_by_default():
    app = _advanced()
    section = next(e for e in app.expander if "what happened in practice" in e.label)
    assert section.label == f"{app_data.ADVANCED_METHOD}: what happened in practice"
    assert not section.proto.expanded
    assert "Opens on click" in " ".join(str(c.value) for c in section.caption)


def test_the_maximum_sharpe_evidence_reports_the_diagnostics(data):
    app = _run_open("advanced", "advanced_evidence")
    assert not app.exception
    section = next(e for e in app.expander if "what happened in practice" in e.label)
    body = " ".join(str(m.value) for m in section.markdown)

    fallbacks = logic.fallback_rebalances(data.diagnostics, "Crypto Maximum Sharpe")
    assert fallbacks == 7
    assert f"<b>{fallbacks} of 36</b>" in body

    tables = [df.value for df in section.dataframe]
    counts = next(t for t in tables if "Defensive fallback" in t.columns)
    assert set(counts["Family"]) == {"Combined", "Equity", "Crypto"}
    assert counts.set_index("Family").loc["Crypto", "Defensive fallback"] == 7
    assert counts.set_index("Family").loc["Combined", "Defensive fallback"] == 0
    assert (counts["Optimised normally"] + counts["Defensive fallback"]
            == counts["Rebalances"]).all()

    turnover = next(t for t in tables if "Times larger" in t.columns)
    assert len(turnover) == 3
    assert all(float(x.rstrip("x")) > 2.0 for x in turnover["Times larger"])

    share = logic.latest_crypto_share(data.allocations, "Combined Maximum Sharpe")
    overlap = logic.holdings_overlap(
        data.holdings, "Combined Maximum Sharpe", "Equity Maximum Sharpe")
    assert logic.format_percent(share, 1) in body
    assert logic.format_percent(overlap, 1) in body


def test_the_maximum_sharpe_evidence_states_every_caveat():
    app = _run_open("advanced", "advanced_evidence")
    section = next(e for e in app.expander if "what happened in practice" in e.label)
    body = " ".join(str(m.value) for m in section.markdown).lower()
    for caveat in (
        "not the sharpe ratio the fund went on to earn",
        "expected-return estimates",
        "never charged",
        "does not guarantee a fixed cryptocurrency allocation",
        "did not achieve the highest realised sharpe ratio in any family",
    ):
        assert caveat in body, caveat
    assert "opportunity set" in body


def test_the_advanced_page_runs_no_optimiser():
    """It reads diagnostics; it never solves anything."""
    import ast

    tree = ast.parse((ROOT / "src" / "app_views.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "") not in {"src.portfolios", "scipy", "scipy.optimize"}
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"scipy", "src.portfolios"}


def test_the_advanced_route_carries_the_standing_disclosure():
    app = _advanced()
    assert views.STANDING_NOTE in _text_of(app)
    assert "Read the complete disclosures" in _expander_labels(app)


def test_no_formula_is_visible_on_the_advanced_page():
    """Formulas stay on How it works."""
    assert _visible_latex(_advanced()) == []
    assert _visible_latex(_run_open("advanced", "advanced_evidence")) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
