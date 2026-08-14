"""Plotly builders for the fund-level sentiment evidence.

Charts are checked as data, not as pictures: the numbers plotted must equal the
numbers supplied, the ordering must be the mood scale rather than performance,
and no visible string may read as advice, a forecast or a significance verdict.
Everything runs without a Streamlit runtime.

    python -m pytest -q tests/test_app_sentiment_charts.py
"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import app_charts as charts
from src import app_data
from src import app_logic as logic

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTROL_FUND = "Equity Risk Parity"
# Words that would turn evidence into advice, a forecast, or a verdict.
BANNED_WORDS = (
    "significant", "insignificant", "significance", "predict", "predictive",
    "forecast", "buy", "sell", "recommend", "favourable", "unfavourable",
    "favorable", "unfavorable", "outperform", "best", "worst", "should",
    "bullish", "bearish", "caused", "causes", "because of sentiment",
)


@pytest.fixture(scope="module")
def data():
    for relative in ("results/tables/sentiment_latest_fund_exposure.csv",
                     "results/tables/sentiment_mood_period_summary.csv",
                     "results/tables/sentiment_mood_period_contrast.csv"):
        if not (ROOT / relative).exists():                      # pragma: no cover
            pytest.skip(f"{relative} not built - run "
                        "scripts/build_sentiment_link_artifacts.py")
    return app_data.read_artifacts()


@pytest.fixture(scope="module")
def funds(data) -> list[str]:
    return sorted(data.fact_sheet["fund_name"].unique())


def visible_text(figure: go.Figure) -> str:
    """Every string a reader could see: titles, ticks, labels, hovers."""
    parts = [figure.to_plotly_json().__str__()]
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 1. Exposure bar
# ---------------------------------------------------------------------------

def test_the_exposure_bar_builds_for_every_fund(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        figure = charts.sentiment_exposure_bar(exposure)
        assert isinstance(figure, go.Figure)
        assert len(figure.data) == 1
        assert figure.data[0].orientation == "h"
        assert len(figure.data[0].x) == len(exposure), fund


def test_the_exposure_bar_plots_exactly_the_supplied_weights(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        figure = charts.sentiment_exposure_bar(exposure)
        plotted = dict(zip(figure.data[0].y, figure.data[0].x, strict=True))
        supplied = dict(zip(exposure["category"], exposure["weight"], strict=True))
        assert set(plotted) == set(supplied), fund
        for category, weight in supplied.items():
            assert plotted[category] == pytest.approx(weight, abs=1e-15), (fund, category)


def test_the_exposure_bar_is_ordered_by_weight(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        figure = charts.sentiment_exposure_bar(exposure)
        weights = np.asarray(figure.data[0].x, dtype=float)
        # Horizontal bars are drawn bottom-up, so the plotted order ascends.
        assert (np.diff(weights) >= -1e-15).all(), fund


def test_covered_and_uncovered_exposure_use_the_two_neutral_colours(data):
    exposure = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Combined Maximum Sharpe")
    figure = charts.sentiment_exposure_bar(exposure)
    colors = list(figure.data[0].marker.color)
    assert set(colors) <= {charts.TEAL, charts.SLATE_SOFT}
    for color, category in zip(colors, figure.data[0].y, strict=True):
        mapped = bool(exposure.loc[exposure["category"] == category,
                                   "is_sentiment_mapped"].iloc[0])
        assert color == (charts.TEAL if mapped else charts.SLATE_SOFT), category
    # Neither colour is a red/green judgement.
    assert charts.TEAL != charts.VERMILLION
    assert charts.SLATE_SOFT not in (charts.VERMILLION, charts.AMBER)


def test_a_positive_crypto_sleeve_stays_on_the_chart(data):
    exposure = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Combined Maximum Sharpe")
    figure = charts.sentiment_exposure_bar(exposure)
    assert "Crypto" in list(figure.data[0].y)
    index = list(figure.data[0].y).index("Crypto")
    assert float(figure.data[0].x[index]) > 0
    assert figure.data[0].marker.color[index] == charts.SLATE_SOFT


def test_a_missing_sector_signal_reads_as_not_available_never_zero(data):
    exposure = logic.latest_fund_sentiment_exposure(
        data.sentiment_latest_exposure, "Combined Risk Parity")
    figure = charts.sentiment_exposure_bar(exposure)
    cells = {category: signal for (label, signal), category
             in zip(figure.data[0].customdata, figure.data[0].y, strict=True)
             for _ in (0,)}
    assert cells["Crypto"] == charts.SIGNAL_UNAVAILABLE
    assert cells["Crypto"] != "0"
    assert "0.0000" not in cells["Crypto"]
    for category, signal in cells.items():
        if category != "Crypto":
            assert re.fullmatch(r"[+-]\d+\.\d{4}", signal), (category, signal)


def test_the_exposure_hover_names_coverage_and_the_signal(data):
    exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure,
                                                    CONTROL_FUND)
    figure = charts.sentiment_exposure_bar(exposure)
    template = figure.data[0].hovertemplate
    assert "%{y}" in template and "%{x:.2%}" in template
    assert "customdata[0]" in template          # coverage label
    assert "customdata[1]" in template          # sector reading
    labels = {row[0] for row in figure.data[0].customdata}
    assert labels <= {logic.COVERED_LABEL, logic.UNCOVERED_LABEL}


def test_the_exposure_axis_carries_the_as_of_date_from_the_data(data):
    exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure,
                                                    CONTROL_FUND)
    figure = charts.sentiment_exposure_bar(exposure)
    assert figure.layout.xaxis.title.text == "Target weight at 01 Dec 2023"
    stamp = pd.Timestamp(exposure["as_of_date"].iloc[0])
    assert f"{stamp:%d %b %Y}" in figure.layout.xaxis.title.text


def test_the_exposure_bar_never_claims_sentiment_moved_the_weights(data, funds):
    for fund in funds:
        exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
        text = visible_text(charts.sentiment_exposure_bar(exposure)).lower()
        for phrase in ("sentiment tilt", "changed the weights", "because of sentiment",
                       "driven by"):
            assert phrase not in text, (fund, phrase)


# ---------------------------------------------------------------------------
# 2. Mood-period bars
# ---------------------------------------------------------------------------

def test_the_mood_bar_builds_for_every_fund(data, funds):
    for fund in funds:
        summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        figure = charts.mood_period_return_bar(summary)
        assert isinstance(figure, go.Figure)
        assert len(figure.data) == 1
        assert len(figure.data[0].x) == 3, fund


def test_the_mood_bar_keeps_low_normal_high_whatever_the_returns(data, funds):
    expected = [logic.MOOD_STATE_LABELS[state] for state in ("low", "normal", "high")]
    out_of_return_order = 0
    for fund in funds:
        summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        figure = charts.mood_period_return_bar(summary)
        assert list(figure.data[0].x) == expected, fund
        values = list(figure.data[0].y)
        if values != sorted(values, reverse=True):
            out_of_return_order += 1
    assert out_of_return_order, "no fund distinguishes state order from return order"


def test_a_shuffled_summary_is_still_plotted_in_mood_order(data):
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, CONTROL_FUND)
    shuffled = summary.iloc[::-1].reset_index(drop=True)
    figure = charts.mood_period_return_bar(shuffled)
    assert list(figure.data[0].x) == [
        logic.MOOD_STATE_LABELS[state] for state in ("low", "normal", "high")]


def test_the_mood_bar_values_match_the_annualised_mean_return(data, funds):
    for fund in funds:
        summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        figure = charts.mood_period_return_bar(summary)
        assert list(figure.data[0].y) == pytest.approx(
            list(summary["annualised_mean_return"]), abs=1e-15), fund


def test_the_three_mood_bars_share_one_colour(data):
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, CONTROL_FUND)
    figure = charts.mood_period_return_bar(summary)
    color = figure.data[0].marker.color
    assert color == charts.TEAL
    assert isinstance(color, str)               # one colour, not one per bar


def test_the_mood_bar_shows_a_zero_line_and_the_right_axis_title(data):
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary,
                                             "Combined Maximum Sharpe")
    figure = charts.mood_period_return_bar(summary)
    assert figure.layout.yaxis.title.text == "Historical annualised mean return"
    assert figure.layout.yaxis.zeroline is True
    assert figure.layout.yaxis.zerolinecolor == charts.ZERO
    assert min(figure.data[0].y) < 0 < max(figure.data[0].y)


def test_the_mood_hover_carries_the_sample_context(data):
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, CONTROL_FUND)
    figure = charts.mood_period_return_bar(summary)
    template = figure.data[0].hovertemplate
    assert "Historical annualised mean return" in template
    assert "Days" in template and "Separate episodes" in template
    assert "Share of positive days" in template
    for index, row in summary.iterrows():
        custom = figure.data[0].customdata[index]
        assert custom[0] == row["n_days"]
        assert custom[1] == row["n_episodes"]
        assert custom[2] == pytest.approx(row["share_positive_days"], abs=1e-15)


def test_the_mood_bar_carries_no_error_bars(data, funds):
    """This table has no state-specific standard error to draw."""
    for fund in funds:
        summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
        figure = charts.mood_period_return_bar(summary)
        assert figure.data[0].error_y is None or figure.data[0].error_y.array is None


# ---------------------------------------------------------------------------
# 3. Contrast interval
# ---------------------------------------------------------------------------

def test_the_contrast_chart_builds_for_every_fund(data, funds):
    for fund in funds:
        contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
        figure = charts.mood_contrast_interval_chart(contrast)
        assert isinstance(figure, go.Figure)
        assert len(figure.data) == 2, fund


def test_the_interval_and_point_match_the_artifact_exactly(data, funds):
    for fund in funds:
        contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
        figure = charts.mood_contrast_interval_chart(contrast)
        line, point = figure.data[0], figure.data[1]
        assert list(line.x) == pytest.approx(
            [contrast["bootstrap_ci_low"], contrast["bootstrap_ci_high"]], abs=1e-15), fund
        assert point.x[0] == pytest.approx(contrast["high_minus_low_annualised"],
                                           abs=1e-15), fund
        assert list(line.y) == ["High mood minus low mood"] * 2
        assert list(point.y) == ["High mood minus low mood"]


def test_the_contrast_chart_draws_a_visible_zero_line(data):
    contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, CONTROL_FUND)
    figure = charts.mood_contrast_interval_chart(contrast)
    zero_shapes = [shape for shape in figure.layout.shapes
                   if shape.x0 == 0.0 and shape.x1 == 0.0]
    assert len(zero_shapes) == 1
    assert figure.layout.xaxis.zeroline is True
    assert figure.layout.xaxis.title.text == "Historical annualised return difference"


def test_the_contrast_chart_uses_neutral_navy_and_slate(data, funds):
    for fund in funds:
        contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
        figure = charts.mood_contrast_interval_chart(contrast)
        assert figure.data[0].line.color == charts.SLATE
        assert figure.data[1].marker.color == charts.NAVY
        for banned in (charts.VERMILLION, charts.AMBER, charts.GOLD):
            assert figure.data[0].line.color != banned
            assert figure.data[1].marker.color != banned


def test_the_contrast_hover_reports_the_estimate_interval_and_standard_error(data):
    contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, CONTROL_FUND)
    figure = charts.mood_contrast_interval_chart(contrast)
    hover = figure.data[1].hovertemplate
    assert "Historical annualised difference" in hover
    assert "Resampled interval" in hover
    assert "Newey-West standard error" in hover
    assert f"{contrast['newey_west_se']:.2%}" in hover


def test_the_contrast_chart_states_no_verdict(data, funds):
    """Every interval spans zero; the chart must not label that either way."""
    for fund in funds:
        contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
        text = visible_text(charts.mood_contrast_interval_chart(contrast)).lower()
        for banned in BANNED_WORDS:
            assert banned not in text, (fund, banned)


# ---------------------------------------------------------------------------
# Language, empties and purity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("builder", ["exposure", "mood", "contrast"])
def test_no_chart_uses_advice_or_forecast_language(data, funds, builder):
    for fund in funds:
        if builder == "exposure":
            figure = charts.sentiment_exposure_bar(
                logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund))
        elif builder == "mood":
            figure = charts.mood_period_return_bar(
                logic.fund_mood_period_summary(data.sentiment_mood_summary, fund))
        else:
            figure = charts.mood_contrast_interval_chart(
                logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund))
        text = visible_text(figure).lower()
        for banned in BANNED_WORDS:
            assert banned not in text, (builder, fund, banned)


def test_empty_inputs_return_a_valid_empty_figure(data):
    exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure,
                                                    CONTROL_FUND)
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, CONTROL_FUND)
    for figure in (charts.sentiment_exposure_bar(exposure.iloc[0:0]),
                   charts.mood_period_return_bar(summary.iloc[0:0]),
                   charts.mood_contrast_interval_chart({})):
        assert isinstance(figure, go.Figure)
        assert len(figure.data) == 0
        assert len(figure.layout.annotations) == 1
        assert figure.layout.xaxis.visible is False


def test_no_builder_mutates_its_input(data):
    exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure,
                                                    "Combined Risk Parity")
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary,
                                             "Combined Risk Parity")
    contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast,
                                               "Combined Risk Parity")
    exposure_before = exposure.copy(deep=True)
    summary_before = summary.copy(deep=True)
    contrast_before = dict(contrast)

    charts.sentiment_exposure_bar(exposure)
    charts.mood_period_return_bar(summary)
    charts.mood_contrast_interval_chart(contrast)

    pd.testing.assert_frame_equal(exposure, exposure_before)
    pd.testing.assert_frame_equal(summary, summary_before)
    assert contrast == contrast_before


def test_the_builders_do_not_touch_the_loaded_artifacts(data):
    before = data.sentiment_latest_exposure.copy(deep=True)
    for fund in sorted(data.fact_sheet["fund_name"].unique()):
        charts.sentiment_exposure_bar(
            logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund))
    pd.testing.assert_frame_equal(data.sentiment_latest_exposure, before)


def test_app_charts_stays_free_of_runtime_and_build_time_dependencies():
    source = (ROOT / "src" / "app_charts.py").read_text(encoding="utf-8")
    imports = [line.strip() for line in source.splitlines()
               if re.match(r"^(import|from)\s+[\w.]+", line.strip())]
    for line in imports:
        for module in re.findall(r"^(?:import|from)\s+([\w.]+)", line):
            root = module.split(".")[0]
            assert root not in ("streamlit", "statsmodels", "sentiment_link",
                                "sentiment_link_artifacts", "pathlib", "os"), line
    assert not re.search(r"\bpd\.read_\w+\(", source)
    assert not re.search(r"(?<![\w.])open\(", source)
    assert not re.search(r"^\s*(import|from)\s+streamlit", source, re.MULTILINE)


def test_the_three_builders_are_exported():
    for name in ("sentiment_exposure_bar", "mood_period_return_bar",
                 "mood_contrast_interval_chart", "SIGNAL_UNAVAILABLE"):
        assert name in charts.__all__, name
        assert hasattr(charts, name), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
