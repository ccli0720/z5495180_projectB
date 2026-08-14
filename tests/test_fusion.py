"""Sentiment-fusion invariants: the tilt algebra, the timing, and the artifacts.

The tilt tests use hand-built weights and scores so the expected result is
arithmetic. The timing tests build a small synthetic equity panel plus a
synthetic sector index and run the real engine, so the look-ahead guarantees are
checked on the same code path the pipeline uses.

    python -m pytest -q tests/test_fusion.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import fusion, portfolios

SECTORS = {
    "AAA": "Tech", "BBB": "Tech",
    "CCC": "Energy", "DDD": "Energy",
    "EEE": "Utilities", "FFF": "Utilities",
}
SECTOR_MAP = pd.Series(SECTORS, name="sector").rename_axis("ticker")
BASE = pd.Series({t: 1 / len(SECTORS) for t in SECTORS}, dtype=float)

WINDOW = 30          # stands in for the 252-observation estimation window
SIGNAL_WINDOW = 5    # stands in for the 20-day signal window


def equity_panel(n_days: int = 200, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.15, 0.45, len(SECTORS))
    common = rng.normal(0, 1, (n_days, 1))
    idio = rng.normal(0, 1, (n_days, len(SECTORS)))
    values = (0.5 * common + idio) * vols / np.sqrt(252)
    return pd.DataFrame(
        values, index=pd.bdate_range("2020-01-01", periods=n_days), columns=list(SECTORS)
    )


def sector_index_frame(dates: pd.DatetimeIndex, pattern: dict[str, float] | None = None,
                       drift: bool = True) -> pd.DataFrame:
    """A synthetic sector index with the same schema as the real artifact."""
    pattern = pattern or {"Tech": 0.30, "Energy": 0.00, "Utilities": -0.30}
    rows = []
    for position, date in enumerate(dates):
        for sector, level in pattern.items():
            raw = level + (0.001 * position if drift else 0.0)
            rows.append({
                "date": date,
                "sector": sector,
                "raw_sentiment_index": raw,
                # lagged = the previous observed date's raw value
                "lagged_sentiment_index": (
                    np.nan if position == 0 else level + (0.001 * (position - 1) if drift else 0.0)
                ),
                "headline_count": 10,
                "tickers_with_news": 2,
                "total_tickers": 2,
                "coverage_rate": 1.0,
            })
    return pd.DataFrame(rows).sort_values(["date", "sector"]).reset_index(drop=True)


def run_fused(panel, signal_wide, strength=fusion.TILT_STRENGTH, records=None):
    weight_fn = fusion.sentiment_tilted_risk_parity(
        signal_wide, SECTOR_MAP, panel.index, strength=strength,
        window=SIGNAL_WINDOW, max_weight=0.50,
        periods_per_year=portfolios.EQUITY_PERIODS_PER_YEAR,
        diagnostics=records,
    )
    return portfolios.walk_forward_backtest(
        panel, weight_fn, fund_name="Equity Risk Parity + Sentiment",
        asset_family="Equity", method="Risk Parity + Sentiment",
        window=WINDOW, periods_per_year=portfolios.EQUITY_PERIODS_PER_YEAR,
    )


def run_base(panel):
    return portfolios.walk_forward_backtest(
        panel, portfolios.risk_parity(max_weight=0.50,
                                      periods_per_year=portfolios.EQUITY_PERIODS_PER_YEAR),
        fund_name="Equity Risk Parity", asset_family="Equity", method="Risk Parity",
        window=WINDOW, periods_per_year=portfolios.EQUITY_PERIODS_PER_YEAR,
    )


# ---------------------------------------------------------------------------
# The tilt rule
# ---------------------------------------------------------------------------

def test_tilt_strength_is_the_declared_quarter():
    assert fusion.TILT_STRENGTH == 0.25
    assert fusion.SIGNAL_WINDOW == 20
    assert "0.25" in fusion.FUSION_EQUATION


def test_a_positive_sector_rank_raises_its_holdings_and_a_negative_one_cuts_them():
    scores = pd.Series({"Tech": 1.0, "Energy": 0.0, "Utilities": -1.0})
    ticker_scores = fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP)
    tilted = fusion.tilt_weights(BASE, ticker_scores, strength=0.25, max_weight=0.50)

    assert tilted["AAA"] > BASE["AAA"] and tilted["BBB"] > BASE["BBB"]
    assert tilted["EEE"] < BASE["EEE"] and tilted["FFF"] < BASE["FFF"]
    # Hand check: multipliers 1.25 / 1.00 / 0.75, base 1/6 each, total unchanged
    # at 1.0 because the multipliers average to 1 with equal base weights.
    assert tilted["AAA"] == pytest.approx(1.25 / 6, abs=1e-12)
    assert tilted["CCC"] == pytest.approx(1.00 / 6, abs=1e-12)
    assert tilted["EEE"] == pytest.approx(0.75 / 6, abs=1e-12)


def test_tickers_in_one_sector_share_the_multiplier():
    scores = pd.Series({"Tech": 0.6, "Energy": -0.2, "Utilities": 0.1})
    ticker_scores = fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP)
    base = pd.Series({"AAA": 0.30, "BBB": 0.10, "CCC": 0.20,
                      "DDD": 0.20, "EEE": 0.10, "FFF": 0.10})
    tilted = fusion.tilt_weights(base, ticker_scores, strength=0.25, max_weight=0.50)

    for left, right in [("AAA", "BBB"), ("CCC", "DDD"), ("EEE", "FFF")]:
        assert (tilted[left] / base[left]) == pytest.approx(tilted[right] / base[right], abs=1e-12)
    assert ticker_scores["AAA"] == ticker_scores["BBB"] == 0.6


def test_tilted_weights_are_finite_long_only_capped_and_sum_to_one():
    scores = pd.Series({"Tech": 1.0, "Energy": -1.0, "Utilities": 0.0})
    ticker_scores = fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP)
    tilted = fusion.tilt_weights(BASE, ticker_scores, strength=0.25, max_weight=0.50)

    assert np.isfinite(tilted).all()
    assert (tilted >= 0).all()
    assert tilted.max() <= 0.50 + portfolios.CONSTRAINT_TOLERANCE
    assert tilted.sum() == pytest.approx(1.0, abs=1e-12)


def test_zero_strength_reproduces_the_base_weights_exactly():
    scores = pd.Series({"Tech": 1.0, "Energy": -1.0, "Utilities": 0.5})
    ticker_scores = fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP)
    tilted = fusion.tilt_weights(BASE, ticker_scores, strength=0.0, max_weight=0.50)
    pd.testing.assert_series_equal(tilted, BASE, check_names=False)


def test_identical_sector_signals_produce_no_tilt():
    signal = pd.Series({"Tech": 0.2, "Energy": 0.2, "Utilities": 0.2})
    scores = fusion.centred_rank_scores(signal)
    assert (scores == 0.0).all()

    tilted = fusion.tilt_weights(
        BASE, fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP),
        strength=0.25, max_weight=0.50,
    )
    pd.testing.assert_series_equal(tilted, BASE, check_names=False)


def test_centred_ranks_are_bounded_centred_and_tie_deterministic():
    signal = pd.Series({"Tech": 0.5, "Energy": -0.5, "Utilities": 0.5})
    scores = fusion.centred_rank_scores(signal)
    assert scores.between(-1.0, 1.0).all()
    assert scores["Energy"] == -1.0
    # Tied sectors share the same averaged rank, whatever order they arrive in.
    assert scores["Tech"] == scores["Utilities"]
    shuffled = fusion.centred_rank_scores(signal.iloc[::-1])
    pd.testing.assert_series_equal(scores.sort_index(), shuffled.sort_index())


def test_a_tilt_that_would_breach_the_cap_raises_instead_of_clipping():
    base = pd.Series({"AAA": 0.48, "BBB": 0.02, "CCC": 0.10,
                      "DDD": 0.10, "EEE": 0.15, "FFF": 0.15})
    scores = pd.Series({"Tech": 1.0, "Energy": -1.0, "Utilities": -1.0})
    ticker_scores = fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP)
    with pytest.raises(ValueError, match="above the maximum-weight bound"):
        fusion.tilt_weights(base, ticker_scores, strength=0.25, max_weight=0.50)


def test_base_to_tilt_turnover_follows_the_project_one_way_convention():
    scores = pd.Series({"Tech": 1.0, "Energy": 0.0, "Utilities": -1.0})
    ticker_scores = fusion.map_sector_scores_to_tickers(scores, SECTOR_MAP)
    base = pd.Series({"AAA": 0.30, "BBB": 0.10, "CCC": 0.20,
                      "DDD": 0.20, "EEE": 0.10, "FFF": 0.10})
    tilted = fusion.tilt_weights(base, ticker_scores, strength=0.25, max_weight=0.50)

    expected = 0.5 * float((tilted - base).abs().sum())
    turnover = fusion.base_to_tilt_turnover(tilted, base)

    # One-way: 0.5 * sum|new - old|, the same convention portfolios.py uses for
    # every other turnover figure in the project.
    assert turnover == pytest.approx(expected, abs=1e-15)
    assert turnover == pytest.approx(fusion.active_share(tilted, base), abs=1e-15)
    assert turnover < float((tilted - base).abs().sum())        # not the gross two-sided sum
    assert "0.5" in portfolios.TURNOVER_DEFINITION

    # Both portfolios are fully invested, so the two measures coincide.
    assert base.sum() == pytest.approx(1.0, abs=1e-12)
    assert tilted.sum() == pytest.approx(1.0, abs=1e-12)


def test_unsafe_tilt_strengths_are_rejected():
    ticker_scores = fusion.map_sector_scores_to_tickers(
        pd.Series({"Tech": 1.0, "Energy": 0.0, "Utilities": -1.0}), SECTOR_MAP
    )
    for bad in (-0.1, 1.0, 2.0, np.nan):
        with pytest.raises(ValueError):
            fusion.tilt_weights(BASE, ticker_scores, strength=bad, max_weight=0.50)


# ---------------------------------------------------------------------------
# The signal: lagged only, never same-day
# ---------------------------------------------------------------------------

def test_signal_frame_uses_the_lagged_column_only():
    dates = pd.bdate_range("2020-01-01", periods=10)
    frame = sector_index_frame(dates)
    wide = fusion.prepare_signal_frame(frame)

    assert fusion.SIGNAL_COLUMN == "lagged_sentiment_index"
    # The leading all-missing lag row is dropped; nothing else is.
    assert len(wide) == len(dates) - 1
    assert wide.index.min() == dates[1]
    expected = frame[(frame["date"] == dates[1]) & (frame["sector"] == "Tech")][
        "lagged_sentiment_index"
    ].iloc[0]
    assert wide.loc[dates[1], "Tech"] == pytest.approx(expected)
    # Raw values are strictly larger here (drift), so raw is demonstrably unused.
    raw = frame[(frame["date"] == dates[1]) & (frame["sector"] == "Tech")][
        "raw_sentiment_index"
    ].iloc[0]
    assert wide.loc[dates[1], "Tech"] != pytest.approx(raw)
    # Contemporaneous coverage columns never reach the signal frame.
    for column in fusion.CONTEMPORANEOUS_COLUMNS:
        assert column not in wide.columns


def test_signal_window_ends_on_or_before_the_rebalance_date():
    dates = pd.bdate_range("2020-01-01", periods=30)
    wide = fusion.prepare_signal_frame(sector_index_frame(dates))
    rebalance_date = dates[20]

    signal, meta = fusion.sector_signal_at(wide, rebalance_date, window=SIGNAL_WINDOW)
    assert meta["signal_observations"] == SIGNAL_WINDOW
    assert meta["signal_window_end"] <= rebalance_date
    assert meta["latest_raw_sentiment_date"] < rebalance_date
    assert meta["same_day_raw_sentiment_used"] is False
    # The mean matches the trailing window computed independently.
    window = wide.loc[wide.index <= rebalance_date].tail(SIGNAL_WINDOW)
    pd.testing.assert_series_equal(signal, window.mean(axis=0))


def test_insufficient_signal_history_raises_rather_than_reaching_forward():
    dates = pd.bdate_range("2020-01-01", periods=10)
    wide = fusion.prepare_signal_frame(sector_index_frame(dates))
    with pytest.raises(ValueError, match="insufficient lagged-sentiment history"):
        fusion.sector_signal_at(wide, dates[2], window=SIGNAL_WINDOW)


def test_signal_frame_rejects_duplicates_and_interior_gaps():
    dates = pd.bdate_range("2020-01-01", periods=10)
    frame = sector_index_frame(dates)

    with pytest.raises(ValueError, match="duplicate"):
        fusion.prepare_signal_frame(pd.concat([frame, frame.tail(1)]))

    holed = frame.copy()
    mask = (holed["date"] == dates[5]) & (holed["sector"] == "Tech")
    holed.loc[mask, "lagged_sentiment_index"] = np.nan
    with pytest.raises(ValueError, match="missing lagged sentiment value"):
        fusion.prepare_signal_frame(holed)


def test_no_raw_sentiment_from_the_rebalance_date_is_used_in_any_rebalance():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    records = []
    result = run_fused(panel, wide, records=records)
    diagnostics = fusion.fusion_diagnostics_frame(records)

    assert len(diagnostics) == len(result.rebalances)
    assert np.allclose(
        diagnostics["base_to_tilt_turnover"], diagnostics["active_share_vs_base"], atol=1e-15
    )
    assert not diagnostics["same_day_raw_sentiment_used"].any()
    assert (diagnostics["signal_window_end"] <= diagnostics["rebalance_date"]).all()
    assert (diagnostics["latest_raw_sentiment_date"] < diagnostics["rebalance_date"]).all()
    assert (diagnostics["return_window_end"] < diagnostics["rebalance_date"]).all()
    assert (diagnostics["signal_observations"] == SIGNAL_WINDOW).all()


def test_sentiment_dated_after_a_rebalance_cannot_change_that_rebalance():
    panel = equity_panel()
    frame = sector_index_frame(panel.index)
    wide = fusion.prepare_signal_frame(frame)
    base_result = run_fused(panel, wide)

    cut = base_result.rebalances["rebalance_date"].iloc[
        len(base_result.rebalances) // 2
    ]
    tampered = frame.copy()
    later = tampered["date"] > cut
    tampered.loc[later, "lagged_sentiment_index"] = (
        tampered.loc[later, "lagged_sentiment_index"] + 5.0
    )
    after = run_fused(panel, fusion.prepare_signal_frame(tampered))

    before_cut = base_result.weights[base_result.weights["rebalance_date"] <= cut]
    after_cut = after.weights[after.weights["rebalance_date"] <= cut]
    pd.testing.assert_frame_equal(before_cut, after_cut)


def test_future_returns_cannot_change_earlier_fused_weights():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    base = run_fused(panel, wide)

    tampered = panel.copy()
    tampered.iloc[-1] = tampered.iloc[-1] + 4.0
    after = run_fused(tampered, wide)

    pd.testing.assert_frame_equal(base.weights, after.weights)
    pd.testing.assert_series_equal(
        base.daily["daily_return"].iloc[:-1], after.daily["daily_return"].iloc[:-1]
    )


# ---------------------------------------------------------------------------
# Base versus fused
# ---------------------------------------------------------------------------

def test_fused_and_base_funds_share_live_and_rebalance_dates():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    base, fused = run_base(panel), run_fused(panel, wide)

    assert base.first_live_date == fused.first_live_date
    assert base.last_live_date == fused.last_live_date
    assert len(base.daily) == len(fused.daily)
    assert list(base.rebalances["rebalance_date"]) == list(fused.rebalances["rebalance_date"])
    assert base.estimation_window == fused.estimation_window
    assert base.periods_per_year == fused.periods_per_year


def test_fused_fund_differs_materially_from_the_base_somewhere():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    base, fused = run_base(panel), run_fused(panel, wide)

    keys = ["rebalance_date", "ticker"]
    gap = (fused.weights.set_index(keys)["target_weight"]
           - base.weights.set_index(keys)["target_weight"]).abs()
    assert gap.max() > 1e-3
    assert not np.allclose(fused.daily["daily_return"], base.daily["daily_return"])


def test_zero_strength_fused_run_reproduces_the_base_fund():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    base = run_base(panel)
    neutral = run_fused(panel, wide, strength=0.0)

    keys = ["rebalance_date", "ticker"]
    gap = (neutral.weights.set_index(keys)["target_weight"]
           - base.weights.set_index(keys)["target_weight"]).abs()
    assert gap.max() < 1e-12
    assert np.allclose(neutral.daily["daily_return"], base.daily["daily_return"], atol=1e-15)


def test_comparison_reports_direction_and_requires_a_shared_live_period():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    base_metrics = portfolios.performance_metrics(run_base(panel))
    fused_metrics = portfolios.performance_metrics(run_fused(panel, wide))
    comparison = fusion.fusion_comparison(base_metrics, fused_metrics)

    assert len(comparison) == len(fusion.COMPARISON_METRICS)
    assert set(comparison["fusion_effect"]) <= {"improved", "reduced", "unchanged"}
    for _, row in comparison.iterrows():
        assert row["difference_fused_minus_base"] == pytest.approx(
            row["fused_value"] - row["base_value"], abs=1e-15
        )
    # A shorter fused history must not be compared against the base.
    shortened = dict(fused_metrics, n_live_observations=fused_metrics["n_live_observations"] - 1)
    with pytest.raises(ValueError, match="same number of live observations"):
        fusion.fusion_comparison(base_metrics, shortened)


def test_sensitivity_covers_the_declared_strengths_without_selecting_one():
    panel = equity_panel()
    wide = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    base = run_base(panel)
    table = fusion.fusion_sensitivity(
        panel, wide, SECTOR_MAP, base, strengths=(0.0, 0.10, 0.25),
        window=SIGNAL_WINDOW, max_weight=0.50, estimation_window=WINDOW,
    )

    assert list(table["tilt_strength"]) == [0.0, 0.10, 0.25]
    assert table["is_declared_specification"].sum() == 1
    assert table.loc[table["tilt_strength"] == 0.25, "is_declared_specification"].all()
    assert (table["analysis_type"] == "sensitivity, not parameter optimisation").all()
    # Strength 0 reproduces the base fund exactly.
    zero = table[table["tilt_strength"] == 0.0].iloc[0]
    assert zero["max_abs_return_diff_vs_base"] < 1e-12
    assert zero["max_abs_weight_diff_vs_base"] < 1e-12
    assert zero["sharpe_diff_vs_base"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def _artifact(relative: str) -> pd.DataFrame:
    path = RESULTS / relative
    if not path.exists():                                       # pragma: no cover
        pytest.skip(f"{relative} not built yet - run scripts/run_part_b.py")
    return pd.read_csv(path)


def test_fund_artifacts_hold_exactly_thirteen_unique_funds():
    metrics = _artifact("tables/performance_metrics.csv")
    returns = _artifact("data/fund_returns.csv")
    weights = _artifact("data/fund_weights.csv")

    assert len(metrics) == 13 == metrics["fund_name"].nunique()
    assert returns["fund_name"].nunique() == 13
    assert weights["fund_name"].nunique() == 13
    fused = metrics[metrics["fund_name"] == "Equity Risk Parity + Sentiment"]
    assert len(fused) == 1
    assert fused["asset_family"].iloc[0] == "Equity"
    assert fused["method"].iloc[0] == "Risk Parity + Sentiment"


def test_the_nine_base_funds_are_unchanged_by_the_fusion_phase():
    metrics = _artifact("tables/performance_metrics.csv").set_index("fund_name")
    # Values as reported and reviewed in the previous phase, at the precision
    # they were reported to (4 decimals), so this is a genuine regression check
    # rather than a comparison of the file with itself.
    reviewed = {
        "Combined Equal Weight": (0.1514, 0.2160, 0.7608, -0.2787),
        "Combined Minimum Variance": (0.0587, 0.1252, 0.5180, -0.1578),
        "Combined Risk Parity": (0.1397, 0.1620, 0.8881, -0.1947),
        "Equity Equal Weight": (0.1264, 0.1612, 0.8193, -0.2025),
        "Equity Minimum Variance": (0.0586, 0.1250, 0.5179, -0.1565),
        "Equity Risk Parity": (0.0991, 0.1453, 0.7232, -0.1849),
        "Crypto Equal Weight": (0.4050, 0.8189, 0.8288, -0.8157),
        "Crypto Minimum Variance": (0.6981, 0.7691, 1.0747, -0.7282),
        "Crypto Risk Parity": (0.4429, 0.7989, 0.8624, -0.7987),
    }
    for fund, (ret, vol, sharpe, mdd) in reviewed.items():
        row = metrics.loc[fund]
        assert row["annualised_return"] == pytest.approx(ret, abs=1e-4), fund
        assert row["annualised_volatility"] == pytest.approx(vol, abs=1e-4), fund
        assert row["sharpe_ratio"] == pytest.approx(sharpe, abs=1e-4), fund
        assert row["max_drawdown"] == pytest.approx(mdd, abs=1e-4), fund

    # Base rows keep their own live periods and observation counts.
    returns = _artifact("data/fund_returns.csv")
    per_fund = returns.groupby("fund_name")["date"].count()
    assert per_fund["Equity Risk Parity"] == per_fund["Equity Risk Parity + Sentiment"]


def test_optimiser_diagnostics_excludes_the_fused_fund():
    diagnostics = _artifact("tables/optimiser_diagnostics.csv")
    assert "Equity Risk Parity + Sentiment" not in set(diagnostics["fund_name"])
    # Equal Weight needs no solver; the three optimised methods x three families.
    assert set(diagnostics["method"]) == {"Minimum Variance", "Risk Parity",
                                          "Maximum Sharpe"}
    assert diagnostics["fund_name"].nunique() == 9


def test_fusion_diagnostics_artifact_has_one_row_per_rebalance():
    diagnostics = _artifact("tables/fusion_diagnostics.csv")
    weights = _artifact("data/fund_weights.csv")
    fused_rebalances = weights[
        weights["fund_name"] == "Equity Risk Parity + Sentiment"
    ]["rebalance_date"].nunique()

    assert list(diagnostics.columns) == fusion.FUSION_DIAGNOSTICS_COLUMNS
    assert len(diagnostics) == fused_rebalances
    assert diagnostics["rebalance_date"].is_unique
    assert not diagnostics["same_day_raw_sentiment_used"].any()
    assert (diagnostics["signal_observations"] == fusion.SIGNAL_WINDOW).all()
    assert (diagnostics["tilt_strength"] == fusion.TILT_STRENGTH).all()
    assert np.allclose(diagnostics["weight_sum"], 1.0, atol=1e-12)
    assert (diagnostics["tilted_max_weight"] <= diagnostics["max_weight_bound"]).all()
    assert (diagnostics["signal_window_end"] <= diagnostics["rebalance_date"]).all()
    assert (diagnostics["latest_raw_sentiment_date"] < diagnostics["rebalance_date"]).all()


def test_written_fusion_turnover_uses_the_one_way_convention():
    """The artifact's turnover must be comparable with every other fund's."""
    diagnostics = _artifact("tables/fusion_diagnostics.csv")
    weights = _artifact("data/fund_weights.csv")

    # One-way turnover equals active share for these fully invested portfolios.
    assert np.allclose(
        diagnostics["base_to_tilt_turnover"], diagnostics["active_share_vs_base"], atol=1e-12
    )

    # Recomputed straight from the written base and fused target weights.
    keys = ["rebalance_date", "ticker"]
    base = weights[weights["fund_name"] == "Equity Risk Parity"].set_index(keys)["target_weight"]
    fused = weights[
        weights["fund_name"] == "Equity Risk Parity + Sentiment"
    ].set_index(keys)["target_weight"]
    one_way = (
        (fused - base).abs().groupby(level="rebalance_date").sum() / 2.0
    ).rename("expected")
    # Both sides keep the CSV's own ISO date strings, so the keys align.
    written = diagnostics.set_index("rebalance_date")["base_to_tilt_turnover"]
    merged = pd.concat([one_way, written], axis=1).dropna()

    assert len(merged) == len(diagnostics)
    assert np.allclose(merged["base_to_tilt_turnover"], merged["expected"], atol=1e-12)
    # And it is strictly below the gross two-sided sum it used to report.
    assert (merged["base_to_tilt_turnover"] < 2 * merged["expected"]).all()


def test_comparison_metrics_reconstruct_from_the_written_returns():
    comparison = _artifact("tables/fusion_comparison.csv")
    returns = _artifact("data/fund_returns.csv")
    metrics = _artifact("tables/performance_metrics.csv").set_index("fund_name")

    for fund, column in [("Equity Risk Parity", "base_value"),
                         ("Equity Risk Parity + Sentiment", "fused_value")]:
        series = returns[returns["fund_name"] == fund].sort_values("date")["daily_return"]
        ppy = int(metrics.loc[fund, "periods_per_year"])
        n = len(series)
        expected = {
            "annualised_return": float(np.prod(1 + series.to_numpy())) ** (ppy / n) - 1,
            "annualised_volatility": float(series.std(ddof=1) * np.sqrt(ppy)),
            "sharpe_ratio": float(np.sqrt(ppy) * series.mean() / series.std(ddof=1)),
        }
        for metric, value in expected.items():
            written = comparison.loc[comparison["metric"] == metric, column].iloc[0]
            assert written == pytest.approx(value, abs=1e-12), (fund, metric)


def test_sensitivity_artifact_keeps_the_declared_specification():
    table = _artifact("tables/fusion_sensitivity.csv")
    assert sorted(table["tilt_strength"]) == list(fusion.SENSITIVITY_STRENGTHS)
    assert table["is_declared_specification"].sum() == 1
    assert table.loc[table["is_declared_specification"], "tilt_strength"].iloc[0] == (
        fusion.TILT_STRENGTH
    )
    zero = table[table["tilt_strength"] == 0.0].iloc[0]
    assert zero["max_abs_return_diff_vs_base"] < 1e-12
    assert zero["sharpe_diff_vs_base"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# The generic research overlay: sleeve preservation and the cap rule
# ---------------------------------------------------------------------------

CRYPTO = ("XBT-USD", "XET-USD")
CAP = portfolios.EQUITY_MAX_WEIGHT
# Six synthetic names at 1/6 cannot fit under the real 0.10 cap (6 x 0.10 < 1),
# so the hand-built tests declare a cap their own panel can hold.
SYNTH_CAP = 0.30


def equity_universe() -> fusion.AssetUniverse:
    return fusion.declare_universe(list(SECTORS), [], SECTOR_MAP)


def combined_universe() -> fusion.AssetUniverse:
    return fusion.declare_universe(list(SECTORS), list(CRYPTO), SECTOR_MAP)


def combined_base(equity_total: float = 0.9) -> pd.Series:
    """Six equity names sharing `equity_total`, two coins sharing the rest."""
    equity = pd.Series({t: equity_total / len(SECTORS) for t in SECTORS}, dtype=float)
    crypto = pd.Series({t: (1.0 - equity_total) / len(CRYPTO) for t in CRYPTO}, dtype=float)
    return pd.concat([equity, crypto])


def scores_for(tickers, pattern: dict[str, float] | None = None) -> pd.Series:
    pattern = pattern or {"Tech": 1.0, "Energy": 0.0, "Utilities": -1.0}
    return pd.Series({t: pattern[SECTORS[t]] for t in tickers}, dtype=float)


def test_overlay_strength_zero_returns_the_base_weights_bit_for_bit():
    """Exact equality, not allclose: the fast path must skip the arithmetic."""
    for base, universe in ((BASE, equity_universe()), (combined_base(), combined_universe())):
        scores = scores_for(SECTORS)
        weights, info = fusion.sleeve_preserving_tilt(
            base, scores, universe, strength=0.0, max_weight=SYNTH_CAP
        )
        assert list(weights.index) == list(base.index)
        assert (weights.to_numpy() == base.to_numpy()).all()
        assert weights.equals(base)
        assert info["base_to_tilt_turnover"] == 0.0
        assert info["cap_rule_applied"] is False
        assert info["fallback_reason"] == fusion.FALLBACK_NONE


def test_overlay_preserves_an_equity_only_sleeve():
    universe = equity_universe()
    weights, info = fusion.sleeve_preserving_tilt(
        BASE, scores_for(SECTORS), universe, strength=fusion.TILT_STRENGTH,
        max_weight=SYNTH_CAP,
    )
    assert info["equity_sleeve_before"] == pytest.approx(1.0, abs=1e-12)
    assert info["equity_sleeve_after"] == pytest.approx(1.0, abs=1e-12)
    assert info["crypto_sleeve_before"] == 0.0 and info["crypto_sleeve_after"] == 0.0
    # Tech up, Utilities down, Energy unchanged - the published algebra.
    assert weights["AAA"] > BASE["AAA"] and weights["EEE"] < BASE["EEE"]
    assert weights["CCC"] == pytest.approx(BASE["CCC"], abs=1e-12)


def test_overlay_preserves_both_sleeves_for_a_combined_fund():
    base, universe = combined_base(0.85), combined_universe()
    _, info = fusion.sleeve_preserving_tilt(
        base, scores_for(SECTORS), universe, strength=fusion.TILT_STRENGTH,
        max_weight=SYNTH_CAP,
    )
    assert info["equity_sleeve_before"] == pytest.approx(0.85, abs=1e-12)
    assert info["equity_sleeve_after"] == pytest.approx(0.85, abs=1e-12)
    assert info["crypto_sleeve_before"] == pytest.approx(0.15, abs=1e-12)
    assert info["crypto_sleeve_after"] == pytest.approx(0.15, abs=1e-12)
    assert abs(info["equity_sleeve_after"] - info["equity_sleeve_before"]) <= (
        portfolios.CONSTRAINT_TOLERANCE
    )


def test_overlay_leaves_every_crypto_weight_exactly_unchanged():
    base, universe = combined_base(0.7), combined_universe()
    weights, _ = fusion.sleeve_preserving_tilt(
        base, scores_for(SECTORS), universe, strength=0.5, max_weight=SYNTH_CAP
    )
    assert (weights[list(CRYPTO)].to_numpy() == base[list(CRYPTO)].to_numpy()).all()


def test_overlay_weights_stay_long_only_and_sum_to_one():
    for total in (1.0, 0.9, 0.62):
        base = BASE if total == 1.0 else combined_base(total)
        universe = equity_universe() if total == 1.0 else combined_universe()
        weights, _ = fusion.sleeve_preserving_tilt(
            base, scores_for(SECTORS), universe, strength=0.9, max_weight=SYNTH_CAP
        )
        assert weights.min() >= -portfolios.CONSTRAINT_TOLERANCE
        assert float(weights.sum()) == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


def test_overlay_respects_the_cap_and_records_the_redistribution():
    # Two names already at the cap; the tilt would push the Tech pair through it.
    base = pd.Series({"AAA": 0.30, "BBB": 0.10, "CCC": 0.15, "DDD": 0.15,
                      "EEE": 0.15, "FFF": 0.15}, dtype=float)
    weights, info = fusion.sleeve_preserving_tilt(
        base, scores_for(SECTORS), equity_universe(),
        strength=fusion.TILT_STRENGTH, max_weight=0.30,
    )
    assert weights.max() <= 0.30 + portfolios.CONSTRAINT_TOLERANCE
    assert info["cap_rule_applied"] is True
    assert info["n_names_capped"] >= 1
    assert info["redistributed_mass"] > 0
    assert info["cap_iterations"] >= 1
    assert info["fallback_reason"] == fusion.FALLBACK_NONE
    assert float(weights.sum()) == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


def test_cap_redistribution_is_deterministic_and_order_independent():
    weights = pd.Series({"AAA": 0.45, "BBB": 0.25, "CCC": 0.20, "DDD": 0.10}, dtype=float)
    eligible = weights.index
    first, info_a = fusion.redistribute_to_cap(weights, 0.30, eligible=eligible)
    again, info_b = fusion.redistribute_to_cap(weights, 0.30, eligible=eligible)
    shuffled = weights.iloc[[3, 1, 0, 2]]
    third, _ = fusion.redistribute_to_cap(shuffled, 0.30, eligible=shuffled.index)
    assert (first.to_numpy() == again.to_numpy()).all()
    assert info_a == info_b
    assert first.reindex(third.index).round(12).equals(third.round(12))
    assert float(first.sum()) == pytest.approx(float(weights.sum()), abs=1e-12)


def test_cap_redistribution_never_activates_a_zero_weight_holding():
    base = pd.Series({"AAA": 0.50, "BBB": 0.50, "CCC": 0.0, "DDD": 0.0,
                      "EEE": 0.0, "FFF": 0.0}, dtype=float)
    weights, info = fusion.sleeve_preserving_tilt(
        base, scores_for(SECTORS), equity_universe(), strength=0.25, max_weight=0.60,
    )
    assert (weights[["CCC", "DDD", "EEE", "FFF"]] == 0.0).all()
    assert info["n_eligible_for_redistribution"] in (0, 2)


def test_the_helper_reports_an_infeasible_cap_without_repairing_it():
    """Helper-level defence, not a `sleeve_preserving_tilt` input.

    A sleeve of 1.0 cannot fit two names at a 0.10 cap. `sleeve_preserving_tilt`
    can never reach this state - it rejects an above-cap base outright - so the
    branch is exercised on the helper directly and must return the input
    untouched with the declared reason.
    """
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5}, dtype=float)
    unchanged, info = fusion.redistribute_to_cap(weights, CAP, eligible=weights.index)
    assert (unchanged.to_numpy() == weights.to_numpy()).all()
    assert info["converged"] is False
    assert info["reason"] == fusion.FALLBACK_CAP_INFEASIBLE
    assert info["redistributed_mass"] == 0.0


def test_an_above_cap_base_is_rejected_at_every_strength():
    """No public overlay path may return an already-invalid portfolio."""
    base = pd.Series({"AAA": 0.5, "BBB": 0.5, "CCC": 0.0, "DDD": 0.0,
                      "EEE": 0.0, "FFF": 0.0}, dtype=float)
    for strength in (0.0, fusion.TILT_STRENGTH, 0.9):
        with pytest.raises(ValueError, match="above the declared maximum-weight bound"):
            fusion.sleeve_preserving_tilt(
                base, scores_for(SECTORS), equity_universe(),
                strength=strength, max_weight=CAP,
            )


def test_an_above_cap_crypto_weight_is_rejected_before_the_no_equity_fallback():
    """The bound covers the declared panel, so a coin cannot slip through it."""
    base = pd.concat([
        pd.Series({t: 0.0 for t in SECTORS}, dtype=float),
        pd.Series({"XBT-USD": 0.9, "XET-USD": 0.1}, dtype=float),
    ])
    with pytest.raises(ValueError, match="XBT-USD"):
        fusion.sleeve_preserving_tilt(
            base, scores_for(SECTORS), combined_universe(),
            strength=0.0, max_weight=SYNTH_CAP,
        )


def test_overlay_falls_back_when_there_is_no_equity_sleeve():
    base = pd.concat([
        pd.Series({t: 0.0 for t in SECTORS}, dtype=float),
        pd.Series({t: 0.5 for t in CRYPTO}, dtype=float),
    ])
    weights, info = fusion.sleeve_preserving_tilt(
        base, scores_for(SECTORS), combined_universe(), strength=0.25, max_weight=0.5,
    )
    assert (weights.to_numpy() == base.to_numpy()).all()
    assert info["fallback_reason"] == fusion.FALLBACK_NO_EQUITY_SLEEVE
    assert info["equity_sleeve_before"] == 0.0
    assert info["crypto_sleeve_after"] == pytest.approx(1.0, abs=1e-12)


def test_universe_declaration_rejects_bad_coverage():
    with pytest.raises(ValueError, match="both equity and crypto"):
        fusion.declare_universe(["AAA", "BBB"], ["BBB"], SECTOR_MAP)
    with pytest.raises(ValueError, match="does not cover equity"):
        fusion.declare_universe(["AAA", "ZZZ"], list(CRYPTO), SECTOR_MAP)
    with pytest.raises(ValueError, match="repeats"):
        fusion.declare_universe(["AAA", "AAA"], [], SECTOR_MAP)
    with pytest.raises(ValueError, match="empty"):
        fusion.declare_universe([], [], SECTOR_MAP)
    mislabelled = pd.concat([SECTOR_MAP, pd.Series({"XBT-USD": "Tech"})])
    with pytest.raises(ValueError, match="scored as equity"):
        fusion.declare_universe(list(SECTORS), list(CRYPTO), mislabelled)


def test_overlay_rejects_an_undeclared_or_missing_ticker():
    universe = combined_universe()
    stray = pd.concat([combined_base(), pd.Series({"QQQ": 0.0})])
    with pytest.raises(ValueError, match="neither declared universe"):
        fusion.sleeve_preserving_tilt(stray / stray.sum(), scores_for(SECTORS), universe)
    short = combined_base().drop("XET-USD")
    with pytest.raises(ValueError, match="missing from the panel"):
        fusion.sleeve_preserving_tilt(short / short.sum(), scores_for(SECTORS), universe)


@pytest.mark.parametrize("strength", [0.0, fusion.TILT_STRENGTH])
def test_overlay_rejects_a_missing_sector_score(strength):
    """The fast path skips the arithmetic, never the validation."""
    partial = scores_for(SECTORS).drop("AAA")
    with pytest.raises(ValueError, match="needs a sector score"):
        fusion.sleeve_preserving_tilt(BASE, partial, equity_universe(),
                                      strength=strength, max_weight=SYNTH_CAP)


@pytest.mark.parametrize("strength", [0.0, fusion.TILT_STRENGTH])
def test_overlay_rejects_non_finite_sector_scores(strength):
    broken = scores_for(SECTORS).copy()
    broken.iloc[0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        fusion.sleeve_preserving_tilt(BASE, broken, equity_universe(),
                                      strength=strength, max_weight=SYNTH_CAP)


@pytest.mark.parametrize("strength", [0.0, fusion.TILT_STRENGTH])
def test_overlay_rejects_scores_outside_the_centred_rank_range(strength):
    beyond = scores_for(SECTORS).copy()
    beyond.iloc[0] = 1.5
    with pytest.raises(ValueError, match=r"outside the centred rank range"):
        fusion.sleeve_preserving_tilt(BASE, beyond, equity_universe(),
                                      strength=strength, max_weight=SYNTH_CAP)


def test_a_valid_strength_zero_base_is_returned_exactly_unchanged():
    base = combined_base(0.9)
    weights, info = fusion.sleeve_preserving_tilt(
        base, scores_for(SECTORS), combined_universe(), strength=0.0, max_weight=SYNTH_CAP,
    )
    assert (weights.to_numpy() == base.to_numpy()).all()
    assert weights.equals(base)
    assert info["fallback_reason"] == fusion.FALLBACK_NONE


@pytest.mark.parametrize("strength", [-0.1, 1.0, 2.0, float("nan"), float("inf")])
def test_overlay_rejects_an_invalid_strength(strength):
    with pytest.raises(ValueError):
        fusion.sleeve_preserving_tilt(BASE, scores_for(SECTORS), equity_universe(),
                                      strength=strength)


def test_overlay_rejects_non_finite_and_invalid_base_weights():
    universe = equity_universe()
    broken = BASE.copy()
    broken.iloc[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fusion.sleeve_preserving_tilt(broken, scores_for(SECTORS), universe)
    negative = BASE.copy()
    negative.iloc[0] = -0.1
    negative.iloc[1] += 0.1
    with pytest.raises(ValueError, match="long-only"):
        fusion.sleeve_preserving_tilt(negative, scores_for(SECTORS), universe)
    unnormalised = BASE * 2
    with pytest.raises(ValueError, match="not 1"):
        fusion.sleeve_preserving_tilt(unnormalised, scores_for(SECTORS), universe)
    with pytest.raises(ValueError, match="needs a sector score"):
        fusion.sleeve_preserving_tilt(BASE, scores_for(SECTORS) * np.nan, universe,
                                      max_weight=SYNTH_CAP)


def test_overlay_weight_fn_keeps_the_no_look_ahead_invariants():
    panel = equity_panel()
    index = sector_index_frame(panel.index)
    signal = fusion.prepare_signal_frame(index)
    records: list[dict] = []
    weight_fn = fusion.sentiment_overlay_weight_fn(
        portfolios.equal_weight, signal, SECTOR_MAP, equity_universe(), panel.index,
        strength=fusion.TILT_STRENGTH, window=SIGNAL_WINDOW, max_weight=SYNTH_CAP,
        diagnostics=records, scenario_name="[Research] Equal Weight + Sentiment",
        base_fund="Equal Weight", asset_family="Equity", method="Equal Weight + Sentiment",
    )
    portfolios.walk_forward_backtest(
        panel, weight_fn, fund_name="[Research] Equal Weight + Sentiment",
        asset_family="Equity", method="Equal Weight + Sentiment",
        window=WINDOW, periods_per_year=252,
    )
    assert records
    frame = fusion.overlay_diagnostics_frame(records)
    assert list(frame.columns) == fusion.OVERLAY_DIAGNOSTICS_COLUMNS
    assert not frame["same_day_raw_sentiment_used"].any()
    assert (frame["signal_observations"] == SIGNAL_WINDOW).all()
    assert (frame["return_window_end"] < frame["rebalance_date"]).all()
    assert (frame["latest_raw_sentiment_date"] < frame["rebalance_date"]).all()
    assert (frame["signal_window_end"] <= frame["rebalance_date"]).all()
    assert (frame["fallback_reason"] == fusion.FALLBACK_NONE).all()


def test_overlay_weight_fn_rejects_a_short_signal_window():
    panel = equity_panel()
    signal = fusion.prepare_signal_frame(sector_index_frame(panel.index))
    weight_fn = fusion.sentiment_overlay_weight_fn(
        portfolios.equal_weight, signal.tail(3), SECTOR_MAP, equity_universe(),
        panel.index, window=SIGNAL_WINDOW,
    )
    with pytest.raises(ValueError, match="insufficient lagged-sentiment history"):
        weight_fn(panel.iloc[:WINDOW])


def test_the_published_tilt_path_is_untouched_by_the_overlay():
    """The published function keeps its own behaviour, residual and all."""
    zeros = pd.Series(0.0, index=BASE.index)
    published = fusion.tilt_weights(BASE, zeros, strength=0.0, max_weight=SYNTH_CAP)
    assert published.equals(BASE / BASE.sum())
    assert fusion.TILT_STRENGTH == 0.25 and fusion.SIGNAL_WINDOW == 20
    assert "sentiment_tilted_risk_parity" in fusion.__all__
    table = _artifact("tables/fusion_sensitivity.csv")
    zero = table[table["tilt_strength"] == 0.0].iloc[0]
    # Still the published residual: the fast path lives in the overlay only.
    assert 0 < zero["max_abs_weight_diff_vs_base"] < 1e-15


# ---------------------------------------------------------------------------
# The seven planned overlays, replayed on the saved weights (read-only)
# ---------------------------------------------------------------------------

OVERLAY_BASES = [
    "Equity Equal Weight", "Equity Minimum Variance", "Equity Maximum Sharpe",
    "Combined Equal Weight", "Combined Minimum Variance", "Combined Risk Parity",
    "Combined Maximum Sharpe",
]
# Measured in the S1 feasibility probe: only the two cap-bound methods need the
# redistribution rule, and they need it at every rebalance.
EXPECTED_CAP_REBALANCES = {
    "Equity Equal Weight": 0, "Equity Minimum Variance": 36, "Equity Maximum Sharpe": 36,
    "Combined Equal Weight": 0, "Combined Minimum Variance": 36, "Combined Risk Parity": 0,
    "Combined Maximum Sharpe": 36,
}


@pytest.fixture(scope="module")
def saved_shelf():
    """The real weights, sector index and declared universes. Read-only."""
    weights_path = RESULTS / "data" / "fund_weights.csv"
    holdings_path = RESULTS / "tables" / "current_fund_holdings.csv"
    index_path = RESULTS / "data" / "sector_sentiment_index.csv"
    for path in (weights_path, holdings_path, index_path):
        if not path.exists():                                   # pragma: no cover
            pytest.skip(f"{path.name} not built yet - run scripts/run_part_b.py")

    weights = pd.read_csv(weights_path, parse_dates=["rebalance_date"])
    holdings = pd.read_csv(holdings_path)
    signal = fusion.prepare_signal_frame(
        pd.read_csv(index_path, parse_dates=["date"])
    )
    equity_rows = holdings[holdings["fund_name"] == "Equity Equal Weight"]
    crypto_rows = holdings[holdings["fund_name"] == "Crypto Equal Weight"]
    sector_map = equity_rows.set_index("ticker")["sector_or_asset_class"]
    return {
        "weights": weights,
        "signal": signal,
        "sector_map": sector_map,
        "equity": tuple(sector_map.index),
        "crypto": tuple(crypto_rows["ticker"]),
    }


@pytest.mark.parametrize("fund", OVERLAY_BASES)
def test_planned_overlays_hold_every_invariant_on_the_real_weights(fund, saved_shelf):
    weights = saved_shelf["weights"]
    fund_weights = weights[weights["fund_name"] == fund]
    panel_tickers = sorted(fund_weights["ticker"].unique())
    equity = [t for t in panel_tickers if t in set(saved_shelf["equity"])]
    crypto = [t for t in panel_tickers if t in set(saved_shelf["crypto"])]
    universe = fusion.declare_universe(equity, crypto, saved_shelf["sector_map"])

    capped_rebalances = 0
    for date, group in fund_weights.groupby("rebalance_date"):
        base = group.set_index("ticker")["target_weight"].reindex(panel_tickers)
        signal, meta = fusion.sector_signal_at(saved_shelf["signal"], date, window=20)
        assert meta["signal_observations"] == 20
        assert meta["latest_raw_sentiment_date"] < date
        assert meta["same_day_raw_sentiment_used"] is False

        scores = fusion.map_sector_scores_to_tickers(
            fusion.centred_rank_scores(signal), saved_shelf["sector_map"],
            tickers=pd.Index(equity),
        )
        overlaid, info = fusion.sleeve_preserving_tilt(
            base, scores, universe, strength=fusion.TILT_STRENGTH, max_weight=CAP,
        )

        assert info["fallback_reason"] == fusion.FALLBACK_NONE, (fund, date)
        assert overlaid.max() <= CAP + portfolios.CONSTRAINT_TOLERANCE
        assert overlaid.min() >= -portfolios.CONSTRAINT_TOLERANCE
        assert float(overlaid.sum()) == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)
        assert abs(info["equity_sleeve_after"] - info["equity_sleeve_before"]) <= (
            portfolios.CONSTRAINT_TOLERANCE
        )
        assert info["crypto_sleeve_after"] == info["crypto_sleeve_before"]
        if crypto:
            assert (overlaid[crypto].to_numpy() == base[crypto].to_numpy()).all()
        capped_rebalances += int(info["cap_rule_applied"])

        zero, zero_info = fusion.sleeve_preserving_tilt(
            base, scores, universe, strength=0.0, max_weight=CAP,
        )
        assert (zero.to_numpy() == base.to_numpy()).all()
        assert zero_info["cap_rule_applied"] is False

    assert len(fund_weights["rebalance_date"].unique()) == 36
    assert capped_rebalances == EXPECTED_CAP_REBALANCES[fund], fund


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
