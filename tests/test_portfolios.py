"""Station 3 backtest invariants: timeline, look-ahead safety, and formulas.

Core correctness runs on deterministic synthetic panels, so a failure points at
the engine rather than at the hosted data. One test at the end checks the real
combined panel produces 60 target weights per rebalance.

    python -m pytest -q tests/test_portfolios.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import portfolios

WINDOW = 5  # short window keeps the synthetic panels readable


def synthetic_panel(n_days: int = 90, n_assets: int = 3, seed: int = 7) -> pd.DataFrame:
    """Deterministic daily returns on a business-day calendar."""
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0005, 0.01, size=(n_days, n_assets))
    return pd.DataFrame(values, index=dates, columns=[f"A{i}" for i in range(n_assets)])


def run(panel: pd.DataFrame, weight_fn=portfolios.equal_weight, window: int = WINDOW):
    return portfolios.walk_forward_backtest(
        panel, weight_fn,
        fund_name="Test Fund", asset_family="Combined", method="Equal Weight",
        window=window, periods_per_year=252,
    )


# ---------------------------------------------------------------------------
# Timeline: no fund return before enough history, windows end before live dates
# ---------------------------------------------------------------------------

def test_no_fund_return_before_the_estimation_window_is_filled():
    panel = synthetic_panel()
    result = run(panel)

    first_live_pos = panel.index.get_loc(result.first_live_date)
    assert first_live_pos >= WINDOW
    assert result.daily.index.min() == result.first_live_date
    # Nothing earlier than the first live date has a fund return at all.
    assert (result.daily.index >= result.first_live_date).all()
    assert len(result.daily) == len(panel) - first_live_pos


def test_panel_shorter_than_the_window_has_no_live_period():
    panel = synthetic_panel(n_days=4)
    with pytest.raises(ValueError, match="too short"):
        run(panel)


def test_first_estimation_window_ends_before_the_first_live_date():
    result = run(synthetic_panel())
    first = result.rebalances.iloc[0]
    assert first["window_end"] < result.first_live_date
    assert first["window_start"] < first["window_end"]
    assert first["n_window_observations"] == WINDOW


def test_no_estimation_window_contains_its_own_rebalance_date():
    panel = synthetic_panel()
    seen_max_dates = []

    def spying_equal_weight(window_returns):
        seen_max_dates.append(window_returns.index.max())
        return portfolios.equal_weight(window_returns)

    result = run(panel, weight_fn=spying_equal_weight)

    assert len(seen_max_dates) == len(result.rebalances)
    for rebalance_date, last_seen in zip(
        result.rebalances["rebalance_date"], seen_max_dates, strict=True
    ):
        # The weight function never saw the rebalance date or anything after it.
        assert last_seen < rebalance_date
    for _, row in result.rebalances.iterrows():
        assert row["window_end"] < row["rebalance_date"]
        assert row["n_window_observations"] == WINDOW
        # window_end is the trading day IMMEDIATELY before the rebalance date.
        pos = panel.index.get_loc(row["rebalance_date"])
        assert row["window_end"] == panel.index[pos - 1]
        assert row["window_start"] == panel.index[pos - WINDOW]


def test_future_returns_cannot_change_earlier_weights_or_earlier_fund_returns():
    panel = synthetic_panel()
    base = run(panel)

    # Corrupt the final row - a look-ahead bug anywhere would propagate back.
    tampered = panel.copy()
    tampered.iloc[-1] = tampered.iloc[-1] + 5.0
    after = run(tampered)

    pd.testing.assert_series_equal(
        base.daily["daily_return"].iloc[:-1], after.daily["daily_return"].iloc[:-1]
    )
    pd.testing.assert_frame_equal(base.weights, after.weights)
    pd.testing.assert_frame_equal(base.rebalances, after.rebalances)
    assert base.first_live_date == after.first_live_date


def test_changing_a_mid_sample_return_leaves_all_prior_output_untouched():
    panel = synthetic_panel()
    base = run(panel)
    cut = base.daily.index[20]

    tampered = panel.copy()
    tampered.loc[cut] = tampered.loc[cut] - 0.25
    after = run(tampered)

    pd.testing.assert_series_equal(
        base.daily.loc[:cut, "daily_return"].iloc[:-1],
        after.daily.loc[:cut, "daily_return"].iloc[:-1],
    )
    prior_weights = base.weights[base.weights["rebalance_date"] <= cut]
    prior_after = after.weights[after.weights["rebalance_date"] <= cut]
    pd.testing.assert_frame_equal(prior_weights, prior_after)


# ---------------------------------------------------------------------------
# Rebalance cadence
# ---------------------------------------------------------------------------

def test_rebalances_only_on_the_first_observed_trading_day_of_each_month():
    panel = synthetic_panel(n_days=120)
    result = run(panel)

    first_days = (
        pd.Series(panel.index, index=panel.index)
        .groupby(panel.index.to_period("M"))
        .min()
    )
    expected = [d for d in first_days if panel.index.get_loc(d) >= WINDOW]
    assert list(result.rebalances["rebalance_date"]) == expected
    # One rebalance per calendar month covered, and no duplicates.
    assert result.rebalances["rebalance_date"].is_unique
    months = result.rebalances["rebalance_date"].dt.to_period("M")
    assert months.is_unique


def test_the_strategy_does_not_rebalance_daily():
    result = run(synthetic_panel(n_days=120))
    assert len(result.rebalances) < len(result.daily)
    # ~1 rebalance per 21 trading days, nowhere near one per day.
    assert len(result.rebalances) <= len(result.daily) / 15
    assert result.daily["rebalance_date"].nunique() == len(result.rebalances)


def test_month_start_rebalance_dates_skips_months_without_enough_history():
    index = pd.bdate_range("2020-01-01", periods=70)
    dates = portfolios.month_start_rebalance_dates(index, window=30)
    assert (dates > index[29]).all()
    assert index.get_loc(dates[0]) >= 30


# ---------------------------------------------------------------------------
# Weights: valid, equal, and drifting between rebalances
# ---------------------------------------------------------------------------

def test_target_weights_are_finite_long_only_and_sum_to_one():
    result = run(synthetic_panel())
    weights = result.weights["target_weight"]

    assert np.isfinite(weights).all()
    assert (weights >= 0).all()
    sums = result.weights.groupby("rebalance_date")["target_weight"].sum()
    assert np.allclose(sums, 1.0, atol=1e-12)


def test_equal_weights_are_exactly_one_over_n_at_every_rebalance():
    panel = synthetic_panel(n_assets=4)
    result = run(panel)
    for _, group in result.weights.groupby("rebalance_date"):
        assert len(group) == 4
        assert np.allclose(group["target_weight"], 0.25, atol=1e-15)


def test_weight_function_returning_an_unknown_ticker_is_rejected():
    panel = synthetic_panel()

    def invents_a_ticker(window_returns):
        w = portfolios.equal_weight(window_returns) * 0.5
        return pd.concat([w, pd.Series({"ZZZ": 0.5})])

    with pytest.raises(ValueError, match="unknown ticker"):
        run(panel, weight_fn=invents_a_ticker)


def test_invalid_weight_functions_are_rejected_not_normalised():
    panel = synthetic_panel()

    def sums_to_two(window_returns):
        return pd.Series(2.0 / window_returns.shape[1], index=window_returns.columns)

    def has_a_short(window_returns):
        w = portfolios.equal_weight(window_returns).copy()
        w.iloc[0] = -0.5
        w.iloc[1] = w.iloc[1] + 0.5
        return w

    def has_a_nan(window_returns):
        w = portfolios.equal_weight(window_returns).copy()
        w.iloc[0] = np.nan
        return w

    for bad_fn, message in [
        (sums_to_two, "sum to 1"),
        (has_a_short, "long-only"),
        (has_a_nan, "NaN or inf"),
    ]:
        with pytest.raises(ValueError, match=message):
            run(panel, weight_fn=bad_fn)


def test_float_noise_in_the_weight_sum_is_renormalised_not_rejected():
    panel = synthetic_panel()

    def slightly_off(window_returns):
        w = portfolios.equal_weight(window_returns).copy()
        w.iloc[0] = w.iloc[0] + 1e-9
        return w

    result = run(panel, weight_fn=slightly_off)
    sums = result.weights.groupby("rebalance_date")["target_weight"].sum()
    assert np.allclose(sums, 1.0, atol=1e-12)


def test_weights_drift_between_rebalances_instead_of_resetting_daily():
    # Asset A0 always gains, A1 always loses, so a drifting portfolio must tilt
    # towards A0 on the days after a rebalance.
    dates = pd.bdate_range("2020-01-01", periods=40)
    panel = pd.DataFrame(
        {"A0": [0.10] * len(dates), "A1": [-0.05] * len(dates)}, index=dates
    )
    result = run(panel)

    rebalance_dates = set(result.rebalances["rebalance_date"])
    non_rebalance_days = [d for d in result.daily.index if d not in rebalance_dates]
    assert non_rebalance_days, "the test panel must contain non-rebalance live days"

    for date in non_rebalance_days:
        w = result.daily_weights.loc[date]
        assert w["A0"] > 0.5 and w["A1"] < 0.5      # drifted away from 50/50
        assert np.isclose(w.sum(), 1.0)

    for date in result.rebalances["rebalance_date"]:
        w = result.daily_weights.loc[date]
        assert np.allclose(w, 0.5, atol=1e-15)      # reset to target on rebalance days

    # Explicit drift formula check on the day after the first rebalance.
    first = result.rebalances["rebalance_date"].iloc[0]
    pos = result.daily.index.get_loc(first)
    next_day = result.daily.index[pos + 1]
    prev_w = result.daily_weights.loc[first]
    grown = prev_w * (1 + panel.loc[first])
    pd.testing.assert_series_equal(
        result.daily_weights.loc[next_day], (grown / grown.sum()).rename(next_day)
    )


def test_daily_return_uses_beginning_of_day_weights():
    panel = synthetic_panel(n_days=60, n_assets=3)
    result = run(panel)
    for date in result.daily.index:
        expected = float((result.daily_weights.loc[date] * panel.loc[date]).sum())
        assert np.isclose(result.daily["daily_return"].loc[date], expected, atol=1e-15)


def test_rebalance_day_return_uses_the_new_target_weights():
    dates = pd.bdate_range("2020-01-01", periods=40)
    panel = pd.DataFrame({"A0": [0.02] * 40, "A1": [-0.01] * 40}, index=dates)
    result = run(panel)
    first = result.rebalances["rebalance_date"].iloc[0]
    # Equal weights formed before `first` earn `first`'s return: 0.5*2% + 0.5*-1%.
    assert np.isclose(result.daily["daily_return"].loc[first], 0.005, atol=1e-15)


def test_latest_target_weights_are_the_current_holdings():
    result = run(synthetic_panel(n_assets=4))
    latest = result.latest_target_weights
    assert len(latest) == 4
    assert np.isclose(latest.sum(), 1.0)
    last_rebalance = result.rebalances["rebalance_date"].max()
    expected = result.weights[result.weights["rebalance_date"] == last_rebalance]
    assert set(latest.index) == set(expected["ticker"])


# ---------------------------------------------------------------------------
# Missing live returns and eligibility
# ---------------------------------------------------------------------------

def _panel_with_missing_block(missing_positions: range, n_days: int = 60) -> pd.DataFrame:
    """Three assets returning 1%/day, with A2's returns missing over a block."""
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    panel = pd.DataFrame(0.01, index=dates, columns=["A0", "A1", "A2"])
    panel.iloc[list(missing_positions), panel.columns.get_loc("A2")] = np.nan
    return panel


def test_missing_live_return_for_a_held_asset_raises_a_clear_error():
    # A2 is eligible at the first rebalance (its window is complete) and then
    # stops reporting while held - the engine must refuse to invent a 0.
    panel = _panel_with_missing_block(range(30, 34))
    with pytest.raises(ValueError, match=r"missing live return on .* for held asset\(s\).*A2"):
        run(panel)


def test_missing_return_for_a_zero_weight_asset_does_not_affect_the_portfolio():
    # A2's returns are missing from the start, so it is never eligible and
    # never held; its NaNs must be ignored rather than fail or distort.
    panel = _panel_with_missing_block(range(0, 50))
    result = run(panel)

    assert (result.daily_weights["A2"] == 0.0).all()
    # A0 and A1 at 1%/day, equally weighted: the fund earns exactly 1%/day.
    assert np.allclose(result.daily["daily_return"], 0.01, atol=1e-15)
    assert result.daily["daily_return"].notna().all()


def test_ineligible_asset_is_emitted_with_zero_target_and_its_pre_trade_weight():
    panel = _panel_with_missing_block(range(0, 50))
    result = run(panel)
    reb = result.rebalances

    # Every rebalance emits a row for all 3 universe assets, while the audit
    # field records how many were eligible.
    per_rebalance = result.weights.groupby("rebalance_date")["ticker"].count()
    assert (per_rebalance == 3).all()
    assert (reb["n_eligible_assets"] < 3).any()

    a2_rows = result.weights[result.weights["ticker"] == "A2"].set_index("rebalance_date")
    ineligible = a2_rows[~a2_rows["is_eligible"]]
    assert len(ineligible) >= 2
    assert (ineligible["target_weight"] == 0.0).all()

    # At the second rebalance a prior portfolio exists, so A2's actual
    # pre-trade weight (0.0 - it was not held) is recorded, not NaN.
    second = reb["rebalance_date"].iloc[1]
    assert not reb["has_prior_portfolio"].iloc[0]
    assert reb["has_prior_portfolio"].iloc[1]
    assert a2_rows.loc[second, "pre_rebalance_weight"] == 0.0
    assert a2_rows.loc[second, "target_weight"] == 0.0

    # Eligible assets still split 100% between them.
    sums = result.weights.groupby("rebalance_date")["target_weight"].sum()
    assert np.allclose(sums, 1.0, atol=1e-12)


def test_asset_dropped_from_the_targets_is_sold_with_its_pre_rebalance_weight_recorded():
    panel = synthetic_panel(n_days=90, n_assets=3)
    first_rebalance = portfolios.month_start_rebalance_dates(panel.index, window=WINDOW)[0]

    def drops_a2_after_the_first_rebalance(window_returns):
        """Equal weight, but excludes A2 once the first month is over."""
        if window_returns.index.max() > first_rebalance:
            kept = [c for c in window_returns.columns if c != "A2"]
            return portfolios.equal_weight(window_returns[kept])
        return portfolios.equal_weight(window_returns)

    result = run(panel, weight_fn=drops_a2_after_the_first_rebalance)
    a2 = result.weights[result.weights["ticker"] == "A2"].set_index("rebalance_date")
    second = result.rebalances["rebalance_date"].iloc[1]

    # A2 was held through the first month, then traded to zero.
    assert a2.loc[second, "target_weight"] == 0.0
    assert a2.loc[second, "pre_rebalance_weight"] > 0.0
    assert a2.loc[second, "is_eligible"]           # window-eligible, simply not selected
    assert (result.daily_weights.loc[second:, "A2"] == 0.0).all()

    # The sale is inside the recorded turnover.
    group = result.weights[result.weights["rebalance_date"] == second]
    expected = 0.5 * float(
        (group["target_weight"] - group["pre_rebalance_weight"]).abs().sum()
    )
    recorded = float(result.rebalances["turnover"].iloc[1])
    assert np.isclose(recorded, expected, atol=1e-15)
    assert recorded >= 0.5 * float(a2.loc[second, "pre_rebalance_weight"])


def test_turnover_reconstructs_from_every_full_universe_weight_group():
    panel = _panel_with_missing_block(range(0, 50), n_days=90)
    result = run(panel)
    traded = result.rebalances[result.rebalances["has_prior_portfolio"]]

    for date in traded["rebalance_date"]:
        group = result.weights[result.weights["rebalance_date"] == date]
        assert len(group) == 3                       # full universe, not just eligible
        reconstructed = 0.5 * float(
            (group["target_weight"] - group["pre_rebalance_weight"]).abs().sum()
        )
        recorded = float(traded.loc[traded["rebalance_date"] == date, "turnover"].iloc[0])
        assert np.isclose(reconstructed, recorded, atol=1e-15)


# ---------------------------------------------------------------------------
# Turnover
# ---------------------------------------------------------------------------

def test_turnover_is_zero_at_inception_and_follows_the_formula_afterwards():
    panel = synthetic_panel(n_days=120)
    result = run(panel)
    reb = result.rebalances

    assert reb["turnover"].iloc[0] == 0.0
    assert reb["has_prior_portfolio"].iloc[0] is np.False_ or not reb["has_prior_portfolio"].iloc[0]
    assert np.isnan(
        result.weights[result.weights["rebalance_date"] == reb["rebalance_date"].iloc[0]]
        ["pre_rebalance_weight"]
    ).all()

    # Every later rebalance: 0.5 * sum(|target - pre_rebalance|), and non-zero
    # because the weights drifted during the month.
    later = result.weights[result.weights["rebalance_date"] != reb["rebalance_date"].iloc[0]]
    for date, group in later.groupby("rebalance_date"):
        expected = 0.5 * float(
            (group["target_weight"] - group["pre_rebalance_weight"]).abs().sum()
        )
        recorded = float(reb.loc[reb["rebalance_date"] == date, "turnover"].iloc[0])
        assert np.isclose(recorded, expected, atol=1e-15)
        assert recorded > 0.0


def test_turnover_matches_a_hand_computed_two_asset_rebalance():
    # A0 +10%/day, A1 flat. Equal weights at the first rebalance drift, and the
    # next rebalance trades back to 50/50.
    dates = pd.bdate_range("2020-01-01", periods=45)
    panel = pd.DataFrame({"A0": [0.10] * 45, "A1": [0.0] * 45}, index=dates)
    result = run(panel)
    reb = result.rebalances

    second = reb["rebalance_date"].iloc[1]
    pre = (
        result.weights[
            (result.weights["rebalance_date"] == second)
        ]
        .set_index("ticker")["pre_rebalance_weight"]
    )
    expected = 0.5 * float((pd.Series({"A0": 0.5, "A1": 0.5}) - pre).abs().sum())
    assert np.isclose(float(reb["turnover"].iloc[1]), expected, atol=1e-15)
    # Hand check: pre-rebalance A0 weight must exceed 0.5 after a month of gains.
    assert pre["A0"] > 0.5


# ---------------------------------------------------------------------------
# Formulas, against hand-calculated examples
# ---------------------------------------------------------------------------

HAND_RETURNS = pd.Series(
    [0.01, -0.02, 0.03, 0.00, -0.01],
    index=pd.bdate_range("2020-01-01", periods=5),
)


def test_growth_of_one_and_drawdown_formulas():
    growth = portfolios.growth_of_one(HAND_RETURNS)
    expected_growth = np.cumprod(1 + HAND_RETURNS.to_numpy())
    assert np.allclose(growth.to_numpy(), expected_growth)

    dd = portfolios.drawdown_series(growth)
    # High-water mark starts at the initial wealth of 1.0.
    peak = np.maximum(1.0, np.maximum.accumulate(expected_growth))
    expected_dd = expected_growth / peak - 1
    assert np.allclose(dd.to_numpy(), expected_dd)
    assert (dd <= 1e-15).all()


def test_negative_first_return_is_a_drawdown_against_initial_wealth():
    returns = pd.Series([-0.05, 0.02], index=pd.bdate_range("2020-01-01", periods=2))
    dd = portfolios.drawdown_series(portfolios.growth_of_one(returns))
    assert np.isclose(dd.iloc[0], -0.05, atol=1e-15)
    # Still below the starting $1 after the partial recovery: 0.95 * 1.02 = 0.969.
    assert np.isclose(dd.iloc[1], 0.95 * 1.02 - 1.0, atol=1e-15)
    assert dd.iloc[1] < 0


def test_positive_first_return_still_gives_zero_first_day_drawdown():
    returns = pd.Series([0.03, -0.01], index=pd.bdate_range("2020-01-01", periods=2))
    dd = portfolios.drawdown_series(portfolios.growth_of_one(returns))
    assert dd.iloc[0] == 0.0
    assert np.isclose(dd.iloc[1], 1.03 * 0.99 / 1.03 - 1.0, atol=1e-15)


def test_max_drawdown_includes_the_initial_one_dollar_high_water_mark():
    # A fund that only ever falls: the worst drawdown is measured from $1.
    returns = pd.Series([-0.10, -0.05], index=pd.bdate_range("2020-01-01", periods=2))
    expected = 0.90 * 0.95 - 1.0
    assert np.isclose(portfolios.max_drawdown(returns), expected, atol=1e-15)

    # A peak-only high-water mark would have reported the smaller -5% figure.
    growth = portfolios.growth_of_one(returns)
    peak_only = float((growth / growth.cummax() - 1.0).min())
    assert portfolios.max_drawdown(returns) < peak_only


def test_annualised_geometric_return_is_not_the_arithmetic_mean():
    n = len(HAND_RETURNS)
    expected = float(np.prod(1 + HAND_RETURNS.to_numpy())) ** (252 / n) - 1
    got = portfolios.annualised_geometric_return(HAND_RETURNS, 252)
    assert np.isclose(got, expected, atol=1e-15)

    arithmetic = (1 + HAND_RETURNS.mean()) ** 252 - 1
    assert not np.isclose(got, arithmetic, atol=1e-6)


def test_annualised_volatility_uses_sample_stdev_and_sqrt_time():
    expected = float(HAND_RETURNS.std(ddof=1)) * np.sqrt(252)
    assert np.isclose(portfolios.annualised_volatility(HAND_RETURNS, 252), expected, atol=1e-15)


def test_sharpe_ratio_is_the_conventional_arithmetic_mean_definition():
    # sqrt(P) * mean(r - rf_daily) / std(r, ddof=1), rf = 0 so excess = returns.
    expected = (
        np.sqrt(252) * float(HAND_RETURNS.mean()) / float(HAND_RETURNS.std(ddof=1))
    )
    assert np.isclose(portfolios.sharpe_ratio(HAND_RETURNS, 252), expected, atol=1e-15)
    assert portfolios.RISK_FREE_RATE == 0.0
    assert "arithmetic-mean Sharpe" in portfolios.SHARPE_DEFINITION


def test_sharpe_ratio_is_not_built_from_the_annualised_geometric_return():
    geometric_version = (
        portfolios.annualised_geometric_return(HAND_RETURNS, 252)
        / portfolios.annualised_volatility(HAND_RETURNS, 252)
    )
    got = portfolios.sharpe_ratio(HAND_RETURNS, 252)
    assert not np.isclose(got, geometric_version, atol=1e-6)
    # Sharpe tracks the arithmetic mean, so it moves with mean(r) alone: adding
    # a constant to every return shifts it by sqrt(P) * c / std, whereas the
    # geometric ratio would not follow that relation.
    shifted = HAND_RETURNS + 0.001
    expected_shift = np.sqrt(252) * 0.001 / float(HAND_RETURNS.std(ddof=1))
    assert np.isclose(
        portfolios.sharpe_ratio(shifted, 252) - got, expected_shift, atol=1e-12
    )


def test_annual_risk_free_rate_is_converted_to_daily_before_subtraction():
    annual = 0.05
    rf_daily = portfolios.daily_risk_free_rate(annual, 252)
    assert np.isclose((1 + rf_daily) ** 252 - 1, annual, atol=1e-12)
    # Compounded, not annual/252 - the two are close but not equal.
    assert not np.isclose(rf_daily, annual / 252, atol=1e-9)

    expected = (
        np.sqrt(252)
        * float((HAND_RETURNS - rf_daily).mean())
        / float(HAND_RETURNS.std(ddof=1))
    )
    got = portfolios.sharpe_ratio(HAND_RETURNS, 252, annual_risk_free_rate=annual)
    assert np.isclose(got, expected, atol=1e-15)
    assert got < portfolios.sharpe_ratio(HAND_RETURNS, 252)   # a positive rf lowers Sharpe


def test_max_drawdown_matches_a_hand_computed_path():
    # Growth: 1.10, 0.99, 1.0395. Peak is 1.10, trough after the -10% day.
    returns = pd.Series([0.10, -0.10, 0.05], index=pd.bdate_range("2020-01-01", periods=3))
    expected = 0.99 / 1.10 - 1
    assert np.isclose(portfolios.max_drawdown(returns), expected, atol=1e-15)
    assert portfolios.max_drawdown(returns) < 0


def test_annualised_geometric_return_is_unchanged_by_the_corrections():
    n = len(HAND_RETURNS)
    expected = float(np.prod(1 + HAND_RETURNS.to_numpy())) ** (252 / n) - 1
    assert np.isclose(
        portfolios.annualised_geometric_return(HAND_RETURNS, 252), expected, atol=1e-15
    )
    assert portfolios.metrics_from_returns(HAND_RETURNS, 252)["annualised_return"] == pytest.approx(
        expected, abs=1e-15
    )
    assert "geometric" in portfolios.RETURN_DEFINITION


def test_metrics_from_returns_reports_every_headline_statistic():
    metrics = portfolios.metrics_from_returns(HAND_RETURNS, 252)
    assert metrics["n_live_observations"] == 5
    assert np.isclose(
        metrics["final_growth_of_1"], float(np.prod(1 + HAND_RETURNS.to_numpy())), atol=1e-15
    )
    assert np.isclose(
        metrics["annualised_return"],
        portfolios.annualised_geometric_return(HAND_RETURNS, 252), atol=1e-15,
    )


def test_backtest_daily_frame_growth_and_drawdown_agree_with_the_formulas():
    result = run(synthetic_panel())
    r = result.daily["daily_return"]
    assert np.allclose(result.daily["growth_of_1"], portfolios.growth_of_one(r))
    assert np.allclose(
        result.daily["drawdown"], portfolios.drawdown_series(portfolios.growth_of_one(r))
    )


# ---------------------------------------------------------------------------
# Artifact schemas
# ---------------------------------------------------------------------------

def test_artifact_schemas_contain_every_required_field():
    result = run(synthetic_panel(n_days=120))
    metrics = portfolios.performance_metrics(result)

    returns_df = portfolios.fund_returns_frame(result)
    assert list(returns_df.columns) == portfolios.FUND_RETURNS_COLUMNS
    assert len(returns_df) == len(result.daily)
    assert returns_df["fund_name"].nunique() == 1

    weights_df = portfolios.fund_weights_frame(result)
    assert list(weights_df.columns) == portfolios.FUND_WEIGHTS_COLUMNS
    assert "is_eligible" in weights_df.columns
    assert weights_df["is_latest_rebalance"].sum() == 3   # 3 assets at the last rebalance
    assert weights_df.groupby("rebalance_date")["target_weight"].sum().pipe(
        lambda s: np.allclose(s, 1.0)
    )

    metrics_df = portfolios.metrics_frame(metrics)
    assert len(metrics_df) == 1
    for field in [
        "fund_name", "asset_family", "method", "live_start_date", "live_end_date",
        "n_live_observations", "annualised_return", "annualised_volatility",
        "sharpe_ratio", "max_drawdown", "periods_per_year", "estimation_window_days",
        "rebalance_frequency", "transaction_cost_assumption", "average_turnover",
        "max_turnover", "risk_free_rate", "n_rebalances",
    ]:
        assert field in metrics_df.columns
    assert metrics_df["periods_per_year"].iloc[0] == 252


def test_performance_metrics_carry_the_backtest_assumptions():
    result = run(synthetic_panel(n_days=120))
    metrics = portfolios.performance_metrics(result)
    assert metrics["estimation_window_days"] == WINDOW
    assert metrics["rebalance_frequency"] == "monthly"
    assert metrics["risk_free_rate"] == 0.0
    assert "zero transaction costs" in metrics["transaction_cost_assumption"]
    assert metrics["live_start_date"] == result.first_live_date
    assert metrics["live_end_date"] == result.last_live_date
    # Inception's definitional 0.0 is excluded from the turnover statistics.
    assert metrics["n_turnover_rebalances"] == metrics["n_rebalances"] - 1


# ---------------------------------------------------------------------------
# Real combined panel (hosted data)
# ---------------------------------------------------------------------------

def test_real_combined_panel_gives_60_target_weights_per_rebalance():
    from src import foundation

    data = foundation.build_data_foundation()
    result = portfolios.walk_forward_backtest(
        data.combined_returns, portfolios.equal_weight,
        fund_name="Combined Equal Weight", asset_family="Combined", method="Equal Weight",
        window=portfolios.DEFAULT_ESTIMATION_WINDOW,
        periods_per_year=portfolios.COMBINED_PERIODS_PER_YEAR,
    )

    assert data.combined_returns.shape[1] == 60
    counts = result.weights.groupby("rebalance_date")["ticker"].count()
    assert (counts == 60).all()
    assert (result.rebalances["n_eligible_assets"] == 60).all()
    assert np.allclose(result.weights["target_weight"], 1 / 60, atol=1e-15)
    assert result.first_live_date > data.combined_returns.index[
        portfolios.DEFAULT_ESTIMATION_WINDOW - 1
    ]
    # Full-universe emission: with a complete panel every asset is eligible.
    assert result.weights["is_eligible"].all()
    assert data.combined_returns.notna().all().all()


def test_real_combined_panel_runs_all_three_methods_consistently():
    """The three Combined funds on the hosted panel: shared timeline, valid
    weights, converged solvers, and each optimised method beating equal weight
    on its own objective at every rebalance."""
    from src import foundation

    data = foundation.build_data_foundation()
    panel = data.combined_returns
    cap = portfolios.COMBINED_MAX_WEIGHT
    mv_diagnostics = portfolios.SolverDiagnostics()
    rp_diagnostics = portfolios.SolverDiagnostics()

    runs = {}
    for fund_name, method, weight_fn in [
        ("Combined Equal Weight", "Equal Weight", portfolios.equal_weight),
        ("Combined Minimum Variance", "Minimum Variance",
         portfolios.minimum_variance(max_weight=cap, diagnostics=mv_diagnostics)),
        ("Combined Risk Parity", "Risk Parity",
         portfolios.risk_parity(max_weight=cap, diagnostics=rp_diagnostics)),
    ]:
        runs[method] = portfolios.walk_forward_backtest(
            panel, weight_fn, fund_name=fund_name, asset_family="Combined", method=method,
            window=portfolios.DEFAULT_ESTIMATION_WINDOW,
            periods_per_year=portfolios.COMBINED_PERIODS_PER_YEAR,
        )

    equal_weight = runs["Equal Weight"]
    # Shared timeline across all three funds.
    assert {(r.first_live_date, r.last_live_date, len(r.daily)) for r in runs.values()} == {
        (equal_weight.first_live_date, equal_weight.last_live_date, len(equal_weight.daily))
    }
    assert len({tuple(r.rebalances["rebalance_date"]) for r in runs.values()}) == 1

    for result in runs.values():
        assert (result.rebalances["n_eligible_assets"] == 60).all()
        assert result.weights.groupby("rebalance_date")["ticker"].count().eq(60).all()
        sums = result.weights.groupby("rebalance_date")["target_weight"].sum()
        assert np.allclose(sums, 1.0, atol=1e-12)
        assert result.weights["target_weight"].min() >= -portfolios.CONSTRAINT_TOLERANCE
        assert result.weights["target_weight"].max() <= cap + portfolios.CONSTRAINT_TOLERANCE
        assert result.daily["daily_return"].notna().all()   # no held return was missing

    # Every solve converged, moved off its equal-weight start, and won on its
    # own objective at every single rebalance.
    mv = mv_diagnostics.frame(runs["Minimum Variance"])
    rp = rp_diagnostics.frame(runs["Risk Parity"])
    for frame in (mv, rp):
        assert frame["solver_success"].all()
        assert len(frame) == len(equal_weight.rebalances)
        assert (frame["max_constraint_violation"] < portfolios.CONSTRAINT_TOLERANCE).all()
        assert (frame["max_abs_deviation_from_equal_weight"] > 1e-4).all()
    assert (mv["portfolio_variance"] < mv["equal_weight_variance"]).all()
    assert (mv["variance_ratio_vs_equal_weight"] < 1.0).all()
    assert (
        rp["risk_contribution_dispersion"]
        < rp["equal_weight_risk_contribution_dispersion"]
    ).all()

    # Materially different holdings and performance paths.
    for method in ("Minimum Variance", "Risk Parity"):
        gap = (
            runs[method].weights["target_weight"] - equal_weight.weights["target_weight"]
        ).abs()
        assert gap.max() > 0.01
        returns = runs[method].daily["daily_return"]
        assert not np.allclose(returns, equal_weight.daily["daily_return"], atol=1e-8)
        assert abs(
            portfolios.annualised_volatility(returns, 252)
            - portfolios.annualised_volatility(equal_weight.daily["daily_return"], 252)
        ) > 0.01


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
