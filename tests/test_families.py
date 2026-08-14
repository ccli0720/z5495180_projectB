"""Multi-family invariants: Combined and Equity on 252, Crypto on 365.

The synthetic tests use a business-day panel for the equity-calendar families
and a 7-day calendar panel for crypto, with short windows so the timeline is
readable. One hosted-data test at the end runs all nine funds.

    python -m pytest -q tests/test_families.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import portfolios

TRADING_WINDOW = 30      # stands in for 252 on the equity calendar
CALENDAR_WINDOW = 40     # stands in for 365 on the 7-day crypto calendar


def _panel(index: pd.DatetimeIndex, n_assets: int, seed: int) -> pd.DataFrame:
    """Correlated, unequal-variance returns on whichever calendar is passed in."""
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.15, 0.90, n_assets)
    common = rng.normal(0, 1, (len(index), 1))
    idio = rng.normal(0, 1, (len(index), n_assets))
    values = (0.6 * common + idio) * vols / np.sqrt(252)
    return pd.DataFrame(values, index=index, columns=[f"A{i}" for i in range(n_assets)])


def trading_calendar_panel(n_days: int = 200, n_assets: int = 6, seed: int = 21):
    return _panel(pd.bdate_range("2020-01-01", periods=n_days), n_assets, seed)


def crypto_calendar_panel(n_days: int = 260, n_assets: int = 4, seed: int = 22):
    return _panel(pd.date_range("2020-01-01", periods=n_days, freq="D"), n_assets, seed)


def family_cases() -> list[dict]:
    """Synthetic stand-ins for the three real families."""
    return [
        {
            "asset_family": "Combined",
            "panel": trading_calendar_panel(n_assets=6, seed=21),
            "window": TRADING_WINDOW,
            "periods_per_year": portfolios.COMBINED_PERIODS_PER_YEAR,
            "max_weight": portfolios.COMBINED_MAX_WEIGHT * 6,   # non-forcing cap
        },
        {
            "asset_family": "Equity",
            "panel": trading_calendar_panel(n_assets=5, seed=23),
            "window": TRADING_WINDOW,
            "periods_per_year": portfolios.EQUITY_PERIODS_PER_YEAR,
            "max_weight": 0.50,
        },
        {
            "asset_family": "Crypto",
            "panel": crypto_calendar_panel(n_assets=4, seed=22),
            "window": CALENDAR_WINDOW,
            "periods_per_year": portfolios.CRYPTO_PERIODS_PER_YEAR,
            "max_weight": portfolios.CRYPTO_MAX_WEIGHT * 2,
        },
    ]


def run_family(case: dict) -> list[dict]:
    """All three methods for one family, exactly as scripts/run_part_b.py does it."""
    runs = []
    for method, factory in [
        ("Equal Weight", None),
        ("Minimum Variance", portfolios.minimum_variance),
        ("Risk Parity", portfolios.risk_parity),
    ]:
        diagnostics = None if factory is None else portfolios.SolverDiagnostics()
        weight_fn = (
            portfolios.equal_weight if factory is None
            else factory(max_weight=case["max_weight"],
                         periods_per_year=case["periods_per_year"],
                         diagnostics=diagnostics)
        )
        result = portfolios.walk_forward_backtest(
            case["panel"], weight_fn,
            fund_name=f"{case['asset_family']} {method}",
            asset_family=case["asset_family"], method=method,
            window=case["window"], periods_per_year=case["periods_per_year"],
        )
        runs.append({"method": method, "result": result, "diagnostics": diagnostics})
    return runs


# ---------------------------------------------------------------------------
# Real family constants
# ---------------------------------------------------------------------------

def test_family_constants_pair_each_calendar_with_its_annualisation():
    assert portfolios.COMBINED_PERIODS_PER_YEAR == 252
    assert portfolios.EQUITY_PERIODS_PER_YEAR == 252
    assert portfolios.EQUITY_ESTIMATION_WINDOW == 252
    assert portfolios.CRYPTO_PERIODS_PER_YEAR == 365
    assert portfolios.CRYPTO_ESTIMATION_WINDOW == 365
    # Caps: 0.10 for the wide families, 0.25 for the 10-coin crypto family.
    assert portfolios.COMBINED_MAX_WEIGHT == portfolios.EQUITY_MAX_WEIGHT == 0.10
    assert portfolios.CRYPTO_MAX_WEIGHT == 0.25


def test_a_ten_asset_cap_of_one_tenth_would_force_equal_weight():
    # Why the crypto cap cannot be 0.10: 10 * 0.10 == 1 leaves 1/N as the only
    # feasible fully invested long-only portfolio.
    assert portfolios.cap_forces_equal_weight(10, 0.10)
    assert not portfolios.cap_forces_equal_weight(10, portfolios.CRYPTO_MAX_WEIGHT)
    assert not portfolios.cap_forces_equal_weight(60, portfolios.COMBINED_MAX_WEIGHT)
    assert not portfolios.cap_forces_equal_weight(50, portfolios.EQUITY_MAX_WEIGHT)


def test_an_equality_forcing_cap_returns_equal_weight_without_a_stalled_solver_error():
    panel = crypto_calendar_panel(n_days=200, n_assets=10, seed=7)
    for weights in (
        portfolios.minimum_variance_weights(panel, max_weight=0.10, periods_per_year=365),
        portfolios.risk_parity_weights(panel, max_weight=0.10, periods_per_year=365),
    ):
        assert np.allclose(weights, 0.10, atol=1e-8)

    # With the real 0.25 cap the same optimisers move away from equal weight.
    for weights in (
        portfolios.minimum_variance_weights(
            panel, max_weight=portfolios.CRYPTO_MAX_WEIGHT, periods_per_year=365),
        portfolios.risk_parity_weights(
            panel, max_weight=portfolios.CRYPTO_MAX_WEIGHT, periods_per_year=365),
    ):
        assert not np.allclose(weights, 0.10, atol=1e-3)
        assert weights.max() <= portfolios.CRYPTO_MAX_WEIGHT + portfolios.CONSTRAINT_TOLERANCE
        assert weights.sum() == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Windows, annualisation, and calendars
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", family_cases(), ids=lambda c: c["asset_family"])
def test_each_family_carries_its_own_window_and_annualisation(case):
    for run in run_family(case):
        result = run["result"]
        metrics = portfolios.performance_metrics(result)
        assert result.estimation_window == case["window"]
        assert result.periods_per_year == case["periods_per_year"]
        assert metrics["estimation_window_days"] == case["window"]
        assert metrics["periods_per_year"] == case["periods_per_year"]
        assert metrics["asset_family"] == case["asset_family"]
        assert (result.rebalances["n_window_observations"] == case["window"]).all()
        if run["diagnostics"] is not None:
            frame = run["diagnostics"].frame(result)
            assert (frame["periods_per_year"] == case["periods_per_year"]).all()
            assert (frame["n_window_observations"] == case["window"]).all()


def test_annualisation_uses_the_family_factor_not_a_shared_constant():
    returns = pd.Series(
        [0.001] * 400, index=pd.date_range("2020-01-01", periods=400, freq="D")
    )
    equity = portfolios.annualised_volatility(returns, portfolios.EQUITY_PERIODS_PER_YEAR)
    crypto = portfolios.annualised_volatility(returns, portfolios.CRYPTO_PERIODS_PER_YEAR)
    equity_return = portfolios.annualised_geometric_return(returns, 252)
    crypto_return = portfolios.annualised_geometric_return(returns, 365)

    # 365 compounds more periods into a year than 252 does.
    assert crypto_return > equity_return
    assert np.isclose(crypto_return, 1.001 ** 365 - 1, atol=1e-12)
    assert np.isclose(equity_return, 1.001 ** 252 - 1, atol=1e-12)
    # A constant series has no volatility either way (float noise aside).
    assert equity == pytest.approx(0.0, abs=1e-15)
    assert crypto == pytest.approx(0.0, abs=1e-15)
    scaled = portfolios.annualised_volatility(
        pd.Series([0.01, -0.01] * 200), 365
    ) / portfolios.annualised_volatility(pd.Series([0.01, -0.01] * 200), 252)
    assert np.isclose(scaled, np.sqrt(365 / 252), atol=1e-12)


def test_crypto_live_returns_include_weekends():
    case = next(c for c in family_cases() if c["asset_family"] == "Crypto")
    for run in run_family(case):
        live = run["result"].daily.index
        weekdays = {d.weekday() for d in live}
        assert {5, 6}.issubset(weekdays)                      # Saturdays and Sundays
        assert sum(d.weekday() >= 5 for d in live) > 0.2 * len(live)
        # Consecutive live dates are one calendar day apart across a weekend.
        gaps = pd.Series(live).diff().dropna().dt.days
        assert set(gaps.unique()) == {1}


def test_equity_calendar_families_have_no_weekend_live_dates():
    for case in family_cases():
        if case["asset_family"] == "Crypto":
            continue
        live = run_family(case)[0]["result"].daily.index
        assert all(d.weekday() < 5 for d in live)


def test_crypto_rebalance_dates_are_the_first_calendar_day_of_each_month():
    case = next(c for c in family_cases() if c["asset_family"] == "Crypto")
    result = run_family(case)[1]["result"]
    dates = result.rebalances["rebalance_date"]
    assert (dates.dt.day == 1).all()
    assert dates.dt.to_period("M").is_unique


def test_equity_calendar_rebalance_dates_are_the_first_trading_day_of_each_month():
    case = next(c for c in family_cases() if c["asset_family"] == "Equity")
    panel = case["panel"]
    result = run_family(case)[1]["result"]
    dates = result.rebalances["rebalance_date"]

    first_trading_days = (
        pd.Series(panel.index, index=panel.index).groupby(panel.index.to_period("M")).min()
    )
    expected = [d for d in first_trading_days
                if panel.index.get_loc(d) >= case["window"]]
    assert list(dates) == expected
    assert all(d.weekday() < 5 for d in dates)
    assert dates.dt.to_period("M").is_unique


# ---------------------------------------------------------------------------
# Like-for-like within a family, and no look-ahead in any family
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", family_cases(), ids=lambda c: c["asset_family"])
def test_all_three_methods_in_a_family_share_live_and_rebalance_dates(case):
    runs = run_family(case)
    live = {(r["result"].first_live_date, r["result"].last_live_date, len(r["result"].daily))
            for r in runs}
    schedules = {tuple(r["result"].rebalances["rebalance_date"]) for r in runs}
    assert len(live) == 1
    assert len(schedules) == 1


@pytest.mark.parametrize("case", family_cases(), ids=lambda c: c["asset_family"])
def test_no_family_lets_its_live_date_into_the_estimation_window(case):
    panel = case["panel"]
    for run in run_family(case):
        for _, row in run["result"].rebalances.iterrows():
            pos = panel.index.get_loc(row["rebalance_date"])
            assert row["window_end"] < row["rebalance_date"]
            assert row["window_end"] == panel.index[pos - 1]
            assert row["window_start"] == panel.index[pos - case["window"]]


@pytest.mark.parametrize("case", family_cases(), ids=lambda c: c["asset_family"])
def test_future_returns_never_change_earlier_weights_in_any_family(case):
    base = run_family(case)

    tampered_case = dict(case)
    tampered_case["panel"] = case["panel"].copy()
    tampered_case["panel"].iloc[-1] = tampered_case["panel"].iloc[-1] + 4.0
    after = run_family(tampered_case)

    for before_run, after_run in zip(base, after, strict=True):
        pd.testing.assert_frame_equal(before_run["result"].weights, after_run["result"].weights)
        pd.testing.assert_series_equal(
            before_run["result"].daily["daily_return"].iloc[:-1],
            after_run["result"].daily["daily_return"].iloc[:-1],
        )


@pytest.mark.parametrize("case", family_cases(), ids=lambda c: c["asset_family"])
def test_family_cap_is_respected_and_optimised_methods_move_off_equal_weight(case):
    runs = run_family(case)
    baseline = runs[0]["result"]
    n_assets = case["panel"].shape[1]

    assert np.allclose(baseline.weights["target_weight"], 1 / n_assets, atol=1e-12)
    for run in runs[1:]:
        weights = run["result"].weights["target_weight"]
        assert weights.min() >= -portfolios.CONSTRAINT_TOLERANCE
        assert weights.max() <= case["max_weight"] + portfolios.CONSTRAINT_TOLERANCE
        sums = run["result"].weights.groupby("rebalance_date")["target_weight"].sum()
        assert np.allclose(sums, 1.0, atol=1e-12)
        assert (weights - 1 / n_assets).abs().max() > 1e-3
        assert run["diagnostics"].frame(run["result"])["solver_success"].all()


# ---------------------------------------------------------------------------
# Nine funds: artifact frames
# ---------------------------------------------------------------------------

def test_nine_funds_produce_append_safe_frames_with_unique_labels():
    all_runs = [run for case in family_cases() for run in run_family(case)]
    assert len(all_runs) == 9

    returns = pd.concat(
        [portfolios.fund_returns_frame(r["result"]) for r in all_runs], ignore_index=True)
    weights = pd.concat(
        [portfolios.fund_weights_frame(r["result"]) for r in all_runs], ignore_index=True)
    metrics = pd.concat(
        [portfolios.metrics_frame(portfolios.performance_metrics(r["result"]))
         for r in all_runs], ignore_index=True)
    diagnostics = pd.concat(
        [r["diagnostics"].frame(r["result"]) for r in all_runs
         if r["diagnostics"] is not None], ignore_index=True)

    assert list(returns.columns) == portfolios.FUND_RETURNS_COLUMNS
    assert list(weights.columns) == portfolios.FUND_WEIGHTS_COLUMNS
    assert list(diagnostics.columns) == portfolios.OPTIMISER_DIAGNOSTICS_COLUMNS

    # Nine distinct funds, three families, three methods, no name collisions.
    assert len(metrics) == 9
    assert metrics["fund_name"].nunique() == 9
    assert set(metrics["asset_family"]) == {"Combined", "Equity", "Crypto"}
    assert set(metrics["method"]) == {"Equal Weight", "Minimum Variance", "Risk Parity"}
    assert metrics.groupby("asset_family")["method"].nunique().eq(3).all()
    for _, row in metrics.iterrows():
        assert row["fund_name"] == f"{row['asset_family']} {row['method']}"

    # Row counts derived from the runs, not assumed.
    assert len(returns) == sum(len(r["result"].daily) for r in all_runs)
    assert len(weights) == sum(len(r["result"].weights) for r in all_runs)
    assert len(diagnostics) == sum(
        len(r["result"].rebalances) for r in all_runs if r["diagnostics"] is not None)
    assert returns["fund_name"].nunique() == weights["fund_name"].nunique() == 9
    # Each family keeps its own periods-per-year in the metrics table.
    ppy = metrics.set_index("asset_family")["periods_per_year"]
    assert ppy.loc["Crypto"].unique().tolist() == [365]
    assert set(ppy.loc[["Combined", "Equity"]].unique()) == {252}


# ---------------------------------------------------------------------------
# Hosted data: all nine funds
# ---------------------------------------------------------------------------

def test_real_data_nine_funds_across_three_families():
    from src import foundation

    data = foundation.build_data_foundation()
    families = [
        ("Combined", data.combined_returns, 60, 252, 252, portfolios.COMBINED_MAX_WEIGHT),
        ("Equity", data.equity_returns_wide, 50, 252, 252, portfolios.EQUITY_MAX_WEIGHT),
        ("Crypto", data.crypto_returns_wide, 10, 365, 365, portfolios.CRYPTO_MAX_WEIGHT),
    ]
    live_periods = {}

    for family, panel, n_assets, window, ppy, cap in families:
        assert panel.shape[1] == n_assets
        runs = run_family({
            "asset_family": family, "panel": panel, "window": window,
            "periods_per_year": ppy, "max_weight": cap,
        })
        baseline = runs[0]["result"]
        live_periods[family] = (baseline.first_live_date, baseline.last_live_date,
                                len(baseline.daily))

        # Shared timeline inside the family.
        assert {(r["result"].first_live_date, r["result"].last_live_date,
                 len(r["result"].daily)) for r in runs} == {live_periods[family]}
        assert len({tuple(r["result"].rebalances["rebalance_date"]) for r in runs}) == 1

        for run in runs:
            result = run["result"]
            assert result.periods_per_year == ppy
            assert result.estimation_window == window
            assert (result.rebalances["n_eligible_assets"] == n_assets).all()
            assert result.weights.groupby("rebalance_date")["ticker"].count().eq(n_assets).all()
            assert result.daily["daily_return"].notna().all()   # no held return missing
            weights = result.weights["target_weight"]
            assert np.isfinite(weights).all()
            assert weights.min() >= -portfolios.CONSTRAINT_TOLERANCE
            assert weights.max() <= cap + portfolios.CONSTRAINT_TOLERANCE
            sums = result.weights.groupby("rebalance_date")["target_weight"].sum()
            assert np.allclose(sums, 1.0, atol=1e-12)

            if run["diagnostics"] is None:
                assert np.allclose(weights, 1 / n_assets, atol=1e-12)
                continue

            frame = run["diagnostics"].frame(result)
            assert frame["solver_success"].all()
            assert (frame["periods_per_year"] == ppy).all()
            assert (frame["max_weight_bound"] == cap).all()
            assert (frame["max_constraint_violation"] < portfolios.CONSTRAINT_TOLERANCE).all()
            # Materially different from this family's equal-weight baseline.
            gap = (weights.to_numpy()
                   - baseline.weights["target_weight"].to_numpy())
            assert np.abs(gap).max() > 0.01
            if run["method"] == "Minimum Variance":
                assert (frame["portfolio_variance"] < frame["equal_weight_variance"]).all()
            else:
                assert (frame["risk_contribution_dispersion"]
                        < frame["equal_weight_risk_contribution_dispersion"]).all()

    # Crypto keeps its own calendar: weekends live, and a longer 365-day sample.
    crypto_live = run_family({
        "asset_family": "Crypto", "panel": data.crypto_returns_wide, "window": 365,
        "periods_per_year": 365, "max_weight": portfolios.CRYPTO_MAX_WEIGHT,
    })[0]["result"].daily.index
    assert {5, 6}.issubset({d.weekday() for d in crypto_live})
    assert sum(d.weekday() >= 5 for d in crypto_live) > 300
    assert live_periods["Combined"] == live_periods["Equity"]
    assert live_periods["Crypto"] != live_periods["Combined"]
    assert live_periods["Crypto"][2] > live_periods["Combined"][2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
