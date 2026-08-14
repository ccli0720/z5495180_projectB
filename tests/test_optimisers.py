"""Minimum-variance and risk-parity correctness, on deterministic synthetic panels.

Every covariance here is built by construction rather than sampled, so the
expected weights are known analytically:

- `diagonal_covariance_panel` uses mean-zero, mutually orthogonal Hadamard
  columns scaled by target volatilities, giving an exactly diagonal sample
  covariance. Minimum variance then has the closed form w_i proportional to
  1 / variance_i, and risk parity the closed form w_i proportional to
  1 / volatility_i.

One integration test at the end runs all three Combined methods through the
engine on a synthetic panel; the hosted-data checks live in
tests/test_portfolios.py.

    python -m pytest -q tests/test_optimisers.py
"""
import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import portfolios

PPY = portfolios.COMBINED_PERIODS_PER_YEAR


def _hadamard(order: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < order:
        h = np.block([[h, h], [h, -h]])
    return h


def diagonal_covariance_panel(vols, blocks: int = 16) -> pd.DataFrame:
    """Returns whose sample covariance is exactly diagonal with the given vols.

    Hadamard columns 1..n are mean-zero and mutually orthogonal, so every
    off-diagonal covariance is exactly 0 and each asset's variance is set only
    by its own scale.
    """
    vols = np.asarray(vols, dtype=float)
    n = len(vols)
    order = 2 ** int(np.ceil(np.log2(n + 1)))
    design = np.tile(_hadamard(order)[:, 1:n + 1], (blocks, 1))
    values = design * (vols / np.sqrt(PPY))
    dates = pd.bdate_range("2020-01-01", periods=len(design))
    return pd.DataFrame(values, index=dates, columns=[f"A{i}" for i in range(n)])


def random_panel(n_days: int = 400, n_assets: int = 5, seed: int = 11) -> pd.DataFrame:
    """Correlated, unequal-variance returns - the realistic case."""
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.12, 0.60, n_assets)
    common = rng.normal(0, 1, (n_days, 1))
    idio = rng.normal(0, 1, (n_days, n_assets))
    values = (0.5 * common + idio) * vols / np.sqrt(PPY)
    return pd.DataFrame(
        values, index=pd.bdate_range("2020-01-01", periods=n_days),
        columns=[f"A{i}" for i in range(n_assets)],
    )


def _failed_solve(*_args, **_kwargs):
    return types.SimpleNamespace(
        success=False, status=9, message="Iteration limit reached (simulated)",
        x=np.array([np.nan]), fun=np.nan, nit=1000,
    )


def _stalled_solve(objective, _gradient, x0, _max_weight):
    """A solver that claims success while handing back its starting point."""
    return types.SimpleNamespace(
        success=True, status=0, message="Optimization terminated successfully (simulated)",
        x=np.array(x0, dtype=float), fun=float(objective(x0)), nit=1,
    )


# ---------------------------------------------------------------------------
# Covariance preparation
# ---------------------------------------------------------------------------

def test_covariance_is_annualised_symmetric_and_finite():
    panel = random_panel()
    cov = portfolios.prepare_covariance(panel, periods_per_year=PPY)
    matrix = cov.values()

    expected = panel.cov(ddof=1).to_numpy() * PPY
    assert np.allclose(matrix, (expected + expected.T) / 2, atol=1e-15)
    assert np.allclose(matrix, matrix.T, atol=0.0)          # exactly symmetric
    assert np.isfinite(matrix).all()
    assert cov.n_observations == len(panel)
    assert cov.periods_per_year == PPY
    # Annualising lifts variances off the 1e-4 daily scale that stalls solvers.
    assert np.diag(matrix).min() > 1e-3


def test_diagonal_panel_has_the_intended_covariance():
    vols = [0.10, 0.20, 0.40]
    cov = portfolios.prepare_covariance(diagonal_covariance_panel(vols))
    matrix = cov.values()
    off_diagonal = matrix - np.diag(np.diag(matrix))
    assert np.allclose(off_diagonal, 0.0, atol=1e-15)
    assert np.allclose(np.sqrt(np.diag(matrix)), vols, rtol=0.02)


def test_covariance_uses_only_the_window_it_is_given():
    panel = random_panel()
    window = panel.iloc[:100]
    from_window = portfolios.prepare_covariance(window).values()
    from_full = portfolios.prepare_covariance(panel).values()
    assert np.allclose(from_window, window.cov(ddof=1).to_numpy() * PPY, atol=1e-15)
    assert not np.allclose(from_window, from_full, atol=1e-6)


def test_covariance_rejects_missing_values_and_degenerate_windows():
    panel = random_panel()
    with_nan = panel.copy()
    with_nan.iloc[3, 1] = np.nan
    with pytest.raises(ValueError, match="missing returns"):
        portfolios.prepare_covariance(with_nan)
    with pytest.raises(ValueError, match="at least 2 observations"):
        portfolios.prepare_covariance(panel.iloc[:1])


def test_regularisation_is_zero_when_the_covariance_is_well_conditioned():
    cov = portfolios.prepare_covariance(random_panel(n_days=400, n_assets=5))
    assert cov.regularisation_lambda == 0.0
    assert cov.condition_number_after == cov.condition_number_before
    assert np.isfinite(cov.condition_number_before)


def test_singular_covariance_gets_the_minimum_lift_needed():
    # A duplicated asset makes the covariance exactly singular.
    panel = random_panel(n_assets=3)
    panel["A3"] = panel["A0"]
    cov = portfolios.prepare_covariance(panel)

    assert cov.regularisation_lambda > 0.0
    assert cov.condition_number_before == float("inf")
    assert np.isfinite(cov.condition_number_after)
    eigenvalues = np.linalg.eigvalsh(cov.values())
    # Lifted to exactly the documented floor, not further.
    assert eigenvalues[0] == pytest.approx(
        portfolios.MIN_EIGENVALUE_RATIO * eigenvalues[-1], rel=1e-6
    )
    assert cov.regularisation_lambda < 1e-6 * eigenvalues[-1] * 10


# ---------------------------------------------------------------------------
# Minimum variance
# ---------------------------------------------------------------------------

def test_minimum_variance_gives_equal_weights_when_risk_is_identical():
    panel = diagonal_covariance_panel([0.20, 0.20, 0.20])
    weights = portfolios.minimum_variance_weights(panel, max_weight=1.0)
    assert np.allclose(weights, 1 / 3, atol=1e-8)


def test_minimum_variance_favours_lower_volatility_assets():
    vols = [0.10, 0.20, 0.40]
    panel = diagonal_covariance_panel(vols)
    cov = portfolios.prepare_covariance(panel).values()
    weights = portfolios.minimum_variance_weights(panel, max_weight=1.0)

    # Diagonal covariance closed form: w_i proportional to 1 / sigma_i^2.
    inverse_variance = 1.0 / np.diag(cov)
    expected = inverse_variance / inverse_variance.sum()
    assert np.allclose(weights.to_numpy(), expected, atol=1e-6)
    assert weights.iloc[0] > weights.iloc[1] > weights.iloc[2]


def test_minimum_variance_never_exceeds_the_equal_weight_variance():
    panel = random_panel()
    cov = portfolios.prepare_covariance(panel).values()
    weights = portfolios.minimum_variance_weights(panel, max_weight=0.5).to_numpy()
    equal = np.full(len(weights), 1 / len(weights))

    achieved = portfolios.portfolio_variance(weights, cov)
    benchmark = portfolios.portfolio_variance(equal, cov)
    assert achieved <= benchmark + portfolios.MATERIALITY_TOLERANCE
    assert achieved < benchmark                     # strictly better here
    assert not np.allclose(weights, equal, atol=1e-6)


def test_minimum_variance_respects_long_only_sum_and_cap_constraints():
    panel = random_panel(n_assets=5)
    cap = 0.30
    weights = portfolios.minimum_variance_weights(panel, max_weight=cap).to_numpy()

    assert np.isfinite(weights).all()
    assert weights.min() >= -portfolios.CONSTRAINT_TOLERANCE
    assert weights.max() <= cap + portfolios.CONSTRAINT_TOLERANCE
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert weights.max() == pytest.approx(cap, abs=1e-6)   # the cap actually binds here


def test_infeasible_maximum_weight_is_rejected():
    panel = random_panel(n_assets=5)
    with pytest.raises(ValueError, match="infeasible"):
        portfolios.minimum_variance_weights(panel, max_weight=0.10)   # 5 * 0.10 < 1
    with pytest.raises(ValueError, match="infeasible"):
        portfolios.risk_parity_weights(panel, max_weight=0.10)
    with pytest.raises(ValueError, match="positive finite"):
        portfolios.minimum_variance_weights(panel, max_weight=0.0)


def test_minimum_variance_solver_failure_raises_without_falling_back(monkeypatch):
    panel = random_panel()
    monkeypatch.setattr(portfolios, "_solve", _failed_solve)
    with pytest.raises(ValueError, match="minimum variance optimisation failed"):
        portfolios.minimum_variance_weights(panel, max_weight=0.5)


def test_minimum_variance_rejects_a_solver_that_returns_its_equal_weight_start(monkeypatch):
    panel = random_panel()          # unequal variances: equal weight is not optimal
    monkeypatch.setattr(portfolios, "_solve", _stalled_solve)
    with pytest.raises(ValueError, match="initial equal-weight guess unchanged"):
        portfolios.minimum_variance_weights(panel, max_weight=0.5)


def test_returning_equal_weight_is_accepted_when_it_is_genuinely_optimal(monkeypatch):
    panel = diagonal_covariance_panel([0.20, 0.20, 0.20])
    monkeypatch.setattr(portfolios, "_solve", _stalled_solve)
    weights = portfolios.minimum_variance_weights(panel, max_weight=1.0)
    assert np.allclose(weights, 1 / 3, atol=1e-12)


# ---------------------------------------------------------------------------
# Risk parity
# ---------------------------------------------------------------------------

def test_risk_parity_gives_equal_weights_for_equal_uncorrelated_risk():
    panel = diagonal_covariance_panel([0.25, 0.25, 0.25])
    weights = portfolios.risk_parity_weights(panel, max_weight=1.0)
    assert np.allclose(weights, 1 / 3, atol=1e-8)


def test_risk_parity_is_inverse_volatility_for_a_diagonal_covariance():
    vols = [0.10, 0.20, 0.40]
    panel = diagonal_covariance_panel(vols)
    cov = portfolios.prepare_covariance(panel).values()
    weights = portfolios.risk_parity_weights(panel, max_weight=1.0).to_numpy()

    inverse_vol = 1.0 / np.sqrt(np.diag(cov))
    expected = inverse_vol / inverse_vol.sum()
    assert np.allclose(weights, expected, atol=1e-6)


def test_risk_parity_equalises_risk_contribution_shares():
    panel = random_panel()
    cov = portfolios.prepare_covariance(panel).values()
    weights = portfolios.risk_parity_weights(panel, max_weight=0.5).to_numpy()

    shares = portfolios.risk_contribution_shares(weights, cov)
    assert shares.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(shares, 1 / len(weights), atol=1e-6)
    assert portfolios.portfolio_variance(weights, cov) > 0


def test_risk_parity_dispersion_improves_on_equal_weight():
    panel = random_panel()
    cov = portfolios.prepare_covariance(panel).values()
    weights = portfolios.risk_parity_weights(panel, max_weight=0.5).to_numpy()
    equal = np.full(len(weights), 1 / len(weights))

    achieved = portfolios.risk_contribution_dispersion(weights, cov)
    benchmark = portfolios.risk_contribution_dispersion(equal, cov)
    assert achieved < benchmark
    assert benchmark > 1e-3          # equal weight is far from parity on this panel


def test_risk_parity_respects_long_only_sum_and_cap_constraints():
    panel = random_panel(n_assets=5)
    cap = 0.25
    weights = portfolios.risk_parity_weights(panel, max_weight=cap).to_numpy()

    assert np.isfinite(weights).all()
    assert weights.min() >= -portfolios.CONSTRAINT_TOLERANCE
    assert weights.max() <= cap + portfolios.CONSTRAINT_TOLERANCE
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)


def test_risk_parity_solver_failure_raises_without_falling_back(monkeypatch):
    panel = random_panel()
    monkeypatch.setattr(portfolios, "_solve", _failed_solve)
    with pytest.raises(ValueError, match="risk parity optimisation failed"):
        portfolios.risk_parity_weights(panel, max_weight=0.5)


def test_risk_parity_rejects_a_solver_that_returns_its_equal_weight_start(monkeypatch):
    panel = random_panel()
    monkeypatch.setattr(portfolios, "_solve", _stalled_solve)
    with pytest.raises(ValueError, match="initial equal-weight guess unchanged"):
        portfolios.risk_parity_weights(panel, max_weight=0.5)


def test_risk_parity_analytic_gradient_matches_a_numerical_gradient():
    panel = random_panel(n_assets=5)
    cov = portfolios.prepare_covariance(panel).values()
    n = cov.shape[0]
    target = 1.0 / n

    def objective(w):
        shares = portfolios.risk_contribution_shares(w, cov)
        return float(np.sum((n * shares - 1.0) ** 2))

    def gradient(w):
        m = cov @ w
        variance = float(w @ m)
        shares = w * m / variance
        d = shares - target
        return (n ** 2) * (2.0 / variance) * (
            d * m + cov @ (d * w) - 2.0 * m * float(d @ shares)
        )

    w = np.array([0.30, 0.10, 0.25, 0.20, 0.15])
    numerical = approx_fprime(w, objective, 1e-8)
    analytic = gradient(w)
    assert np.allclose(numerical, analytic, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# No look-ahead and engine integration
# ---------------------------------------------------------------------------

INTEGRATION_WINDOW = 30


def integration_panel(n_days: int = 200, seed: int = 3) -> pd.DataFrame:
    return random_panel(n_days=n_days, n_assets=4, seed=seed)


def run_all_three(panel: pd.DataFrame, cap: float = 0.5):
    """The three Combined methods through the one engine, same window and dates."""
    specs = [
        ("Combined Equal Weight", "Equal Weight", portfolios.equal_weight, None),
    ]
    for name, method, factory in [
        ("Combined Minimum Variance", "Minimum Variance", portfolios.minimum_variance),
        ("Combined Risk Parity", "Risk Parity", portfolios.risk_parity),
    ]:
        diagnostics = portfolios.SolverDiagnostics()
        specs.append((name, method, factory(max_weight=cap, diagnostics=diagnostics),
                      diagnostics))

    runs = []
    for fund_name, method, weight_fn, diagnostics in specs:
        result = portfolios.walk_forward_backtest(
            panel, weight_fn, fund_name=fund_name, asset_family="Combined",
            method=method, window=INTEGRATION_WINDOW, periods_per_year=PPY,
        )
        runs.append((result, diagnostics))
    return runs


def test_optimisers_only_ever_see_the_historical_window():
    panel = integration_panel()
    seen = []

    def spying_minimum_variance(window_returns):
        seen.append((window_returns.index.min(), window_returns.index.max()))
        return portfolios.minimum_variance_weights(window_returns, max_weight=0.5)

    result = portfolios.walk_forward_backtest(
        panel, spying_minimum_variance, fund_name="F", asset_family="Combined",
        method="Minimum Variance", window=INTEGRATION_WINDOW, periods_per_year=PPY,
    )
    assert len(seen) == len(result.rebalances)
    for (start, end), (_, row) in zip(seen, result.rebalances.iterrows(), strict=True):
        assert end < row["rebalance_date"]
        assert start == row["window_start"] and end == row["window_end"]


@pytest.mark.parametrize("method", ["Minimum Variance", "Risk Parity"])
def test_future_returns_cannot_change_earlier_optimised_weights(method):
    panel = integration_panel()
    factory = (portfolios.minimum_variance if method == "Minimum Variance"
               else portfolios.risk_parity)

    def run(p):
        return portfolios.walk_forward_backtest(
            p, factory(max_weight=0.5), fund_name="F", asset_family="Combined",
            method=method, window=INTEGRATION_WINDOW, periods_per_year=PPY,
        )

    base = run(panel)
    tampered = panel.copy()
    tampered.iloc[-1] = tampered.iloc[-1] + 5.0
    after = run(tampered)

    pd.testing.assert_frame_equal(base.weights, after.weights)
    pd.testing.assert_series_equal(
        base.daily["daily_return"].iloc[:-1], after.daily["daily_return"].iloc[:-1]
    )


def test_all_three_methods_share_one_live_period_and_rebalance_schedule():
    panel = integration_panel()
    runs = run_all_three(panel)

    live = {(r.first_live_date, r.last_live_date, len(r.daily)) for r, _ in runs}
    schedules = {tuple(r.rebalances["rebalance_date"]) for r, _ in runs}
    assert len(live) == 1
    assert len(schedules) == 1
    assert len({tuple(r.weights["ticker"]) for r, _ in runs}) == 1


def test_optimised_methods_are_not_silently_equal_weight():
    panel = integration_panel()
    runs = run_all_three(panel)
    equal_weight = runs[0][0]

    for result, diagnostics in runs[1:]:
        gap = (result.weights["target_weight"] - equal_weight.weights["target_weight"]).abs()
        assert gap.max() > 1e-3
        assert not np.allclose(result.daily["daily_return"], equal_weight.daily["daily_return"])
        frame = diagnostics.frame(result)
        assert (frame["max_abs_deviation_from_equal_weight"] > 1e-3).all()
        assert frame["solver_success"].all()


def test_optimised_weights_change_as_the_historical_covariance_changes():
    # Two regimes: A0 is the calm asset first, then becomes the volatile one.
    calm = random_panel(n_days=140, n_assets=4, seed=5)
    flipped = calm.iloc[:, ::-1]
    flipped.columns = calm.columns
    panel = pd.concat([calm, flipped.set_index(
        pd.bdate_range(calm.index[-1] + pd.Timedelta(days=1), periods=len(flipped))
    )])

    result = portfolios.walk_forward_backtest(
        panel, portfolios.minimum_variance(max_weight=0.6), fund_name="F",
        asset_family="Combined", method="Minimum Variance",
        window=INTEGRATION_WINDOW, periods_per_year=PPY,
    )
    per_rebalance = result.weights.pivot(
        index="rebalance_date", columns="ticker", values="target_weight"
    )
    assert per_rebalance.nunique().gt(1).all()          # every asset's weight moves
    assert (per_rebalance.iloc[0] - per_rebalance.iloc[-1]).abs().max() > 0.05


def test_artifact_frames_stay_append_safe_across_three_funds():
    panel = integration_panel()
    runs = run_all_three(panel)

    returns = pd.concat([portfolios.fund_returns_frame(r) for r, _ in runs], ignore_index=True)
    weights = pd.concat([portfolios.fund_weights_frame(r) for r, _ in runs], ignore_index=True)
    metrics = pd.concat(
        [portfolios.metrics_frame(portfolios.performance_metrics(r)) for r, _ in runs],
        ignore_index=True,
    )
    diagnostics = pd.concat(
        [d.frame(r) for r, d in runs if d is not None], ignore_index=True
    )

    assert list(returns.columns) == portfolios.FUND_RETURNS_COLUMNS
    assert list(weights.columns) == portfolios.FUND_WEIGHTS_COLUMNS
    assert list(diagnostics.columns) == portfolios.OPTIMISER_DIAGNOSTICS_COLUMNS
    assert len(metrics) == 3
    assert returns["fund_name"].nunique() == weights["fund_name"].nunique() == 3
    assert len(returns) == 3 * len(runs[0][0].daily)
    assert len(weights) == 3 * len(runs[0][0].weights)
    # Diagnostics: one row per optimised method per rebalance, no matrices.
    assert len(diagnostics) == 2 * len(runs[0][0].rebalances)
    assert diagnostics.groupby("method")["rebalance_date"].nunique().eq(
        len(runs[0][0].rebalances)
    ).all()
    assert diagnostics["rebalance_date"].notna().all()
    # Diagnostics stay scalar - no covariance matrix ever reaches a CSV cell.
    holds_a_container = diagnostics.map(
        lambda v: isinstance(v, list | tuple | np.ndarray | pd.Series | pd.DataFrame)
    )
    assert not holds_a_container.to_numpy().any()


def test_reusing_a_diagnostics_collector_across_backtests_fails_loudly():
    panel = integration_panel()
    diagnostics = portfolios.SolverDiagnostics()
    weight_fn = portfolios.minimum_variance(max_weight=0.5, diagnostics=diagnostics)
    kwargs = {"fund_name": "F", "asset_family": "Combined", "method": "Minimum Variance",
              "window": INTEGRATION_WINDOW, "periods_per_year": PPY}

    first = portfolios.walk_forward_backtest(panel, weight_fn, **kwargs)
    assert len(diagnostics.frame(first)) == len(first.rebalances)

    portfolios.walk_forward_backtest(panel, weight_fn, **kwargs)   # duplicates the records
    with pytest.raises(Exception, match=r"one-to-one|one_to_one|unique"):
        diagnostics.frame(first)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
