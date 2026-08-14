"""Maximum Sharpe correctness, on deterministic synthetic panels.

The covariances here are built by construction rather than sampled, so the
answer is known analytically. `drifted_diagonal_panel` starts from mean-zero
orthogonal Hadamard columns - giving an exactly diagonal sample covariance -
and then adds a constant to each column. Adding a constant shifts a column's
mean without touching any covariance, so both mu and Sigma are known exactly.

With a diagonal Sigma, all-positive mu, and a cap that does not bind, the
long-only tangency portfolio has the closed form

    w_i  proportional to  mu_i / sigma_i**2

which is what `test_matches_the_closed_form_tangency_portfolio` pins.

This method is NOT part of the published fund pipeline: nothing in
`scripts/run_part_b.py` builds a Maximum Sharpe fund yet, and
`test_maximum_sharpe_is_not_in_the_published_pipeline` keeps it that way.

    python -m pytest -q tests/test_max_sharpe.py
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


def drifted_diagonal_panel(vols, annual_means, blocks: int = 16) -> pd.DataFrame:
    """Exactly diagonal sample covariance with exactly the requested means."""
    vols = np.asarray(vols, dtype=float)
    means = np.asarray(annual_means, dtype=float)
    n = len(vols)
    order = 2 ** int(np.ceil(np.log2(n + 1)))
    design = np.tile(_hadamard(order)[:, 1:n + 1], (blocks, 1))
    values = design * (vols / np.sqrt(PPY)) + (means / PPY)
    dates = pd.bdate_range("2020-01-01", periods=len(design))
    return pd.DataFrame(values, index=dates, columns=[f"A{i}" for i in range(n)])


def random_panel(n_days: int = 400, n_assets: int = 6, seed: int = 11,
                 drift: float = 0.0006) -> pd.DataFrame:
    """Correlated, unequal-variance, positive-drift returns - the realistic case."""
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.12, 0.60, n_assets)
    factor = rng.normal(size=n_days)
    idio = rng.normal(size=(n_days, n_assets))
    values = (0.6 * factor[:, None] + 0.8 * idio) * (vols / np.sqrt(PPY))
    values += drift * np.linspace(0.5, 1.5, n_assets)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(values, index=dates, columns=[f"A{i}" for i in range(n_assets)])


def _inputs(panel: pd.DataFrame):
    cov = portfolios.prepare_covariance(panel, periods_per_year=PPY)
    mu = portfolios.annualised_expected_returns(panel, PPY)
    return mu, cov.values()


# ---------------------------------------------------------------------------
# 1. The analytic gradient
# ---------------------------------------------------------------------------

def test_analytic_gradient_matches_finite_differences():
    panel = random_panel()
    mu, matrix = _inputs(panel)
    rng = np.random.default_rng(3)
    for _ in range(6):
        w = rng.dirichlet(np.ones(panel.shape[1]))
        analytic = portfolios._negative_sharpe_gradient(w, mu, matrix)
        numeric = approx_fprime(
            w, lambda x: portfolios._negative_sharpe(x, mu, matrix), 1e-7
        )
        assert np.allclose(analytic, numeric, rtol=0.0, atol=2e-5)


def test_gradient_is_zero_length_safe_on_degenerate_variance():
    """A non-positive variance must not produce a non-finite gradient."""
    mu = np.array([0.1, 0.2])
    zero = np.zeros((2, 2))
    grad = portfolios._negative_sharpe_gradient(np.array([0.5, 0.5]), mu, zero)
    assert np.isfinite(grad).all()
    assert portfolios._negative_sharpe(np.array([0.5, 0.5]), mu, zero) == np.inf


# ---------------------------------------------------------------------------
# 2. Known answers
# ---------------------------------------------------------------------------

def test_matches_the_closed_form_tangency_portfolio():
    """Diagonal Sigma, positive mu, cap slack: w_i proportional to mu_i / var_i."""
    vols = np.array([0.10, 0.20, 0.40])
    means = np.array([0.08, 0.10, 0.12])
    panel = drifted_diagonal_panel(vols, means)
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.95, periods_per_year=PPY)

    expected = means / vols ** 2
    expected = expected / expected.sum()
    assert np.allclose(weights.to_numpy(), expected, rtol=0.0, atol=1e-6)


def test_prefers_the_clearly_better_asset():
    """Same volatility everywhere, one asset with a much higher mean."""
    vols = np.full(4, 0.20)
    means = np.array([0.02, 0.02, 0.02, 0.30])
    panel = drifted_diagonal_panel(vols, means)
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.50, periods_per_year=PPY)

    assert weights.idxmax() == "A3"
    assert weights["A3"] == pytest.approx(0.50, abs=1e-6)     # pinned at the cap
    assert weights["A3"] > weights.drop("A3").max()


def test_beats_equal_weight_on_the_estimate_it_optimised():
    panel = random_panel()
    mu, matrix = _inputs(panel)
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY)
    x0 = np.full(panel.shape[1], 1.0 / panel.shape[1])

    achieved = portfolios.ex_ante_sharpe(weights.to_numpy(), mu, matrix)
    benchmark = portfolios.ex_ante_sharpe(x0, mu, matrix)
    assert achieved >= benchmark - portfolios.MATERIALITY_TOLERANCE
    assert achieved > benchmark          # strictly better on this panel


# ---------------------------------------------------------------------------
# 3. Constraints
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cap", [0.20, 0.35, 0.60, 1.0])
def test_weights_satisfy_every_constraint(cap):
    panel = random_panel()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=cap, periods_per_year=PPY)
    values = weights.to_numpy()

    assert np.isfinite(values).all()
    assert values.min() >= -portfolios.CONSTRAINT_TOLERANCE
    assert values.max() <= cap + portfolios.CONSTRAINT_TOLERANCE
    assert values.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)
    assert list(weights.index) == list(panel.columns)

    _, matrix = _inputs(panel)
    assert portfolios.portfolio_variance(values, matrix) > 0.0


def test_infeasible_cap_is_rejected():
    panel = random_panel(n_assets=6)
    with pytest.raises(ValueError, match="infeasible"):
        portfolios.maximum_sharpe_weights(panel, max_weight=0.10, periods_per_year=PPY)
    with pytest.raises(ValueError, match="positive finite"):
        portfolios.maximum_sharpe_weights(panel, max_weight=0.0, periods_per_year=PPY)


def test_a_cap_that_forces_equal_weight_is_honoured():
    panel = random_panel(n_assets=5)
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.20, periods_per_year=PPY)
    assert np.allclose(weights.to_numpy(), 0.20, rtol=0.0, atol=1e-8)


# ---------------------------------------------------------------------------
# 4. Determinism and the timeline
# ---------------------------------------------------------------------------

def test_repeated_calls_are_bit_identical():
    panel = random_panel()
    first = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY)
    for _ in range(4):
        again = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY)
        assert np.array_equal(first.to_numpy(), again.to_numpy())


def test_column_order_does_not_change_the_portfolio():
    """A deterministic method must not depend on how the panel was assembled."""
    panel = random_panel()
    shuffled = panel[list(reversed(panel.columns))]
    a = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY)
    b = portfolios.maximum_sharpe_weights(shuffled, max_weight=0.40, periods_per_year=PPY)
    assert np.allclose(a.sort_index().to_numpy(), b.sort_index().to_numpy(),
                       rtol=0.0, atol=1e-8)


def test_future_returns_cannot_change_earlier_weights():
    """The defining property: only the supplied window may matter."""
    panel = random_panel(n_days=500)
    window = panel.iloc[:300]
    before = portfolios.maximum_sharpe_weights(window, max_weight=0.40, periods_per_year=PPY)

    tampered = panel.copy()
    tampered.iloc[300:] *= 5.0            # violent, entirely in the future
    after = portfolios.maximum_sharpe_weights(
        tampered.iloc[:300], max_weight=0.40, periods_per_year=PPY
    )
    assert np.array_equal(before.to_numpy(), after.to_numpy())


def test_return_oriented_start_is_feasible_and_deterministic():
    mu = np.array([0.30, 0.10, 0.20, 0.10])
    start = portfolios.return_oriented_start(mu, 0.40)
    assert start.sum() == pytest.approx(1.0)
    assert start.max() <= 0.40 + 1e-12
    assert start.min() >= 0.0
    assert start[0] == pytest.approx(0.40)          # best asset filled first
    # Ties keep panel order, so the result never depends on sort instability.
    tied = portfolios.return_oriented_start(np.array([0.1, 0.1, 0.1, 0.1]), 0.30)
    assert np.allclose(tied, np.array([0.30, 0.30, 0.30, 0.10]), rtol=0.0, atol=1e-12)
    # Normalised, so the blended start it feeds inherits no drift.
    assert tied.sum() == pytest.approx(1.0, abs=1e-15)
    assert start.sum() == pytest.approx(1.0, abs=1e-15)


# ---------------------------------------------------------------------------
# 5. Numerically awkward inputs
# ---------------------------------------------------------------------------

def test_near_singular_covariance_is_regularised_not_rejected():
    """Two almost-identical assets: the covariance is near-singular by design."""
    panel = random_panel(n_assets=4)
    panel["A4"] = panel["A0"] * (1.0 + 1e-9)
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY)

    assert np.isfinite(weights.to_numpy()).all()
    assert weights.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)
    assert weights.min() >= -portfolios.CONSTRAINT_TOLERANCE

    cov = portfolios.prepare_covariance(panel, periods_per_year=PPY)
    assert cov.condition_number_after <= cov.condition_number_before


def test_a_window_with_missing_values_is_refused():
    panel = random_panel()
    panel.iloc[5, 2] = np.nan
    with pytest.raises(ValueError, match="missing returns"):
        portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY)


# ---------------------------------------------------------------------------
# 6. The defensive negative-return policy
# ---------------------------------------------------------------------------

def _all_negative_panel() -> pd.DataFrame:
    vols = np.array([0.20, 0.35, 0.50])
    means = np.array([-0.05, -0.10, -0.20])
    return drifted_diagonal_panel(vols, means)


def test_all_non_positive_means_fall_back_to_minimum_variance():
    panel = _all_negative_panel()
    mu, _ = _inputs(panel)
    assert mu.max() <= 0.0

    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY)
    expected = portfolios.minimum_variance_weights(
        panel, max_weight=0.80, periods_per_year=PPY
    )
    assert np.array_equal(weights.to_numpy(), expected.to_numpy())


def test_the_fallback_does_not_chase_volatility():
    """The pathology being defended against: a negative ratio prefers more risk."""
    panel = _all_negative_panel()
    _, matrix = _inputs(panel)
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY)
    x0 = np.full(panel.shape[1], 1.0 / panel.shape[1])

    chosen_variance = portfolios.portfolio_variance(weights.to_numpy(), matrix)
    assert chosen_variance <= portfolios.portfolio_variance(x0, matrix)
    # And it is genuinely the minimum-variance objective that was optimised.
    assert chosen_variance == pytest.approx(
        portfolios.portfolio_variance(
            portfolios.minimum_variance_weights(
                panel, max_weight=0.80, periods_per_year=PPY).to_numpy(),
            matrix),
        rel=0.0, abs=1e-15,
    )


def test_the_fallback_is_deterministic_and_constrained():
    panel = _all_negative_panel()
    first = portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY)
    for _ in range(3):
        again = portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY)
        assert np.array_equal(first.to_numpy(), again.to_numpy())
    values = first.to_numpy()
    assert values.min() >= -portfolios.CONSTRAINT_TOLERANCE
    assert values.max() <= 0.80 + portfolios.CONSTRAINT_TOLERANCE
    assert values.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


def test_exactly_zero_means_also_trigger_the_fallback():
    """The boundary is "not positive", not "negative"."""
    panel = drifted_diagonal_panel(np.array([0.2, 0.3]), np.array([0.0, 0.0]))
    mu, _ = _inputs(panel)
    assert mu.max() == pytest.approx(0.0, abs=1e-15)

    diagnostics = portfolios.SolverDiagnostics()
    portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY,
                                      diagnostics=diagnostics)
    record = diagnostics.records[0]
    assert record["used_defensive_fallback"] is True
    assert record["all_means_non_positive"] is True
    assert record["no_positive_feasible_portfolio"] is True
    assert record["maximum_feasible_expected_return"] == pytest.approx(0.0, abs=1e-12)


# --- The fallback test is CONSTRAINED, not per asset ------------------------

def test_maximum_feasible_expected_return_is_the_capped_linear_optimum():
    """The greedy cap-fill is the exact argmax of w'mu on the capped simplex."""
    mu = np.array([0.01, -1.00, -1.00, -1.00])
    assert portfolios.maximum_feasible_expected_return(mu, 0.40) == pytest.approx(
        0.4 * 0.01 + 0.4 * -1.00 + 0.2 * -1.00
    )
    # Brute force against many feasible random portfolios: none may beat it.
    rng = np.random.default_rng(5)
    best = portfolios.maximum_feasible_expected_return(mu, 0.40)
    for _ in range(2000):
        w = rng.dirichlet(np.ones(4))
        if w.max() <= 0.40 + 1e-12:
            assert float(w @ mu) <= best + 1e-12


def test_one_positive_asset_but_no_positive_feasible_portfolio_falls_back():
    """The exact case `mu.max() <= 0` missed: the cap sinks the whole portfolio."""
    # mu = [0.01, -1, -1, -1] annualised, cap 0.40 -> best feasible is -0.596.
    panel = drifted_diagonal_panel(np.array([0.20, 0.25, 0.30, 0.35]),
                                   np.array([0.01, -1.00, -1.00, -1.00]))
    mu, _ = _inputs(panel)
    assert mu.max() > 0.0                      # an asset IS positive
    best = portfolios.maximum_feasible_expected_return(mu, 0.40)
    assert best < 0.0                          # yet no feasible portfolio is

    diagnostics = portfolios.SolverDiagnostics()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY,
                                                diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["used_defensive_fallback"] is True
    assert record["no_positive_feasible_portfolio"] is True
    # The two flags are conceptually distinct and must not be conflated.
    assert record["all_means_non_positive"] is False
    assert record["maximum_feasible_expected_return"] == pytest.approx(best)
    assert record["fallback_reason"] == (
        portfolios.FALLBACK_NO_POSITIVE_FEASIBLE_PORTFOLIO
    )
    expected = portfolios.minimum_variance_weights(
        panel, max_weight=0.40, periods_per_year=PPY
    )
    assert np.array_equal(weights.to_numpy(), expected.to_numpy())


def test_one_positive_asset_with_a_positive_feasible_portfolio_does_not_fall_back():
    """A loose enough cap lets the positive asset carry the portfolio."""
    panel = drifted_diagonal_panel(np.array([0.20, 0.25, 0.30, 0.35]),
                                   np.array([0.60, -0.05, -0.05, -0.05]))
    mu, _ = _inputs(panel)
    assert mu.max() > 0.0
    assert portfolios.maximum_feasible_expected_return(mu, 0.80) > 0.0

    diagnostics = portfolios.SolverDiagnostics()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY,
                                                diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["used_defensive_fallback"] is False
    assert record["no_positive_feasible_portfolio"] is False
    assert record["all_means_non_positive"] is False
    assert record["objective_used"] == portfolios.OBJECTIVE_NEGATIVE_SHARPE
    assert weights.idxmax() == "A0"           # the positive-mean asset leads


def test_the_same_means_flip_the_decision_when_only_the_cap_changes():
    """Nothing about the estimates changes - only feasibility does."""
    panel = drifted_diagonal_panel(np.array([0.20, 0.25, 0.30, 0.35]),
                                   np.array([0.30, -0.30, -0.30, -0.30]))
    mu, _ = _inputs(panel)

    tight = portfolios.maximum_feasible_expected_return(mu, 0.30)
    loose = portfolios.maximum_feasible_expected_return(mu, 0.90)
    assert tight < 0.0 < loose

    for cap, expect_fallback in ((0.30, True), (0.90, False)):
        diagnostics = portfolios.SolverDiagnostics()
        portfolios.maximum_sharpe_weights(panel, max_weight=cap, periods_per_year=PPY,
                                          diagnostics=diagnostics)
        assert diagnostics.records[0]["used_defensive_fallback"] is expect_fallback, cap


def test_the_constrained_fallback_decision_is_deterministic():
    panel = drifted_diagonal_panel(np.array([0.20, 0.25, 0.30, 0.35]),
                                   np.array([0.01, -1.00, -1.00, -1.00]))
    first = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY)
    for _ in range(4):
        again = portfolios.maximum_sharpe_weights(panel, max_weight=0.40,
                                                  periods_per_year=PPY)
        assert np.array_equal(first.to_numpy(), again.to_numpy())
    values = first.to_numpy()
    assert values.min() >= -portfolios.CONSTRAINT_TOLERANCE
    assert values.max() <= 0.40 + portfolios.CONSTRAINT_TOLERANCE
    assert values.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


def test_the_positive_return_tolerance_is_documented_and_tiny():
    assert 0 < portfolios.POSITIVE_RETURN_TOLERANCE <= 1e-9
    assert "CONSTRAINED" in portfolios.MAX_SHARPE_NEGATIVE_RETURN_POLICY
    assert "NOT sufficient" in portfolios.MAX_SHARPE_NEGATIVE_RETURN_POLICY


# ---------------------------------------------------------------------------
# 7. The multi-start solver policy
# ---------------------------------------------------------------------------

def _fake_result(x, *, success, status=8, message="stalled", nit=3, fun=-1.0):
    return types.SimpleNamespace(x=np.asarray(x, dtype=float), success=success,
                                 status=status, message=message, nit=nit, fun=fun)


def test_a_failed_start_is_never_accepted_even_when_feasible_and_better(monkeypatch):
    """Feasibility and beating equal weight do NOT redeem a failed solve."""
    panel = random_panel(n_assets=4)
    mu, matrix = _inputs(panel)
    # A feasible, high-Sharpe point that the solver nonetheless reports as failed.
    good = portfolios.return_oriented_start(mu, 0.60)
    assert portfolios.ex_ante_sharpe(good, mu, matrix) > portfolios.ex_ante_sharpe(
        np.full(4, 0.25), mu, matrix
    )

    monkeypatch.setattr(portfolios, "_solve",
                        lambda *a, **k: _fake_result(good, success=False))
    with pytest.raises(ValueError, match="no converged solution"):
        portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY)


def test_a_later_start_rescues_a_failed_equal_weight_start(monkeypatch):
    panel = random_panel(n_assets=4)
    real_solve = portfolios._solve
    x0 = np.full(4, 0.25)

    def solve(objective, gradient, start, max_weight):
        if np.allclose(start, x0):
            return _fake_result(start, success=False)     # equal weight "fails"
        return real_solve(objective, gradient, start, max_weight)

    monkeypatch.setattr(portfolios, "_solve", solve)
    diagnostics = portfolios.SolverDiagnostics()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY,
                                                diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["selected_start_label"] != "equal weight"
    assert record["n_valid_candidates"] >= 1
    assert record["n_valid_candidates"] < record["n_solver_starts"]
    assert weights.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


def test_all_starts_failing_raises_a_clear_error(monkeypatch):
    panel = random_panel(n_assets=4)
    monkeypatch.setattr(
        portfolios, "_solve",
        lambda objective, gradient, start, max_weight: _fake_result(start, success=False),
    )
    with pytest.raises(ValueError) as excinfo:
        portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY)

    message = str(excinfo.value)
    assert "no converged solution" in message
    assert "deterministic starts" in message
    assert "status 8" in message                  # the failure detail is surfaced
    assert "refusing to report a failed solve" in message


def test_a_candidate_violating_a_constraint_is_rejected(monkeypatch):
    """Solver success alone is not enough - the weights must be feasible too."""
    panel = random_panel(n_assets=4)
    monkeypatch.setattr(
        portfolios, "_solve",
        lambda objective, gradient, start, max_weight: _fake_result(
            [0.9, 0.9, -0.5, -0.3], success=True, status=0, message="ok"),
    )
    with pytest.raises(ValueError, match="no converged solution"):
        portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY)


def test_the_best_candidate_wins_and_ties_keep_the_earlier_start(monkeypatch):
    panel = random_panel(n_assets=4)
    identical = np.array([0.30, 0.30, 0.30, 0.10])
    monkeypatch.setattr(
        portfolios, "_solve",
        lambda objective, gradient, start, max_weight: _fake_result(
            identical, success=True, status=0, message="ok"),
    )
    diagnostics = portfolios.SolverDiagnostics()
    portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY,
                                      diagnostics=diagnostics)
    record = diagnostics.records[0]
    assert record["selected_start_label"] == "equal weight"      # first wins the tie
    assert record["n_valid_candidates"] == record["n_solver_starts"]


def test_the_documented_start_set_is_used():
    panel = random_panel(n_assets=4)
    diagnostics = portfolios.SolverDiagnostics()
    portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY,
                                      diagnostics=diagnostics)
    record = diagnostics.records[0]
    assert record["n_solver_starts"] == len(portfolios.MAX_SHARPE_STARTS)
    assert record["selected_start_label"] in portfolios.MAX_SHARPE_STARTS
    assert "deterministic multi-start" in portfolios.MAX_SHARPE_MULTISTART_NOTE
    assert "defensive fallback" in portfolios.MAX_SHARPE_NEGATIVE_RETURN_POLICY


def test_every_start_point_is_feasible():
    """A start that broke a constraint would waste a solve or bias the search."""
    panel = random_panel(n_assets=6)
    mu, matrix = _inputs(panel)
    cap = 0.40
    starts = portfolios._max_sharpe_start_points(
        panel, mu, matrix, np.full(6, 1 / 6), 6, cap, PPY
    )
    assert [label for label, _ in starts] == list(portfolios.MAX_SHARPE_STARTS)
    for label, start in starts:
        assert start.sum() == pytest.approx(1.0, abs=1e-9), label
        assert start.min() >= -1e-12, label
        assert start.max() <= cap + 1e-9, label
        assert portfolios.portfolio_variance(start, matrix) > 0.0, label


def test_a_failing_minimum_variance_start_is_skipped_not_fatal(monkeypatch):
    """The MV start is a convenience; its failure must not sink the max-Sharpe solve."""
    panel = random_panel(n_assets=5)

    def boom(*args, **kwargs):
        raise ValueError("minimum variance optimisation failed for this window")

    monkeypatch.setattr(portfolios, "minimum_variance_weights", boom)
    diagnostics = portfolios.SolverDiagnostics()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.50, periods_per_year=PPY,
                                                diagnostics=diagnostics)
    record = diagnostics.records[0]

    # Two starts depend on the MV solve, so seven becomes five.
    assert record["n_solver_starts"] == len(portfolios.MAX_SHARPE_STARTS) - 2
    assert "minimum variance" not in record["selected_start_label"]
    assert weights.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


# ---------------------------------------------------------------------------
# 8. Diagnostics
# ---------------------------------------------------------------------------

def test_diagnostics_report_the_estimate_the_optimiser_acted_on():
    panel = random_panel()
    mu, matrix = _inputs(panel)
    diagnostics = portfolios.SolverDiagnostics()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.40, periods_per_year=PPY,
                                                diagnostics=diagnostics)
    record = diagnostics.records[0]
    values = weights.to_numpy()

    assert record["estimated_annualised_return"] == pytest.approx(float(values @ mu))
    assert record["estimated_annualised_volatility"] == pytest.approx(
        float(np.sqrt(portfolios.portfolio_variance(values, matrix)))
    )
    assert record["estimated_sharpe_ratio"] == pytest.approx(
        portfolios.ex_ante_sharpe(values, mu, matrix)
    )
    assert record["equal_weight_estimated_sharpe_ratio"] == pytest.approx(
        portfolios.ex_ante_sharpe(np.full(len(values), 1 / len(values)), mu, matrix)
    )
    assert record["estimated_sharpe_ratio"] >= record["equal_weight_estimated_sharpe_ratio"]
    assert record["n_negative_mean_assets"] == int((mu < 0).sum())
    assert record["n_effective_holdings"] == int(
        (values > portfolios.EFFECTIVE_HOLDING_THRESHOLD).sum()
    )
    assert record["n_assets_at_max_weight"] == int(
        (values > 0.40 - portfolios.CONSTRAINT_TOLERANCE).sum()
    )
    assert record["max_constraint_violation"] < portfolios.CONSTRAINT_TOLERANCE
    assert record["fallback_reason"] == ""
    assert isinstance(record["solver_status"], int)
    assert isinstance(record["solver_message"], str)


def test_fallback_diagnostics_make_no_sharpe_claim():
    panel = _all_negative_panel()
    diagnostics = portfolios.SolverDiagnostics()
    portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY,
                                      diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["used_defensive_fallback"] is True
    assert record["fallback_reason"] == (
        portfolios.FALLBACK_NO_POSITIVE_FEASIBLE_PORTFOLIO
    )
    assert record["all_means_non_positive"] is True
    assert record["no_positive_feasible_portfolio"] is True
    assert record["n_solver_starts"] == 0
    assert record["n_valid_candidates"] == 0
    assert "fallback" in record["selected_start_label"]
    assert "fallback" in record["solver_message"]
    # The estimated Sharpe is still recorded, but it is negative and is not
    # presented as an optimised result.
    assert record["estimated_sharpe_ratio"] < 0.0


# --- Issue 3: the fallback row must carry the REAL solve's metadata ---------

def test_fallback_reports_the_actual_minimum_variance_solver_metadata():
    """No invented status, message, iteration count, or objective value."""
    panel = _all_negative_panel()
    cap = 0.80

    truth = portfolios.SolverDiagnostics()
    portfolios.minimum_variance_weights(panel, max_weight=cap, periods_per_year=PPY,
                                        diagnostics=truth)
    mv = truth.records[0]

    diagnostics = portfolios.SolverDiagnostics()
    portfolios.maximum_sharpe_weights(panel, max_weight=cap, periods_per_year=PPY,
                                      diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["solver_success"] == mv["solver_success"]
    assert record["solver_status"] == mv["solver_status"]
    assert record["n_iterations"] == mv["n_iterations"]
    assert record["objective_value"] == pytest.approx(mv["objective_value"], rel=0.0,
                                                      abs=1e-15)
    assert record["max_constraint_violation"] == pytest.approx(
        mv["max_constraint_violation"], rel=0.0, abs=1e-15
    )
    # The real iteration count is not the fabricated zero it used to be.
    assert record["n_iterations"] > 0
    # The underlying solver's own message is preserved inside the fallback label.
    assert mv["solver_message"] in record["solver_message"]


def test_the_fallback_row_says_what_was_requested_and_what_actually_ran():
    panel = _all_negative_panel()
    diagnostics = portfolios.SolverDiagnostics()
    portfolios.maximum_sharpe_weights(panel, max_weight=0.80, periods_per_year=PPY,
                                      diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["requested_method"] == "Maximum Sharpe"            # requested
    assert record["objective_used"] == (                             # what ran
        portfolios.OBJECTIVE_MINIMUM_VARIANCE_FALLBACK
    )
    assert record["used_defensive_fallback"] is True
    assert record["fallback_reason"]
    assert record["objective_used"] != portfolios.OBJECTIVE_NEGATIVE_SHARPE


def test_objective_used_is_truthful_for_every_method():
    panel = random_panel(n_assets=6)
    expected = {
        portfolios.minimum_variance: "minimum_variance",
        portfolios.risk_parity: "risk_contribution_dispersion",
        portfolios.maximum_sharpe: portfolios.OBJECTIVE_NEGATIVE_SHARPE,
    }
    for factory, label in expected.items():
        diagnostics = portfolios.SolverDiagnostics()
        factory(max_weight=0.40, periods_per_year=PPY, diagnostics=diagnostics)(panel)
        record = diagnostics.records[0]
        assert record["objective_used"] == label
        assert record["objective_used"] == portfolios.OBJECTIVE_BY_METHOD[
            record["requested_method"]
        ]


# --- Issue 2: the cleaned vector is re-validated ----------------------------

def test_cleaning_that_would_break_the_cap_is_rejected():
    """Renormalising after clipping can push a weight above the cap."""
    matrix = np.eye(2) * 0.04
    # Sums to 0.8: dividing by 0.8 lifts the capped weight to 0.625.
    assert portfolios._clean_candidate(np.array([0.5, 0.3]), 0.5, matrix) is None
    # A vector that survives cleaning is returned, exactly renormalised.
    kept = portfolios._clean_candidate(np.array([0.4, 0.4, 0.2]), 0.4, np.eye(3) * 0.04)
    assert kept is not None
    assert kept.sum() == pytest.approx(1.0, abs=1e-15)
    assert kept.max() <= 0.4 + portfolios.CONSTRAINT_TOLERANCE


def test_cleaning_rejects_a_degenerate_or_zero_sum_vector():
    matrix = np.eye(2) * 0.04
    assert portfolios._clean_candidate(np.array([0.0, 0.0]), 0.5, matrix) is None
    assert portfolios._clean_candidate(np.array([-1.0, -1.0]), 0.5, matrix) is None
    assert portfolios._clean_candidate(np.array([np.nan, 0.5]), 0.5, matrix) is None
    # Zero variance is not a usable portfolio either.
    assert portfolios._clean_candidate(np.array([0.5, 0.5]), 0.5, np.zeros((2, 2))) is None


def test_a_candidate_broken_by_cleaning_is_skipped_end_to_end(monkeypatch):
    """The second gate is genuinely reached, not dead code."""
    panel = random_panel(n_assets=4)
    real_solve = portfolios._solve
    x0 = np.full(4, 0.25)
    poisoned = np.array([0.60, 0.20, 0.10, 0.05])       # sums to 0.95, cap 0.60

    def solve(objective, gradient, start, max_weight):
        if np.allclose(start, x0):
            return _fake_result(poisoned, success=True, status=0, message="ok")
        return real_solve(objective, gradient, start, max_weight)

    # Let the raw gate through so the cleaned gate is the one that must fire.
    monkeypatch.setattr(portfolios, "_solve", solve)
    monkeypatch.setattr(portfolios, "_candidate_is_valid",
                        lambda result, weights, cap, cov: bool(result.success))

    diagnostics = portfolios.SolverDiagnostics()
    weights = portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY,
                                                diagnostics=diagnostics)
    record = diagnostics.records[0]

    assert record["selected_start_label"] != "equal weight"
    assert record["n_valid_candidates"] < record["n_solver_starts"]
    assert weights.max() <= 0.60 + portfolios.CONSTRAINT_TOLERANCE
    assert weights.sum() == pytest.approx(1.0, abs=portfolios.CONSTRAINT_TOLERANCE)


def test_all_candidates_broken_by_cleaning_raises(monkeypatch):
    panel = random_panel(n_assets=4)
    poisoned = np.array([0.60, 0.20, 0.10, 0.05])
    monkeypatch.setattr(
        portfolios, "_solve",
        lambda objective, gradient, start, max_weight: _fake_result(
            poisoned, success=True, status=0, message="ok"),
    )
    monkeypatch.setattr(portfolios, "_candidate_is_valid",
                        lambda result, weights, cap, cov: bool(result.success))
    with pytest.raises(ValueError) as excinfo:
        portfolios.maximum_sharpe_weights(panel, max_weight=0.60, periods_per_year=PPY)
    assert "clipping and renormalising broke a constraint" in str(excinfo.value)


def test_return_oriented_start_rejects_an_infeasible_cap():
    """Otherwise the greedy fill would under-sum and normalise above the cap."""
    mu = np.arange(6.0)
    with pytest.raises(ValueError, match="infeasible"):
        portfolios.return_oriented_start(mu, 0.10)      # 6 * 0.10 < 1
    with pytest.raises(ValueError, match="positive finite"):
        portfolios.return_oriented_start(mu, 0.0)
    # Exactly feasible is allowed, and gives equal weight.
    exact = portfolios.return_oriented_start(mu, 1.0 / 6.0)
    assert np.allclose(exact, 1.0 / 6.0, rtol=0.0, atol=1e-12)


def test_every_diagnostic_column_is_present_for_all_three_methods():
    """`SolverDiagnostics.frame` selects the full column list, so none may be missing."""
    panel = random_panel(n_assets=6)
    for factory in (portfolios.minimum_variance, portfolios.risk_parity,
                    portfolios.maximum_sharpe):
        diagnostics = portfolios.SolverDiagnostics()
        factory(max_weight=0.40, periods_per_year=PPY, diagnostics=diagnostics)(panel)
        record = diagnostics.records[0]
        missing = set(portfolios.OPTIMISER_DIAGNOSTICS_COLUMNS) - set(record) - {
            "fund_name", "asset_family", "method", "rebalance_date",
        }
        assert not missing, (factory.__name__, sorted(missing))


def test_unknown_diagnostic_fields_are_rejected():
    panel = random_panel(n_assets=4)
    cov = portfolios.prepare_covariance(panel, periods_per_year=PPY)
    with pytest.raises(KeyError, match="unknown diagnostic field"):
        portfolios._diagnostic_record(
            method="X", window_returns=panel, cov=cov,
            weights=np.full(4, 0.25), x0=np.full(4, 0.25),
            result=_fake_result(np.full(4, 0.25), success=True, status=0, fun=1.0),
            max_weight=0.4, extra={"not_a_real_field": 1},
        )


# ---------------------------------------------------------------------------
# 9. The existing methods are untouched
# ---------------------------------------------------------------------------

def test_minimum_variance_and_risk_parity_are_unchanged():
    """Closed-form answers on a diagonal covariance, exactly as before."""
    vols = np.array([0.10, 0.20, 0.40, 0.50])
    panel = drifted_diagonal_panel(vols, np.zeros(4))

    mv = portfolios.minimum_variance_weights(panel, max_weight=0.95, periods_per_year=PPY)
    expected_mv = (1.0 / vols ** 2) / (1.0 / vols ** 2).sum()
    assert np.allclose(mv.to_numpy(), expected_mv, rtol=0.0, atol=1e-6)

    rp = portfolios.risk_parity_weights(panel, max_weight=0.95, periods_per_year=PPY)
    expected_rp = (1.0 / vols) / (1.0 / vols).sum()
    assert np.allclose(rp.to_numpy(), expected_rp, rtol=0.0, atol=1e-6)


def test_the_existing_methods_still_fail_loudly_on_a_bad_solve(monkeypatch):
    """`_validate_solution` must keep raising for the single-start methods."""
    panel = random_panel(n_assets=4)
    monkeypatch.setattr(
        portfolios, "_solve",
        lambda objective, gradient, start, max_weight: _fake_result(
            start, success=False, status=8, message="stalled"),
    )
    with pytest.raises(ValueError, match="optimisation failed"):
        portfolios.minimum_variance_weights(panel, max_weight=0.60, periods_per_year=PPY)
    with pytest.raises(ValueError, match="optimisation failed"):
        portfolios.risk_parity_weights(panel, max_weight=0.60, periods_per_year=PPY)


def test_existing_methods_carry_neutral_values_in_the_new_fields():
    panel = random_panel(n_assets=6)
    for factory in (portfolios.minimum_variance, portfolios.risk_parity):
        diagnostics = portfolios.SolverDiagnostics()
        factory(max_weight=0.40, periods_per_year=PPY, diagnostics=diagnostics)(panel)
        record = diagnostics.records[0]
        assert np.isnan(record["estimated_sharpe_ratio"])
        assert np.isnan(record["estimated_annualised_return"])
        assert np.isnan(record["n_negative_mean_assets"])
        assert record["used_defensive_fallback"] is False
        assert record["all_means_non_positive"] is False
        assert record["fallback_reason"] == ""
        assert record["n_solver_starts"] == 1
        assert record["selected_start_label"] == "equal weight"


# ---------------------------------------------------------------------------
# 10. Engine integration, and staying out of the published pipeline
# ---------------------------------------------------------------------------

def test_runs_through_the_walk_forward_engine():
    panel = random_panel(n_days=420, n_assets=6)
    diagnostics = portfolios.SolverDiagnostics()
    result = portfolios.walk_forward_backtest(
        panel,
        portfolios.maximum_sharpe(max_weight=0.40, periods_per_year=PPY,
                                  diagnostics=diagnostics),
        fund_name="Test Maximum Sharpe", asset_family="Test", method="Maximum Sharpe",
        window=252, periods_per_year=PPY,
    )
    assert len(result.rebalances) == len(diagnostics.records)
    frame = diagnostics.frame(result)
    assert list(frame.columns) == portfolios.OPTIMISER_DIAGNOSTICS_COLUMNS
    assert frame["solver_success"].all()
    assert (frame["max_constraint_violation"] < portfolios.CONSTRAINT_TOLERANCE).all()

    metrics = portfolios.performance_metrics(result)
    assert np.isfinite(metrics["sharpe_ratio"])
    assert metrics["n_rebalances"] == len(result.rebalances)


def test_maximum_sharpe_is_now_in_the_published_pipeline():
    """Replaces the temporary guard that kept the method out of the pipeline."""
    root = pathlib.Path(__file__).resolve().parent.parent
    pipeline = (root / "scripts" / "run_part_b.py").read_text(encoding="utf-8")
    assert "portfolios.maximum_sharpe" in pipeline
    assert '("Maximum Sharpe", portfolios.maximum_sharpe)' in pipeline

    metrics = pd.read_csv(root / "results" / "tables" / "performance_metrics.csv")
    assert len(metrics) == 13 == metrics["fund_name"].nunique()

    max_sharpe = metrics[metrics["method"] == "Maximum Sharpe"]
    assert sorted(max_sharpe["fund_name"]) == [
        "Combined Maximum Sharpe", "Crypto Maximum Sharpe", "Equity Maximum Sharpe"
    ]
    # Exactly once per core asset family.
    assert sorted(max_sharpe["asset_family"]) == ["Combined", "Crypto", "Equity"]


def test_no_sentiment_tilted_maximum_sharpe_fund_was_created():
    """Sentiment stays confined to the single published tilted fund."""
    root = pathlib.Path(__file__).resolve().parent.parent
    metrics = pd.read_csv(root / "results" / "tables" / "performance_metrics.csv")

    sentiment_funds = [f for f in metrics["fund_name"] if "Sentiment" in f]
    assert sentiment_funds == ["Equity Risk Parity + Sentiment"]
    assert not any("Maximum Sharpe" in f and "Sentiment" in f
                   for f in metrics["fund_name"])
    # And the FinVADER research scenario is still off the investable shelf.
    assert not metrics["fund_name"].str.contains("FinVADER", case=False).any()
    assert not metrics["fund_name"].str.contains("Research", case=False).any()


def test_the_published_shelf_has_the_expected_family_split():
    root = pathlib.Path(__file__).resolve().parent.parent
    metrics = pd.read_csv(root / "results" / "tables" / "performance_metrics.csv")
    counts = metrics["asset_family"].value_counts().to_dict()
    assert counts == {"Equity": 5, "Combined": 4, "Crypto": 4}
    assert len(metrics) == 13


def test_published_maximum_sharpe_diagnostics_are_truthful():
    """Fallback rows and normal rows must label their objective honestly."""
    root = pathlib.Path(__file__).resolve().parent.parent
    diagnostics = pd.read_csv(root / "results" / "tables" / "optimiser_diagnostics.csv")

    for column in ("objective_used", "used_defensive_fallback", "requested_method",
                   "estimated_sharpe_ratio", "equal_weight_estimated_sharpe_ratio",
                   "no_positive_feasible_portfolio",
                   "maximum_feasible_expected_return", "n_solver_starts",
                   "n_valid_candidates", "selected_start_label"):
        assert column in diagnostics.columns, column

    ms = diagnostics[diagnostics["method"] == "Maximum Sharpe"]
    assert len(ms) == 108                                # 3 families x 36 rebalances
    assert (ms["requested_method"] == "Maximum Sharpe").all()

    fallback = ms[ms["used_defensive_fallback"]]
    normal = ms[~ms["used_defensive_fallback"]]
    assert (fallback["objective_used"] == "minimum_variance_fallback").all()
    assert (normal["objective_used"] == "negative_sharpe").all()
    assert fallback["solver_success"].all()
    # A normal row beat the equal-weight benchmark it was measured against.
    assert (normal["estimated_sharpe_ratio"]
            >= normal["equal_weight_estimated_sharpe_ratio"] - 1e-9).all()
    # Every fallback row is there for the documented constrained reason.
    assert fallback["no_positive_feasible_portfolio"].all()
    assert (fallback["maximum_feasible_expected_return"] <= 0.0).all()

    # The other two optimised methods keep their own truthful labels.
    assert set(diagnostics.loc[diagnostics["method"] == "Minimum Variance",
                               "objective_used"]) == {"minimum_variance"}
    assert set(diagnostics.loc[diagnostics["method"] == "Risk Parity",
                               "objective_used"]) == {"risk_contribution_dispersion"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
