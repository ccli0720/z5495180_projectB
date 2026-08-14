"""Station 3 - funds: a reusable walk-forward out-of-sample backtest engine.

The engine knows about the TIMELINE; a pluggable weight function knows about
the METHOD. Three methods live here - `equal_weight`, `minimum_variance_weights`,
and `risk_parity_weights` - and a further one (maximum Sharpe, say) plugs in the
same way: write another `weight_fn(window_returns) -> pd.Series` and call
`walk_forward_backtest` again. The timeline, the look-ahead guards, the drift
accounting, and the artifact schemas are never rewritten.

The same engine serves every asset family. The caller supplies the panel, the
estimation window, the periods-per-year factor, and the optimiser's maximum
weight, so Combined and Equity funds run on the equity trading calendar (252)
while a crypto-only fund runs on its own 7-day calendar (365).

Timing convention
-----------------
Let `index` be the panel's trading dates and `pos` the integer position of a
rebalance date `t`:

- Rebalance dates are the FIRST observed trading day of each month, keeping
  only those with at least `window` prior observations.
- The estimation window is `returns.iloc[pos - window : pos]` - exactly
  `window` rows, all dated STRICTLY BEFORE `t`. Its last row is the trading
  day immediately before `t`, so no window ever contains its own rebalance
  date.
- The weights formed from that window are the beginning-of-day weights for
  `t`, so they earn `t`'s return. Day `t` is a live out-of-sample day.
- The live period starts on the FIRST rebalance date and runs to the end of
  the panel. Nothing before the first rebalance date has a fund return.
- Between rebalances weights DRIFT with realised returns:
  `w_{t+1} = w_t (1 + r_t) / Σ_j w_{j,t}(1 + r_{j,t})`. Weights are reset to
  the method's targets only on rebalance dates - never daily.

Baseline assumptions: risk-free rate 0, transaction costs 0. Turnover is still
measured and retained at every rebalance so a later transaction-cost extension
has the input it needs.

Two return conventions coexist on purpose. The fact-sheet annualised return is
GEOMETRIC, because it is the growth an investor actually realised. The Sharpe
ratio uses the conventional ARITHMETIC-mean excess return over the sample
standard deviation, because that is the risk-adjusted statistic readers expect
and compare across funds. Both are labelled in the artifacts.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Combined equity+crypto funds live on the equity trading calendar, so they
# annualise with 252 - not 365, which belongs to the crypto-only calendar.
COMBINED_PERIODS_PER_YEAR = 252
DEFAULT_ESTIMATION_WINDOW = 252

RISK_FREE_RATE = 0.0
TRANSACTION_COST_ASSUMPTION = "zero transaction costs (turnover retained for a later extension)"
REBALANCE_FREQUENCY = "monthly"
REBALANCE_CONVENTION = (
    "first observed date of each month on the fund's own calendar; target weights "
    "estimated on the estimation_window_days observations strictly before that date "
    "(the window ends on the previous observed date) and applied to that date's return; "
    "weights drift between rebalances"
)
TURNOVER_DEFINITION = (
    "one-way turnover 0.5 * sum(|target_weight - pre_rebalance_weight|); defined as 0.0 "
    "at inception, where there is no prior portfolio to trade out of"
)
RETURN_DEFINITION = "annualised geometric return: prod(1 + r) ** (periods_per_year / n) - 1"
VOLATILITY_DEFINITION = "sample standard deviation (ddof=1) * sqrt(periods_per_year)"
SHARPE_DEFINITION = (
    "conventional arithmetic-mean Sharpe: sqrt(periods_per_year) * mean(r - rf_daily) / "
    "std(r, ddof=1), where rf_daily = (1 + annual risk-free rate) ** (1 / periods_per_year) - 1; "
    "with the assumed 0 risk-free rate, excess returns equal fund returns"
)
DRAWDOWN_DEFINITION = (
    "growth_of_1 / maximum(1.0, cummax(growth_of_1)) - 1; the high-water mark includes the "
    "initial wealth of 1.0, so a fund below its starting value is in drawdown"
)

# Weights may drift from summing to exactly 1 by float noise only. Anything
# larger is a broken weight function, not a rounding artifact.
WEIGHT_SUM_TOLERANCE = 1e-6
NEGATIVE_WEIGHT_TOLERANCE = 1e-12

# --- Per-family calendars --------------------------------------------------
# Equity and Combined funds live on the equity trading calendar; a crypto-only
# fund trades every calendar day, so it gets a 365-observation window and
# annualises with 365. Callers pass these in; nothing here is assumed.
EQUITY_PERIODS_PER_YEAR = 252
CRYPTO_PERIODS_PER_YEAR = 365
EQUITY_ESTIMATION_WINDOW = 252
CRYPTO_ESTIMATION_WINDOW = 365

# --- Optimiser configuration (deterministic; no random starts) -------------
# Caps for the optimised funds, by family. Passed in by the caller, never
# assumed inside the generic optimisers. The crypto cap is looser because 10
# assets capped at 0.10 sum to exactly 1: equal weight would be the only
# feasible fully invested long-only portfolio, and optimisation would have
# nothing left to choose (see `cap_forces_equal_weight`).
COMBINED_MAX_WEIGHT = 0.10
EQUITY_MAX_WEIGHT = 0.10
CRYPTO_MAX_WEIGHT = 0.25
SOLVER_ALGORITHM = "SLSQP (scipy.optimize.minimize, analytic gradient)"
SOLVER_MAX_ITER = 1_000
SOLVER_TOLERANCE = 1e-12
INITIAL_WEIGHTS_DESCRIPTION = "equal weight 1/N (feasible whenever N * max_weight >= 1)"
# Regularisation: lift the covariance's smallest eigenvalue to
# MIN_EIGENVALUE_RATIO * largest eigenvalue by adding lambda*I, and only when
# it sits below that floor. On a 252-observation window of 60 assets the sample
# covariance is full rank, so lambda is normally exactly 0.
MIN_EIGENVALUE_RATIO = 1e-8
CONSTRAINT_TOLERANCE = 1e-8
# Below this, a difference in variance or risk-contribution dispersion is float
# noise rather than a real improvement, so equal weight counts as optimal.
MATERIALITY_TOLERANCE = 1e-10
COVARIANCE_SCALING_NOTE = (
    "covariance annualised by the fund's own periods_per_year (252 on the equity trading "
    "calendar, 365 on the 7-day crypto calendar) before optimising, so variances are O(1e-2) "
    "rather than O(1e-4) daily; the risk-parity objective is scaled by N^2 so deviations are "
    "relative to the 1/N target - both keep the solver's ftol meaningful instead of letting it "
    "'converge' at the first iteration"
)

WeightFn = Callable[[pd.DataFrame], pd.Series]


# ---------------------------------------------------------------------------
# Weight-estimation functions (the pluggable part)
# ---------------------------------------------------------------------------

def equal_weight(window_returns: pd.DataFrame) -> pd.Series:
    """Equal target weight 1/N across the eligible assets in the window.

    Receives ONLY historical returns; it never sees the date it is forming
    weights for. It ignores the return values entirely and uses the window
    solely to learn which assets are eligible, which is why it is the right
    baseline to validate the timeline against.
    """
    n_assets = window_returns.shape[1]
    if n_assets == 0:
        raise ValueError("cannot form equal weights: no eligible assets in the window")
    return pd.Series(1.0 / n_assets, index=window_returns.columns, dtype=float)


# ---------------------------------------------------------------------------
# Covariance preparation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CovarianceEstimate:
    """An annualised, symmetric, numerically usable covariance matrix.

    Built from the estimation window ONLY - no observation dated on or after
    the rebalance date ever reaches this object.
    """

    matrix: pd.DataFrame
    periods_per_year: int
    n_observations: int
    condition_number_before: float
    condition_number_after: float
    regularisation_lambda: float

    @property
    def tickers(self) -> pd.Index:
        return self.matrix.columns

    def values(self) -> np.ndarray:
        return self.matrix.to_numpy()


def prepare_covariance(
    window_returns: pd.DataFrame,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
) -> CovarianceEstimate:
    """Sample covariance of the window, annualised, symmetrised, and checked.

    Steps, in order:

    1. Reject a window with missing values or fewer than two observations - a
       failed covariance estimate is never quietly replaced by a substitute.
    2. Sample covariance (ddof=1) scaled by `periods_per_year`. Annualising
       here is a scaling decision, not cosmetics: daily covariances of O(1e-4)
       put the optimiser's objective near its own convergence tolerance, which
       is exactly how a solver ends up "converging" without moving off its
       starting weights.
    3. Symmetrise as (C + C') / 2, removing float asymmetry.
    4. Require every entry finite.
    5. Regularise only if the smallest eigenvalue sits below
       MIN_EIGENVALUE_RATIO x the largest: add lambda*I with
       lambda = floor - min_eigenvalue, the smallest shift that reaches the
       floor. Otherwise lambda is exactly 0.

    Condition numbers before and after are retained for the diagnostics.
    """
    if window_returns.shape[1] == 0:
        raise ValueError("cannot estimate a covariance matrix with no assets")
    if window_returns.shape[0] < 2:
        raise ValueError(
            f"need at least 2 observations to estimate a covariance matrix; "
            f"got {window_returns.shape[0]}"
        )
    if window_returns.isna().to_numpy().any():
        raise ValueError(
            "estimation window contains missing returns - covariance estimation refuses to "
            "guess; the asset should have been excluded as ineligible"
        )

    cov = window_returns.cov(ddof=1) * periods_per_year
    matrix = (cov.to_numpy() + cov.to_numpy().T) / 2.0
    if not np.isfinite(matrix).all():
        raise ValueError("covariance estimate contains non-finite values")

    eigenvalues = np.linalg.eigvalsh(matrix)
    max_eig, min_eig = float(eigenvalues[-1]), float(eigenvalues[0])
    if max_eig <= 0.0:
        raise ValueError(
            f"covariance estimate is degenerate: largest eigenvalue {max_eig!r} is not positive"
        )

    condition_before = max_eig / min_eig if min_eig > 0 else float("inf")
    floor = MIN_EIGENVALUE_RATIO * max_eig
    lam = 0.0
    if min_eig < floor:
        lam = float(floor - min_eig)
        matrix = matrix + lam * np.eye(matrix.shape[0])
        min_eig = float(np.linalg.eigvalsh(matrix)[0])
    condition_after = max_eig / min_eig if min_eig > 0 else float("inf")

    return CovarianceEstimate(
        matrix=pd.DataFrame(matrix, index=cov.index, columns=cov.columns),
        periods_per_year=periods_per_year,
        n_observations=int(window_returns.shape[0]),
        condition_number_before=condition_before,
        condition_number_after=condition_after,
        regularisation_lambda=lam,
    )


# ---------------------------------------------------------------------------
# Optimiser plumbing shared by minimum variance and risk parity
# ---------------------------------------------------------------------------

@dataclass
class SolverDiagnostics:
    """Collects one scalar record per optimiser call - never a matrix.

    The engine hands the weight function only the estimation window, so each
    record is keyed by the window bounds; `frame()` joins those to the
    rebalance dates afterwards. `validate="one_to_one"` there means a collector
    accidentally reused across two backtests fails loudly instead of producing
    duplicated diagnostics.
    """

    records: list[dict] = field(default_factory=list)

    def add(self, record: dict) -> None:
        self.records.append(record)

    def reset(self) -> None:
        self.records.clear()

    def frame(self, result: BacktestResult) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame(columns=OPTIMISER_DIAGNOSTICS_COLUMNS)
        keys = result.rebalances[["rebalance_date", "window_start", "window_end"]]
        merged = keys.merge(
            pd.DataFrame(self.records),
            on=["window_start", "window_end"],
            how="left",
            validate="one_to_one",
        )
        merged.insert(0, "method", result.method)
        merged.insert(0, "asset_family", result.asset_family)
        merged.insert(0, "fund_name", result.fund_name)
        return merged[OPTIMISER_DIAGNOSTICS_COLUMNS]


def cap_forces_equal_weight(n_assets: int, max_weight: float) -> bool:
    """True when N * max_weight leaves 1/N as the only feasible portfolio.

    At that point equal weight is not a stalled solve, it is the answer: any
    other long-only vector summing to one would push some asset above the cap.
    Used to distinguish a genuinely forced solution from a solver that never
    left its starting point.
    """
    return n_assets * max_weight <= 1.0 + CONSTRAINT_TOLERANCE


def _check_cap_feasible(n_assets: int, max_weight: float) -> None:
    if not np.isfinite(max_weight) or max_weight <= 0:
        raise ValueError(f"max_weight must be a positive finite number; got {max_weight!r}")
    if n_assets * max_weight < 1.0 - CONSTRAINT_TOLERANCE:
        raise ValueError(
            f"maximum-weight bound {max_weight!r} is infeasible for {n_assets} assets: "
            f"{n_assets} * {max_weight!r} < 1, so no long-only fully invested portfolio exists"
        )


def portfolio_variance(weights: np.ndarray, covariance: np.ndarray) -> float:
    """w' Sigma w."""
    return float(weights @ covariance @ weights)


def risk_contribution_shares(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """w_i (Sigma w)_i / (w' Sigma w) - each asset's share of portfolio variance.

    Marginal risk contribution is `Sigma w`; the component contribution is
    `w_i (Sigma w)_i`; dividing by portfolio variance makes the shares sum to 1.
    """
    variance = portfolio_variance(weights, covariance)
    if variance <= 0.0:
        raise ValueError(f"portfolio variance must be positive; got {variance!r}")
    return weights * (covariance @ weights) / variance


def risk_contribution_dispersion(weights: np.ndarray, covariance: np.ndarray) -> float:
    """Largest absolute gap between an asset's risk share and the 1/N target."""
    shares = risk_contribution_shares(weights, covariance)
    return float(np.max(np.abs(shares - 1.0 / len(weights))))


def _solve(
    objective: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_weight: float,
):
    """One deterministic SLSQP solve: equal-weight start, sum-to-one, 0 <= w <= cap."""
    return minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * len(x0),
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0),
                      "jac": lambda w: np.ones_like(w)}],
        options={"maxiter": SOLVER_MAX_ITER, "ftol": SOLVER_TOLERANCE, "disp": False},
    )


def _max_constraint_violation(weights: np.ndarray, max_weight: float) -> float:
    return float(max(
        abs(weights.sum() - 1.0),
        max(0.0, -weights.min()),
        max(0.0, weights.max() - max_weight),
    ))


def _validate_solution(
    result,
    weights: np.ndarray,
    max_weight: float,
    method: str,
    window_end: pd.Timestamp,
) -> np.ndarray:
    """Solver success, finite objective, and the three weight constraints - or raise."""
    where = f"{method} at window ending {window_end}"
    if not result.success:
        raise ValueError(
            f"{method} optimisation failed for the window ending {window_end}: "
            f"status {result.status} - {result.message}"
        )
    if not np.isfinite(result.fun):
        raise ValueError(f"{where}: objective value is not finite ({result.fun!r})")
    if not np.isfinite(weights).all():
        raise ValueError(f"{where}: solver returned non-finite weights")
    if weights.min() < -CONSTRAINT_TOLERANCE:
        raise ValueError(
            f"{where}: solver returned a negative weight ({weights.min():.3e}), "
            "violating the long-only constraint"
        )
    if weights.max() > max_weight + CONSTRAINT_TOLERANCE:
        raise ValueError(
            f"{where}: solver returned weight {weights.max():.6f} above the "
            f"maximum-weight bound {max_weight}"
        )
    if abs(weights.sum() - 1.0) > CONSTRAINT_TOLERANCE:
        raise ValueError(f"{where}: weights sum to {weights.sum()!r}, not 1")
    # Clip float noise at the bounds, then restore the equality constraint.
    cleaned = np.clip(weights, 0.0, max_weight)
    return cleaned / cleaned.sum()


def _reject_unmoved_solution(
    weights: np.ndarray,
    x0: np.ndarray,
    equal_weight_is_optimal: bool,
    method: str,
    window_end: pd.Timestamp,
) -> None:
    """Raise when the solver handed back its equal-weight start without earning it.

    The brief warns that an optimiser on tiny daily covariances can report
    success without moving. Returning the start is legitimate only when equal
    weight really is the solution - e.g. identical variances and correlations,
    or a cap that leaves equal weight as the only feasible point.
    """
    if equal_weight_is_optimal:
        return
    if np.allclose(weights, x0, atol=1e-12):
        raise ValueError(
            f"{method} returned its initial equal-weight guess unchanged for the window "
            f"ending {window_end}, although equal weight is not optimal here - treat this as "
            "a stalled solver, not a solution"
        )


# Neutral values for the fields only Maximum Sharpe fills in. Every record
# carries every key, because `SolverDiagnostics.frame` selects the full column
# list and a missing key would raise. Minimum Variance and Risk Parity keep
# their previous behaviour and simply report "not applicable" here: NaN for the
# expected-return statistics they never estimate, False for the flags, and an
# honest 1 start / 1 candidate, since a single equal-weight solve is exactly
# what they do.
_EXPECTED_RETURN_DEFAULTS: dict = {
    "estimated_annualised_return": float("nan"),
    "estimated_annualised_volatility": float("nan"),
    "estimated_sharpe_ratio": float("nan"),
    "equal_weight_estimated_sharpe_ratio": float("nan"),
    "n_negative_mean_assets": float("nan"),
    # `frame()` adds a `method` column from the backtest result; this is the
    # optimiser's own record of what was REQUESTED, so a row is self-describing
    # even before that join. Different name, so the two never collide.
    "requested_method": "",
    "all_means_non_positive": False,
    "no_positive_feasible_portfolio": False,
    "maximum_feasible_expected_return": float("nan"),
    "used_defensive_fallback": False,
    "fallback_reason": "",
    "n_solver_starts": 1,
    "n_valid_candidates": 1,
    "selected_start_label": "equal weight",
}

# What was actually minimised for this row. `method` records what was REQUESTED;
# these record what ran, so a defensive fallback can never read as a tangency solve.
OBJECTIVE_NEGATIVE_SHARPE = "negative_sharpe"
OBJECTIVE_MINIMUM_VARIANCE_FALLBACK = "minimum_variance_fallback"
OBJECTIVE_BY_METHOD = {
    "Minimum Variance": "minimum_variance",
    "Risk Parity": "risk_contribution_dispersion",
    "Maximum Sharpe": OBJECTIVE_NEGATIVE_SHARPE,
}
# A weight below this is optimiser residue rather than a position.
EFFECTIVE_HOLDING_THRESHOLD = 1e-6


def _diagnostic_record(
    *,
    method: str,
    window_returns: pd.DataFrame,
    cov: CovarianceEstimate,
    weights: np.ndarray,
    x0: np.ndarray,
    result,
    max_weight: float,
    extra: dict | None = None,
) -> dict:
    """Scalar-only diagnostics for one optimiser call.

    `extra` overrides the Maximum-Sharpe-specific defaults; callers that do not
    estimate expected returns leave it out and inherit the neutral values.
    """
    matrix = cov.values()
    n = len(weights)
    record = dict(_EXPECTED_RETURN_DEFAULTS)
    record["requested_method"] = method
    record["objective_used"] = OBJECTIVE_BY_METHOD.get(method, method)
    record.update({
        "window_start": window_returns.index[0],
        "window_end": window_returns.index[-1],
        "n_assets": n,
        "n_window_observations": cov.n_observations,
        "solver_algorithm": SOLVER_ALGORITHM,
        "solver_success": bool(result.success),
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "n_iterations": int(result.nit),
        "objective_value": float(result.fun),
        "portfolio_variance": portfolio_variance(weights, matrix),
        "equal_weight_variance": portfolio_variance(x0, matrix),
        "variance_ratio_vs_equal_weight": (
            portfolio_variance(weights, matrix) / portfolio_variance(x0, matrix)
        ),
        # Dispersion IS the maximum absolute deviation from the 1/N target share.
        "risk_contribution_dispersion": risk_contribution_dispersion(weights, matrix),
        "equal_weight_risk_contribution_dispersion": risk_contribution_dispersion(x0, matrix),
        "cov_condition_number_before": cov.condition_number_before,
        "cov_condition_number_after": cov.condition_number_after,
        "regularisation_lambda": cov.regularisation_lambda,
        "max_constraint_violation": _max_constraint_violation(weights, max_weight),
        "max_weight_bound": float(max_weight),
        "max_weight_active": bool(weights.max() > max_weight - CONSTRAINT_TOLERANCE),
        "n_assets_at_max_weight": int((weights > max_weight - CONSTRAINT_TOLERANCE).sum()),
        "max_weight_observed": float(weights.max()),
        "min_weight_observed": float(weights.min()),
        "max_abs_deviation_from_equal_weight": float(np.max(np.abs(weights - x0))),
        "n_effective_holdings": int((weights > EFFECTIVE_HOLDING_THRESHOLD).sum()),
        "periods_per_year": cov.periods_per_year,
    })
    if extra:
        unknown = set(extra) - set(record)
        if unknown:
            raise KeyError(f"unknown diagnostic field(s): {sorted(unknown)}")
        record.update(extra)
    return record


# ---------------------------------------------------------------------------
# Minimum variance
# ---------------------------------------------------------------------------

def minimum_variance_weights(
    window_returns: pd.DataFrame,
    *,
    max_weight: float = COMBINED_MAX_WEIGHT,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
    diagnostics: SolverDiagnostics | None = None,
) -> pd.Series:
    """Long-only minimum-variance weights, capped at `max_weight`.

    minimise w' Sigma w  s.t.  sum(w) = 1,  0 <= w_i <= max_weight

    Sigma is the annualised sample covariance of the estimation window alone
    (see `prepare_covariance`). The gradient 2 Sigma w is supplied analytically,
    so the solve is deterministic. Before returning, the achieved variance must
    be no worse than the equal-weight benchmark's, up to
    MATERIALITY_TOLERANCE - a "minimum variance" portfolio riskier than the
    naive alternative is a solver failure, not a result.
    """
    cov = prepare_covariance(window_returns, periods_per_year=periods_per_year)
    matrix = cov.values()
    n = matrix.shape[0]
    _check_cap_feasible(n, max_weight)

    x0 = np.full(n, 1.0 / n)
    result = _solve(
        lambda w: portfolio_variance(w, matrix),
        lambda w: 2.0 * (matrix @ w),
        x0,
        max_weight,
    )
    window_end = window_returns.index[-1]
    weights = _validate_solution(result, np.asarray(result.x, dtype=float),
                                max_weight, "minimum variance", window_end)

    achieved = portfolio_variance(weights, matrix)
    benchmark = portfolio_variance(x0, matrix)
    if achieved > benchmark + MATERIALITY_TOLERANCE:
        raise ValueError(
            f"minimum variance at window ending {window_end} produced variance "
            f"{achieved:.8e}, worse than the feasible equal-weight benchmark "
            f"{benchmark:.8e} - rejecting the solve rather than reporting it"
        )
    # Equal weight is genuinely optimal only when it cannot be improved on.
    _reject_unmoved_solution(
        weights, x0,
        equal_weight_is_optimal=cap_forces_equal_weight(n, max_weight)
        or (
            (benchmark - achieved <= MATERIALITY_TOLERANCE)
            and _marginal_variance_spread(x0, matrix) <= MATERIALITY_TOLERANCE
        ),
        method="minimum variance", window_end=window_end,
    )

    if diagnostics is not None:
        diagnostics.add(_diagnostic_record(
            method="Minimum Variance", window_returns=window_returns, cov=cov,
            weights=weights, x0=x0, result=result, max_weight=max_weight,
        ))
    return pd.Series(weights, index=cov.tickers, dtype=float)


def _marginal_variance_spread(weights: np.ndarray, covariance: np.ndarray) -> float:
    """Spread of marginal variances (Sigma w) - zero exactly when equal weight is optimal."""
    marginal = covariance @ weights
    scale = float(np.mean(np.abs(marginal))) or 1.0
    return float((marginal.max() - marginal.min()) / scale)


# ---------------------------------------------------------------------------
# Risk parity
# ---------------------------------------------------------------------------

def risk_parity_weights(
    window_returns: pd.DataFrame,
    *,
    max_weight: float = COMBINED_MAX_WEIGHT,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
    diagnostics: SolverDiagnostics | None = None,
) -> pd.Series:
    """Long-only risk-parity weights: equalise each asset's share of variance.

    With s_i = w_i (Sigma w)_i / (w' Sigma w) and target t = 1/N,

        minimise  sum_i (N * s_i - 1) ** 2   s.t.  sum(w) = 1, 0 <= w_i <= cap

    The N^2 scaling states the objective in units of the target itself, so the
    solver's ftol measures a relative deviation rather than an absolute one
    that is already near zero. The gradient is analytic:

        grad = N^2 * (2 / V) * (d * m + Sigma @ (d * w) - 2 * m * (d . s))

    with m = Sigma w, V = w' Sigma w, d = s - t.

    Before returning, the risk-contribution dispersion must be no worse than
    the equal-weight benchmark's, and strictly better whenever equal weight is
    not already risk parity.
    """
    cov = prepare_covariance(window_returns, periods_per_year=periods_per_year)
    matrix = cov.values()
    n = matrix.shape[0]
    _check_cap_feasible(n, max_weight)
    target = 1.0 / n

    def objective(w: np.ndarray) -> float:
        shares = risk_contribution_shares(w, matrix)
        return float(np.sum((n * shares - 1.0) ** 2))

    def gradient(w: np.ndarray) -> np.ndarray:
        m = matrix @ w
        variance = float(w @ m)
        shares = w * m / variance
        d = shares - target
        return (n ** 2) * (2.0 / variance) * (
            d * m + matrix @ (d * w) - 2.0 * m * float(d @ shares)
        )

    x0 = np.full(n, 1.0 / n)
    result = _solve(objective, gradient, x0, max_weight)
    window_end = window_returns.index[-1]
    weights = _validate_solution(result, np.asarray(result.x, dtype=float),
                                 max_weight, "risk parity", window_end)

    variance = portfolio_variance(weights, matrix)
    if variance <= 0.0:
        raise ValueError(
            f"risk parity at window ending {window_end}: portfolio variance {variance!r} "
            "is not positive"
        )
    shares = risk_contribution_shares(weights, matrix)
    if abs(shares.sum() - 1.0) > CONSTRAINT_TOLERANCE:
        raise ValueError(
            f"risk parity at window ending {window_end}: risk-contribution shares sum to "
            f"{shares.sum()!r}, not 1"
        )

    achieved = float(np.max(np.abs(shares - target)))
    benchmark = risk_contribution_dispersion(x0, matrix)
    if achieved > benchmark + MATERIALITY_TOLERANCE:
        raise ValueError(
            f"risk parity at window ending {window_end} left dispersion {achieved:.8e}, worse "
            f"than the equal-weight benchmark {benchmark:.8e} - rejecting the solve"
        )
    _reject_unmoved_solution(
        weights, x0,
        equal_weight_is_optimal=cap_forces_equal_weight(n, max_weight)
        or benchmark <= MATERIALITY_TOLERANCE,
        method="risk parity", window_end=window_end,
    )

    if diagnostics is not None:
        record = _diagnostic_record(
            method="Risk Parity", window_returns=window_returns, cov=cov,
            weights=weights, x0=x0, result=result, max_weight=max_weight,
        )
        diagnostics.add(record)
    return pd.Series(weights, index=cov.tickers, dtype=float)


# ---------------------------------------------------------------------------
# Maximum Sharpe (mean-variance tangency, long-only and capped)
# ---------------------------------------------------------------------------
#
# This is the only method here that estimates EXPECTED RETURNS, and that is the
# whole difficulty. Sample means over one window carry far more estimation error
# than covariances, so the objective loads on whichever assets were luckiest in
# the window. Two consequences are handled explicitly rather than hidden:
#
#   1. The objective is a ratio, and SLSQP's line search can stall against the
#      cap even when the point it has reached is good. A single equal-weight
#      start is therefore not enough: MAX_SHARPE_STARTS below are tried in a
#      fixed order and only genuinely converged, feasible candidates compete.
#   2. When every estimated return is non-positive the ratio is no longer a
#      sensible objective at all - see MAX_SHARPE_NEGATIVE_RETURN_POLICY.


def annualised_expected_returns(
    window_returns: pd.DataFrame, periods_per_year: int
) -> np.ndarray:
    """Annualised ARITHMETIC mean return per asset, from the window alone.

    Arithmetic rather than geometric because this feeds a mean-variance
    objective, where the mean must be the expectation that pairs with the
    covariance. It is an estimate from one sample, not a forecast.
    """
    if window_returns.shape[1] == 0:
        raise ValueError("cannot estimate expected returns with no assets")
    if window_returns.isna().to_numpy().any():
        raise ValueError(
            "estimation window contains missing returns - expected-return estimation "
            "refuses to guess; the asset should have been excluded as ineligible"
        )
    mu = window_returns.mean().to_numpy(dtype=float) * periods_per_year
    if not np.isfinite(mu).all():
        raise ValueError("expected-return estimate contains non-finite values")
    return mu


def ex_ante_sharpe(weights: np.ndarray, mu: np.ndarray, covariance: np.ndarray) -> float:
    """(w'mu) / sqrt(w' Sigma w) at a zero risk-free rate.

    "Ex ante" because both inputs come from the estimation window: this is what
    the optimiser believed at the rebalance, never what the fund went on to earn.
    """
    variance = portfolio_variance(weights, covariance)
    if variance <= 0.0:
        raise ValueError(f"portfolio variance must be positive; got {variance!r}")
    return float(weights @ mu) / float(np.sqrt(variance))


def _negative_sharpe(weights: np.ndarray, mu: np.ndarray, covariance: np.ndarray) -> float:
    """Objective: minimising this maximises the ex-ante Sharpe ratio."""
    variance = portfolio_variance(weights, covariance)
    if variance <= 0.0:
        return np.inf
    return -float(weights @ mu) / float(np.sqrt(variance))


def _negative_sharpe_gradient(
    weights: np.ndarray, mu: np.ndarray, covariance: np.ndarray
) -> np.ndarray:
    """Analytic gradient of `_negative_sharpe`.

        -mu / sqrt(V) + (w'mu) * (Sigma w) / V**1.5      with V = w' Sigma w
    """
    variance = portfolio_variance(weights, covariance)
    if variance <= 0.0:
        return np.zeros_like(weights)
    expected_return = float(weights @ mu)
    return (-mu / np.sqrt(variance)
            + expected_return * (covariance @ weights) / variance ** 1.5)


def return_oriented_start(mu: np.ndarray, max_weight: float) -> np.ndarray:
    """A feasible corner point: fill the best-ranked assets up to the cap.

    Deterministic, including under ties - `argsort(kind="stable")` keeps the
    panel's own column order as the tie-break. It is the natural opposite of the
    equal-weight start, so the two bracket the search.

    Also the exact maximiser of the linear objective w'mu over the same feasible
    set, which is what `maximum_feasible_expected_return` relies on.

    The cap is checked first: with n * cap < 1 no fully invested long-only
    portfolio exists at all, and the greedy fill would otherwise return a vector
    summing to less than one, which normalisation would then push above the cap.
    """
    n = len(mu)
    _check_cap_feasible(n, max_weight)
    order = np.argsort(-mu, kind="stable")
    weights = np.zeros(n, dtype=float)
    remaining = 1.0
    for index in order:
        take = min(max_weight, remaining)
        weights[index] = take
        remaining -= take
        if remaining <= 0.0:
            break
    # Repeated subtraction leaves the residual a few ulps off, which would then
    # propagate into the blended start. Normalise so every start sums to one.
    return weights / weights.sum()


# Documented, deterministic, feasible starting points, tried in this order. The
# order is also the tie-break: an exact tie keeps the earlier start.
#
# Why seven and not three. SLSQP's line search stalls at status 8 on the ratio
# objective when the solution sits on a cap-pinned vertex, and which start
# escapes is panel-specific: on a 200-panel synthetic sweep sized like the
# Combined universe, a single equal-weight start failed on 70 panels, and no
# single additional start rescued all of them. Every point below is a convex
# combination or a greedy fill, so all are feasible by construction, and the set
# is fixed - nothing here is random or tuned per window.
MAX_SHARPE_STARTS = (
    "equal weight",
    "minimum variance",
    "return oriented",
    "equal weight / return blend",
    "minimum variance / return blend",
    "mostly return",
    "risk-adjusted return oriented",
)
MAX_SHARPE_MULTISTART_NOTE = (
    "deterministic multi-start: the same constrained max-Sharpe objective is solved from "
    f"{len(MAX_SHARPE_STARTS)} fixed feasible starting points ({', '.join(MAX_SHARPE_STARTS)}); "
    "only candidates whose solver converged AND whose weights are finite, long-only, capped, "
    "fully invested and positive-variance are eligible, and the highest ex-ante Sharpe wins"
)
MAX_SHARPE_NEGATIVE_RETURN_POLICY = (
    "the fallback test is CONSTRAINED, not per asset: the greedy cap-fill by expected return is "
    "the exact maximiser of w'mu over {sum(w)=1, 0 <= w <= cap}, so if even that portfolio's "
    "expected excess return is not strictly positive then NO feasible portfolio has one, the "
    "max-Sharpe ratio stops being a usable objective - raising volatility would move a negative "
    "ratio towards zero - and the window falls back to the constrained minimum-variance "
    "solution, flagged as a defensive fallback and never described as an optimised tangency "
    "portfolio. A single positive asset mean is NOT sufficient to avoid the fallback: the cap "
    "can force enough weight into negative-mean assets to sink the whole portfolio"
)
FALLBACK_NO_POSITIVE_FEASIBLE_PORTFOLIO = (
    "no feasible portfolio has a positive estimated excess return under the long-only, "
    "fully invested, capped constraints"
)
# Annualised expected returns are O(1e-1); a "positive" expected return below this
# is float noise around zero, not information. Strictly greater than this is the
# bar for treating the max-Sharpe objective as usable.
POSITIVE_RETURN_TOLERANCE = 1e-12


def maximum_feasible_expected_return(mu: np.ndarray, max_weight: float) -> float:
    """max w'mu over {sum(w) = 1, 0 <= w_i <= cap}.

    A linear objective over a capped simplex, so the optimum is the greedy fill
    of the highest-mean assets up to the cap - exactly `return_oriented_start`.
    No solver is needed and the answer is exact.
    """
    return float(return_oriented_start(mu, max_weight) @ mu)


def _candidate_is_valid(result, weights: np.ndarray, max_weight: float,
                        covariance: np.ndarray) -> bool:
    """Eligibility for the RAW solver candidate. Never raises, never repairs.

    Deliberately separate from `_validate_solution`: that function's job is to
    fail a single-start method loudly, and it must keep doing exactly that for
    Minimum Variance and Risk Parity. Here a failed start is an ordinary event -
    another start may still succeed - so it is reported as False, not raised.

    Passing here is necessary but NOT sufficient: `_clean_candidate` re-checks
    the vector after clipping and renormalising, because those two steps can
    themselves break a constraint.
    """
    if not result.success:
        return False
    if not np.isfinite(result.fun):
        return False
    return _weights_are_feasible(weights, max_weight, covariance)


def _weights_are_feasible(weights: np.ndarray, max_weight: float,
                          covariance: np.ndarray) -> bool:
    """Finite, long-only, capped, fully invested, and positive-variance."""
    if not np.isfinite(weights).all():
        return False
    if weights.min() < -CONSTRAINT_TOLERANCE:
        return False
    if weights.max() > max_weight + CONSTRAINT_TOLERANCE:
        return False
    if abs(weights.sum() - 1.0) > CONSTRAINT_TOLERANCE:
        return False
    return portfolio_variance(weights, covariance) > 0.0


def _clean_candidate(weights: np.ndarray, max_weight: float,
                     covariance: np.ndarray) -> np.ndarray | None:
    """Clip float noise at the bounds, renormalise, then RE-VALIDATE.

    Cleaning is not constraint-preserving. Clipping small negatives up to zero
    and a hair-over-cap weight down to the cap lowers the sum; dividing by that
    smaller sum then inflates every weight, and a weight already sitting at the
    cap can be pushed above it. The repair is therefore only accepted if the
    cleaned vector is itself feasible - otherwise the candidate is rejected and
    another start is used. Returns None rather than raising, because a rejected
    candidate is an ordinary multi-start event.
    """
    cleaned = np.clip(weights, 0.0, max_weight)
    total = float(cleaned.sum())
    if not np.isfinite(total) or total <= 0.0:
        return None
    cleaned = cleaned / total
    if not _weights_are_feasible(cleaned, max_weight, covariance):
        return None
    return cleaned


def maximum_sharpe_weights(
    window_returns: pd.DataFrame,
    *,
    max_weight: float = COMBINED_MAX_WEIGHT,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
    diagnostics: SolverDiagnostics | None = None,
) -> pd.Series:
    """Long-only maximum-Sharpe weights, capped at `max_weight`.

        maximise (w'mu) / sqrt(w' Sigma w)   s.t. sum(w) = 1, 0 <= w_i <= cap

    implemented as minimisation of the negative ratio, with the analytic
    gradient above. `mu` and `Sigma` both come from the estimation window only,
    at a zero risk-free rate, so `mu` is already the excess return.

    Two policies make this method safe to run unattended; both are recorded in
    the diagnostics rather than applied silently:

    * **Multi-start** - see `MAX_SHARPE_MULTISTART_NOTE`. A candidate must have
      converged; being merely feasible, or merely better than equal weight, is
      not enough to accept a failed solve.
    * **Defensive fallback** - see `MAX_SHARPE_NEGATIVE_RETURN_POLICY`.

    For a normal solve the selected ex-ante Sharpe must be at least the feasible
    equal-weight portfolio's, within MATERIALITY_TOLERANCE. The fallback is
    validated as a minimum-variance solve instead, and makes no Sharpe claim.
    """
    cov = prepare_covariance(window_returns, periods_per_year=periods_per_year)
    matrix = cov.values()
    n = matrix.shape[0]
    _check_cap_feasible(n, max_weight)

    mu = annualised_expected_returns(window_returns, periods_per_year)
    window_end = window_returns.index[-1]
    x0 = np.full(n, 1.0 / n)
    equal_weight_sharpe = ex_ante_sharpe(x0, mu, matrix)
    n_negative = int((mu < 0.0).sum())
    # The CONSTRAINED test. `mu.max() <= 0` would be wrong: one asset can have a
    # positive mean while the cap still forces most of the book into negative-mean
    # assets, leaving every feasible portfolio negative.
    best_feasible_return = maximum_feasible_expected_return(mu, max_weight)
    shared = {
        "all_means_non_positive": bool(mu.max() <= 0.0),
        "no_positive_feasible_portfolio": bool(
            best_feasible_return <= POSITIVE_RETURN_TOLERANCE
        ),
        "maximum_feasible_expected_return": best_feasible_return,
    }

    # --- Defensive fallback: the ratio objective is unusable here -----------
    if best_feasible_return <= POSITIVE_RETURN_TOLERANCE:
        fallback_collector = SolverDiagnostics()
        weights = minimum_variance_weights(
            window_returns, max_weight=max_weight, periods_per_year=periods_per_year,
            diagnostics=fallback_collector,
        ).to_numpy(dtype=float)
        if diagnostics is not None:
            # The real minimum-variance solve's own metadata, not an invention.
            mv = fallback_collector.records[0]
            diagnostics.add(_max_sharpe_record(
                window_returns=window_returns, cov=cov, weights=weights, x0=x0,
                result=_SolveOutcome(
                    success=bool(mv["solver_success"]),
                    status=int(mv["solver_status"]),
                    message=("defensive minimum-variance fallback; underlying solver: "
                             f"{mv['solver_message']}"),
                    nit=int(mv["n_iterations"]),
                    objective=float(mv["objective_value"]),
                ),
                max_weight=max_weight, mu=mu, matrix=matrix,
                equal_weight_sharpe=equal_weight_sharpe, n_negative=n_negative,
                n_starts=0, n_valid=0, start_label="minimum variance (fallback)",
                used_fallback=True,
                fallback_reason=FALLBACK_NO_POSITIVE_FEASIBLE_PORTFOLIO,
                objective_used=OBJECTIVE_MINIMUM_VARIANCE_FALLBACK,
                shared=shared,
            ))
        return pd.Series(weights, index=cov.tickers, dtype=float)

    # --- Normal path: deterministic multi-start ----------------------------
    starts = _max_sharpe_start_points(window_returns, mu, matrix, x0, n,
                                      max_weight, periods_per_year)
    best: tuple[str, np.ndarray, object, float] | None = None
    n_valid = 0
    failures: list[str] = []
    for label, start in starts:
        result = _solve(
            lambda w: _negative_sharpe(w, mu, matrix),
            lambda w: _negative_sharpe_gradient(w, mu, matrix),
            start,
            max_weight,
        )
        candidate = np.asarray(result.x, dtype=float)
        if not _candidate_is_valid(result, candidate, max_weight, matrix):
            failures.append(f"{label} (status {result.status}: {result.message})")
            continue
        # Cleaning can itself break a constraint, so the cleaned vector is
        # re-validated rather than trusted.
        cleaned = _clean_candidate(candidate, max_weight, matrix)
        if cleaned is None:
            failures.append(
                f"{label} (converged, but clipping and renormalising broke a constraint)"
            )
            continue
        achieved = ex_ante_sharpe(cleaned, mu, matrix)
        n_valid += 1
        # Strict > keeps the earliest start on an exact tie.
        if best is None or achieved > best[3]:
            best = (label, cleaned, result, achieved)

    if best is None:
        raise ValueError(
            f"maximum Sharpe found no converged solution for the window ending "
            f"{window_end} after {len(starts)} deterministic starts: "
            f"{'; '.join(failures)} - refusing to report a failed solve"
        )

    label, weights, result, achieved = best
    if achieved < equal_weight_sharpe - MATERIALITY_TOLERANCE:
        raise ValueError(
            f"maximum Sharpe at window ending {window_end} selected ex-ante Sharpe "
            f"{achieved:.8e}, worse than the feasible equal-weight benchmark "
            f"{equal_weight_sharpe:.8e} - rejecting the solve rather than reporting it"
        )

    if diagnostics is not None:
        diagnostics.add(_max_sharpe_record(
            window_returns=window_returns, cov=cov, weights=weights, x0=x0,
            result=result, max_weight=max_weight, mu=mu, matrix=matrix,
            equal_weight_sharpe=equal_weight_sharpe, n_negative=n_negative,
            n_starts=len(starts), n_valid=n_valid, start_label=label,
            used_fallback=False, fallback_reason="",
            objective_used=OBJECTIVE_NEGATIVE_SHARPE, shared=shared,
        ))
    return pd.Series(weights, index=cov.tickers, dtype=float)


def _max_sharpe_start_points(
    window_returns: pd.DataFrame, mu: np.ndarray, matrix: np.ndarray,
    x0: np.ndarray, n: int, max_weight: float, periods_per_year: int,
) -> list[tuple[str, np.ndarray]]:
    """The feasible starting points, in the documented fixed order.

    The minimum-variance start is skipped if that solve itself fails: it is a
    convenience start, not a requirement, and its failure must not take the
    max-Sharpe solve down with it.
    """
    return_start = return_oriented_start(mu, max_weight)
    # Rank by each asset's own Sharpe rather than its raw mean: a different
    # ordering, so a different vertex to start from.
    asset_volatility = np.sqrt(np.diag(matrix))
    safe_volatility = np.where(asset_volatility > 0.0, asset_volatility, 1.0)
    risk_adjusted_start = return_oriented_start(mu / safe_volatility, max_weight)

    points: list[tuple[str, np.ndarray]] = [("equal weight", x0)]
    minimum_variance_start = None
    with contextlib.suppress(ValueError):
        minimum_variance_start = minimum_variance_weights(
            window_returns, max_weight=max_weight, periods_per_year=periods_per_year,
        ).to_numpy(dtype=float)
        points.append(("minimum variance", minimum_variance_start))
    points.append(("return oriented", return_start))
    # Convex combinations of feasible points are feasible, so these need no
    # separate check.
    points.append(("equal weight / return blend", 0.5 * (x0 + return_start)))
    if minimum_variance_start is not None:
        points.append(("minimum variance / return blend",
                       0.5 * (minimum_variance_start + return_start)))
    points.append(("mostly return", 0.25 * x0 + 0.75 * return_start))
    points.append(("risk-adjusted return oriented", risk_adjusted_start))
    return points


@dataclass(frozen=True)
class _SolveOutcome:
    """Carries a REAL solve's metadata in the shape `_diagnostic_record` expects.

    Used only by the defensive fallback, and every field is copied from the
    minimum-variance solve that actually ran - success, status, message, and
    iteration count included. Nothing here is invented: an earlier version
    reported `nit=0` and a fixed status, which published solver metadata that
    never happened.
    """

    objective: float
    success: bool
    status: int
    message: str
    nit: int

    @property
    def fun(self) -> float:
        return self.objective


def _max_sharpe_record(
    *, window_returns: pd.DataFrame, cov: CovarianceEstimate, weights: np.ndarray,
    x0: np.ndarray, result, max_weight: float, mu: np.ndarray, matrix: np.ndarray,
    equal_weight_sharpe: float, n_negative: int, n_starts: int, n_valid: int,
    start_label: str, used_fallback: bool, fallback_reason: str,
    objective_used: str, shared: dict,
) -> dict:
    """One diagnostics row for a Maximum Sharpe window.

    `method` stays "Maximum Sharpe" because that is what was requested;
    `objective_used` says what was actually optimised, so a fallback row is
    never mistaken for a tangency solve.
    """
    variance = portfolio_variance(weights, matrix)
    return _diagnostic_record(
        method="Maximum Sharpe", window_returns=window_returns, cov=cov,
        weights=weights, x0=x0, result=result, max_weight=max_weight,
        extra={
            "estimated_annualised_return": float(weights @ mu),
            "estimated_annualised_volatility": float(np.sqrt(variance)),
            "estimated_sharpe_ratio": float(weights @ mu) / float(np.sqrt(variance)),
            "equal_weight_estimated_sharpe_ratio": equal_weight_sharpe,
            "n_negative_mean_assets": n_negative,
            "used_defensive_fallback": used_fallback,
            "fallback_reason": fallback_reason,
            "n_solver_starts": n_starts,
            "n_valid_candidates": n_valid,
            "selected_start_label": start_label,
            "objective_used": objective_used,
            **shared,
        },
    )


# ---------------------------------------------------------------------------
# Weight-function factories: bind the configuration, keep the engine's
# (window_returns) -> Series contract
# ---------------------------------------------------------------------------

def minimum_variance(
    *,
    max_weight: float = COMBINED_MAX_WEIGHT,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
    diagnostics: SolverDiagnostics | None = None,
) -> WeightFn:
    """A `weight_fn` for `walk_forward_backtest` with the cap bound in."""
    def weight_fn(window_returns: pd.DataFrame) -> pd.Series:
        return minimum_variance_weights(
            window_returns, max_weight=max_weight,
            periods_per_year=periods_per_year, diagnostics=diagnostics,
        )
    weight_fn.__name__ = "minimum_variance_weights"
    return weight_fn


def risk_parity(
    *,
    max_weight: float = COMBINED_MAX_WEIGHT,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
    diagnostics: SolverDiagnostics | None = None,
) -> WeightFn:
    """A `weight_fn` for `walk_forward_backtest` with the cap bound in."""
    def weight_fn(window_returns: pd.DataFrame) -> pd.Series:
        return risk_parity_weights(
            window_returns, max_weight=max_weight,
            periods_per_year=periods_per_year, diagnostics=diagnostics,
        )
    weight_fn.__name__ = "risk_parity_weights"
    return weight_fn


def maximum_sharpe(
    *,
    max_weight: float = COMBINED_MAX_WEIGHT,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
    diagnostics: SolverDiagnostics | None = None,
) -> WeightFn:
    """A `weight_fn` for `walk_forward_backtest` with the cap bound in.

    Not wired into `scripts/run_part_b.py` yet: the method exists and is tested,
    but no published fund uses it.
    """
    def weight_fn(window_returns: pd.DataFrame) -> pd.Series:
        return maximum_sharpe_weights(
            window_returns, max_weight=max_weight,
            periods_per_year=periods_per_year, diagnostics=diagnostics,
        )
    weight_fn.__name__ = "maximum_sharpe_weights"
    return weight_fn


# ---------------------------------------------------------------------------
# Timeline helpers
# ---------------------------------------------------------------------------

def month_start_rebalance_dates(
    index: pd.DatetimeIndex,
    window: int = DEFAULT_ESTIMATION_WINDOW,
) -> pd.DatetimeIndex:
    """First observed trading day of each month that has `window` prior observations.

    Monthly by construction: one date per calendar month present in the index.
    The `window` filter is what makes the first of them the first live date -
    earlier months cannot be traded because their estimation window would be
    incomplete.
    """
    index = pd.DatetimeIndex(index)
    positions = np.arange(len(index))
    first_of_month = (
        pd.DataFrame({"pos": positions}, index=index)
        .groupby(index.to_period("M"))["pos"]
        .min()
    )
    eligible = first_of_month[first_of_month >= window]
    return pd.DatetimeIndex(index[eligible.to_numpy()])


def _validate_panel(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns must be indexed by a DatetimeIndex of trading dates")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("returns index must be sorted in increasing date order")
    if returns.index.has_duplicates:
        raise ValueError("returns index must contain unique dates")
    if returns.columns.has_duplicates:
        raise ValueError("returns columns must be unique tickers")
    if returns.shape[1] == 0:
        raise ValueError("returns must contain at least one asset column")
    return returns.astype(float)


def _check_weight_values(values: pd.Series, rebalance_date: pd.Timestamp, stage: str) -> pd.Series:
    """Finite, long-only, sums to one - or raise.

    Float noise below `WEIGHT_SUM_TOLERANCE` is renormalised; a genuinely wrong
    weight vector raises instead of being quietly rescaled into looking valid.
    """
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(
            f"weights contain NaN or inf ({stage}, rebalance {rebalance_date})"
        )
    if (values < -NEGATIVE_WEIGHT_TOLERANCE).any():
        raise ValueError(
            f"weights must be long-only; got a negative weight "
            f"({stage}, rebalance {rebalance_date})"
        )
    total = float(values.sum())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(
            f"weights must sum to 1; got {total!r} ({stage}, rebalance {rebalance_date})"
        )
    values = values.clip(lower=0.0)
    return values / float(values.sum())


def _validate_weights(
    weights: pd.Series,
    rebalance_date: pd.Timestamp,
    universe: pd.Index,
) -> pd.Series:
    """Validate a weight function's output and expand it to the full strategy universe.

    Checked twice, deliberately: once on what the weight function returned, and
    again on the full-universe vector after ineligible assets are filled with
    0.0, so a reindex can never smuggle in a vector that no longer sums to one.
    A ticker the strategy panel does not contain is an error, not something to
    drop silently.
    """
    if not isinstance(weights, pd.Series):
        raise TypeError(f"weight function must return a pd.Series (rebalance {rebalance_date})")
    if weights.empty:
        raise ValueError(f"weight function returned no weights (rebalance {rebalance_date})")
    if weights.index.has_duplicates:
        raise ValueError(f"weight function returned duplicate tickers (rebalance {rebalance_date})")

    unknown = [t for t in weights.index if t not in set(universe)]
    if unknown:
        raise ValueError(
            f"weight function returned unknown ticker(s) {sorted(map(str, unknown))} that are "
            f"not in the strategy universe (rebalance {rebalance_date})"
        )

    values = _check_weight_values(weights.astype(float), rebalance_date, "weight function output")
    full = values.reindex(universe).fillna(0.0)
    return _check_weight_values(full, rebalance_date, "full-universe target")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BacktestResult:
    """Everything one fund's walk-forward backtest produced.

    daily
        Indexed by live date: daily_return, growth_of_1, drawdown,
        rebalance_date (the most recent rebalance in force), n_assets.
    daily_weights
        Live date x asset BEGINNING-OF-DAY weights - the weights that earned
        that date's return. Reset to target on rebalance dates, drifted
        otherwise. Kept in memory for auditing; the CSV artifact holds the
        target weights per rebalance.
    weights
        Long format, one row per (rebalance, ticker) for EVERY asset in the
        strategy universe - not only the eligible ones: target_weight,
        pre_rebalance_weight, is_eligible, window_start, window_end,
        rebalance_turnover. An asset sold because it became ineligible appears
        with target_weight 0.0 and its pre-trade weight, so turnover
        reconstructs exactly from these rows.
    rebalances
        One row per rebalance: window bounds, observation count, eligible
        assets, weight-sum, min/max weight across the eligible assets, turnover.
    """

    fund_name: str
    asset_family: str
    method: str
    daily: pd.DataFrame
    daily_weights: pd.DataFrame
    weights: pd.DataFrame
    rebalances: pd.DataFrame
    first_live_date: pd.Timestamp
    last_live_date: pd.Timestamp
    estimation_window: int
    periods_per_year: int

    @property
    def daily_returns(self) -> pd.Series:
        return self.daily["daily_return"]

    @property
    def latest_target_weights(self) -> pd.Series:
        """Target weights from the most recent rebalance - the fund's current holdings."""
        latest = self.rebalances["rebalance_date"].max()
        rows = self.weights[self.weights["rebalance_date"] == latest]
        return rows.set_index("ticker")["target_weight"]


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

def walk_forward_backtest(
    returns: pd.DataFrame,
    weight_fn: WeightFn,
    *,
    fund_name: str,
    asset_family: str,
    method: str,
    window: int = DEFAULT_ESTIMATION_WINDOW,
    periods_per_year: int = COMBINED_PERIODS_PER_YEAR,
) -> BacktestResult:
    """Run a walk-forward out-of-sample backtest of `weight_fn` over `returns`.

    See the module docstring for the timing convention. `weight_fn` is handed
    `returns.iloc[pos - window : pos]` restricted to the assets that have a
    complete history over that window, so it is structurally incapable of
    seeing the live date it is forming weights for, or any date after it.

    Asset eligibility is decided from the estimation window alone (complete
    returns over the window). If a live-date return is missing for an asset the
    portfolio actually holds, the backtest RAISES - a fabricated 0 would
    silently understate that day's move. A missing return for an asset with
    exactly zero weight is harmless and ignored.
    """
    returns = _validate_panel(returns)
    if window < 2:
        raise ValueError("window must be at least 2 observations")

    index = returns.index
    rebalance_dates = month_start_rebalance_dates(index, window=window)
    if len(rebalance_dates) == 0:
        raise ValueError(
            f"no rebalance date has {window} prior observations - the panel "
            f"({len(index)} dates) is too short for this estimation window"
        )
    rebalance_positions = {index.get_loc(d) for d in rebalance_dates}

    first_live_pos = int(min(rebalance_positions))
    columns = returns.columns

    daily_rows: list[dict] = []
    daily_weight_rows: list[pd.Series] = []
    weight_rows: list[dict] = []
    rebalance_rows: list[dict] = []

    beginning_of_day = pd.Series(0.0, index=columns, dtype=float)
    current_rebalance_date: pd.Timestamp | None = None

    for pos in range(first_live_pos, len(index)):
        date = index[pos]

        if pos in rebalance_positions:
            window_slice = returns.iloc[pos - window:pos]
            eligible = window_slice.columns[window_slice.notna().all(axis=0)]
            if len(eligible) == 0:
                raise ValueError(
                    f"no asset has a complete {window}-observation history before {date.date()}"
                )
            # Validated on the weight function's own output and again on the
            # full-universe vector it is expanded to.
            target = _validate_weights(weight_fn(window_slice[eligible]), date, columns)

            has_prior_portfolio = current_rebalance_date is not None
            pre_rebalance = beginning_of_day.copy() if has_prior_portfolio else None
            # Turnover spans the FULL universe, so an asset traded to zero
            # because it lost eligibility is counted like any other trade.
            turnover = (
                0.5 * float((target - pre_rebalance).abs().sum())
                if has_prior_portfolio
                else 0.0
            )

            beginning_of_day = target
            current_rebalance_date = date

            eligible_set = set(eligible)
            for ticker in columns:
                weight_rows.append({
                    "rebalance_date": date,
                    "window_start": index[pos - window],
                    "window_end": index[pos - 1],
                    "ticker": ticker,
                    "target_weight": float(target[ticker]),
                    "pre_rebalance_weight": (
                        float(pre_rebalance[ticker]) if pre_rebalance is not None else np.nan
                    ),
                    "is_eligible": ticker in eligible_set,
                    "rebalance_turnover": turnover,
                })
            rebalance_rows.append({
                "rebalance_date": date,
                "window_start": index[pos - window],
                "window_end": index[pos - 1],
                "n_window_observations": len(window_slice),
                "n_eligible_assets": len(eligible),
                "weight_sum": float(target.sum()),
                "min_target_weight": float(target[eligible].min()),
                "max_target_weight": float(target[eligible].max()),
                "turnover": turnover,
                "has_prior_portfolio": has_prior_portfolio,
            })

        period_returns = returns.iloc[pos]
        held_and_missing = period_returns.index[
            period_returns.isna() & (beginning_of_day > 0)
        ]
        if len(held_and_missing):
            raise ValueError(
                f"missing live return on {date.date()} for held asset(s) "
                f"{sorted(map(str, held_and_missing))} - the backtest will not substitute a "
                "zero return for a position it holds; fix the panel or make the asset ineligible"
            )
        # Safe now: only zero-weight assets can still be NaN, and they
        # contribute nothing to the return or to the drift.
        period_returns = period_returns.fillna(0.0)

        portfolio_return = float((beginning_of_day * period_returns).sum())
        daily_weight_rows.append(beginning_of_day.rename(date))
        daily_rows.append({
            "date": date,
            "daily_return": portfolio_return,
            "rebalance_date": current_rebalance_date,
            "n_assets": int((beginning_of_day > 0).sum()),
        })

        # Drift into the next day: today's weights grow with today's returns.
        grown = beginning_of_day * (1.0 + period_returns)
        total = float(grown.sum())
        if total <= 0.0:
            raise ValueError(f"portfolio value hit zero or below on {date.date()}")
        beginning_of_day = grown / total

    daily = pd.DataFrame(daily_rows).set_index("date")
    # The same two helpers the metrics use, so the artifact and the fact-sheet
    # numbers cannot drift apart.
    daily["growth_of_1"] = growth_of_one(daily["daily_return"])
    daily["drawdown"] = drawdown_series(daily["growth_of_1"])
    daily = daily[["daily_return", "growth_of_1", "drawdown", "rebalance_date", "n_assets"]]

    return BacktestResult(
        fund_name=fund_name,
        asset_family=asset_family,
        method=method,
        daily=daily,
        daily_weights=pd.DataFrame(daily_weight_rows),
        weights=pd.DataFrame(weight_rows),
        rebalances=pd.DataFrame(rebalance_rows),
        first_live_date=index[first_live_pos],
        last_live_date=index[-1],
        estimation_window=window,
        periods_per_year=periods_per_year,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def growth_of_one(daily_returns: pd.Series) -> pd.Series:
    """cumprod(1 + r)."""
    return (1.0 + daily_returns.astype(float)).cumprod()


def drawdown_series(growth: pd.Series) -> pd.Series:
    """growth / max(1.0, cummax(growth)) - 1.

    The high-water mark starts at the investor's initial wealth of 1.0, so a
    fund that loses money on its first live day is immediately in drawdown. A
    peak-only `cummax` would report 0 there, implying the investor had never
    been down.
    """
    running_peak = growth.cummax().clip(lower=1.0)
    return growth / running_peak - 1.0


def annualised_geometric_return(daily_returns: pd.Series, periods_per_year: int) -> float:
    """prod(1 + r) ** (periods_per_year / n) - 1. Not the arithmetic mean."""
    r = daily_returns.dropna().astype(float)
    if len(r) == 0:
        return float("nan")
    return float((1.0 + r).prod() ** (periods_per_year / len(r)) - 1.0)


def annualised_volatility(daily_returns: pd.Series, periods_per_year: int) -> float:
    """Sample standard deviation (ddof=1) scaled by sqrt(periods_per_year)."""
    r = daily_returns.dropna().astype(float)
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def daily_risk_free_rate(annual_risk_free_rate: float, periods_per_year: int) -> float:
    """Convert an ANNUAL risk-free rate to the daily frequency: (1 + rf) ** (1/P) - 1.

    Compounded, not divided, so the daily rate reinvested over P periods
    reproduces the annual rate exactly. Annual and daily units are never mixed:
    `sharpe_ratio` takes the annual rate and converts it here before
    subtracting anything from a daily return series.
    """
    return (1.0 + annual_risk_free_rate) ** (1.0 / periods_per_year) - 1.0


def sharpe_ratio(
    daily_returns: pd.Series,
    periods_per_year: int,
    annual_risk_free_rate: float = RISK_FREE_RATE,
) -> float:
    """Conventional Sharpe: sqrt(P) * mean(r - rf_daily) / std(r, ddof=1).

    The arithmetic mean excess return over the sample standard deviation - the
    standard risk-adjusted statistic, deliberately NOT built from the
    annualised geometric return that the fact sheet reports separately. With
    the assumed 0 risk-free rate, `rf_daily` is 0 and excess returns equal
    fund returns.
    """
    r = daily_returns.dropna().astype(float)
    if len(r) < 2:
        return float("nan")
    stdev = float(r.std(ddof=1))
    if stdev == 0.0 or not np.isfinite(stdev):
        return float("nan")
    rf_daily = daily_risk_free_rate(annual_risk_free_rate, periods_per_year)
    return float(np.sqrt(periods_per_year) * (r - rf_daily).mean() / stdev)


def max_drawdown(daily_returns: pd.Series) -> float:
    """Most negative value of the drawdown series, measured against initial wealth 1.0."""
    r = daily_returns.dropna().astype(float)
    if len(r) == 0:
        return float("nan")
    return float(drawdown_series(growth_of_one(r)).min())


def metrics_from_returns(daily_returns: pd.Series, periods_per_year: int) -> dict:
    """The four headline statistics, computed from a return series alone."""
    return {
        "n_live_observations": int(daily_returns.dropna().shape[0]),
        "annualised_return": annualised_geometric_return(daily_returns, periods_per_year),
        "annualised_volatility": annualised_volatility(daily_returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(daily_returns, periods_per_year),
        "max_drawdown": max_drawdown(daily_returns),
        "final_growth_of_1": float(growth_of_one(daily_returns.dropna()).iloc[-1]),
    }


def performance_metrics(result: BacktestResult) -> dict:
    """Fact-sheet metrics for one fund, with the assumptions stated alongside them.

    Turnover statistics cover the rebalances that had a prior portfolio to
    trade out of; inception is excluded, because its 0.0 is a definition, not
    a measurement.
    """
    traded = result.rebalances[result.rebalances["has_prior_portfolio"]]
    return {
        "fund_name": result.fund_name,
        "asset_family": result.asset_family,
        "method": result.method,
        "live_start_date": result.first_live_date,
        "live_end_date": result.last_live_date,
        **metrics_from_returns(result.daily_returns, result.periods_per_year),
        "periods_per_year": result.periods_per_year,
        "estimation_window_days": result.estimation_window,
        "rebalance_frequency": REBALANCE_FREQUENCY,
        "rebalance_convention": REBALANCE_CONVENTION,
        "n_rebalances": len(result.rebalances),
        "risk_free_rate": RISK_FREE_RATE,
        "transaction_cost_assumption": TRANSACTION_COST_ASSUMPTION,
        "average_turnover": float(traded["turnover"].mean()) if len(traded) else float("nan"),
        "max_turnover": float(traded["turnover"].max()) if len(traded) else float("nan"),
        "n_turnover_rebalances": len(traded),
        "turnover_definition": TURNOVER_DEFINITION,
        "return_definition": RETURN_DEFINITION,
        "volatility_definition": VOLATILITY_DEFINITION,
        "sharpe_definition": SHARPE_DEFINITION,
        "drawdown_definition": DRAWDOWN_DEFINITION,
    }


# ---------------------------------------------------------------------------
# Long-format artifacts (append-safe across funds and methods)
# ---------------------------------------------------------------------------

FUND_RETURNS_COLUMNS = [
    "fund_name", "asset_family", "method", "date",
    "daily_return", "growth_of_1", "drawdown", "rebalance_date", "n_assets",
]
FUND_WEIGHTS_COLUMNS = [
    "fund_name", "asset_family", "method", "rebalance_date",
    "window_start", "window_end", "ticker", "target_weight",
    "pre_rebalance_weight", "is_eligible", "rebalance_turnover", "is_latest_rebalance",
]
# Scalars only - no covariance matrices in a CSV.
OPTIMISER_DIAGNOSTICS_COLUMNS = [
    "fund_name", "asset_family", "method", "rebalance_date",
    "window_start", "window_end", "n_assets", "n_window_observations",
    "solver_algorithm", "solver_success", "solver_status", "solver_message", "n_iterations",
    "objective_value", "portfolio_variance", "equal_weight_variance",
    "variance_ratio_vs_equal_weight", "risk_contribution_dispersion",
    "equal_weight_risk_contribution_dispersion",
    "cov_condition_number_before", "cov_condition_number_after", "regularisation_lambda",
    "max_constraint_violation", "max_weight_bound", "max_weight_active",
    "n_assets_at_max_weight", "max_weight_observed", "min_weight_observed",
    "max_abs_deviation_from_equal_weight", "n_effective_holdings", "periods_per_year",
    # Appended, never reordered: Maximum Sharpe fills these in and the other two
    # methods carry the neutral defaults in `_EXPECTED_RETURN_DEFAULTS`, so an
    # existing reader that selects by name is unaffected.
    "estimated_annualised_return", "estimated_annualised_volatility",
    "estimated_sharpe_ratio", "equal_weight_estimated_sharpe_ratio",
    "n_negative_mean_assets", "requested_method", "all_means_non_positive",
    "no_positive_feasible_portfolio", "maximum_feasible_expected_return",
    "used_defensive_fallback", "fallback_reason", "objective_used",
    "n_solver_starts", "n_valid_candidates", "selected_start_label",
]


def fund_returns_frame(result: BacktestResult) -> pd.DataFrame:
    """One row per (fund, live date). Concatenate across funds before writing."""
    df = result.daily.reset_index()
    df.insert(0, "method", result.method)
    df.insert(0, "asset_family", result.asset_family)
    df.insert(0, "fund_name", result.fund_name)
    return df[FUND_RETURNS_COLUMNS]


def fund_weights_frame(result: BacktestResult) -> pd.DataFrame:
    """One row per (fund, rebalance, ticker), flagging the current holdings."""
    df = result.weights.copy()
    latest = df["rebalance_date"].max()
    df["is_latest_rebalance"] = df["rebalance_date"] == latest
    df.insert(0, "method", result.method)
    df.insert(0, "asset_family", result.asset_family)
    df.insert(0, "fund_name", result.fund_name)
    return df[FUND_WEIGHTS_COLUMNS]


def metrics_frame(metrics: dict) -> pd.DataFrame:
    """One row per fund."""
    return pd.DataFrame([metrics])


__all__ = [
    "COMBINED_MAX_WEIGHT",
    "COMBINED_PERIODS_PER_YEAR",
    "COVARIANCE_SCALING_NOTE",
    "CRYPTO_ESTIMATION_WINDOW",
    "CRYPTO_MAX_WEIGHT",
    "CRYPTO_PERIODS_PER_YEAR",
    "DEFAULT_ESTIMATION_WINDOW",
    "EFFECTIVE_HOLDING_THRESHOLD",
    "EQUITY_ESTIMATION_WINDOW",
    "EQUITY_MAX_WEIGHT",
    "EQUITY_PERIODS_PER_YEAR",
    "FALLBACK_NO_POSITIVE_FEASIBLE_PORTFOLIO",
    "FUND_RETURNS_COLUMNS",
    "FUND_WEIGHTS_COLUMNS",
    "MAX_SHARPE_MULTISTART_NOTE",
    "MAX_SHARPE_NEGATIVE_RETURN_POLICY",
    "MAX_SHARPE_STARTS",
    "OBJECTIVE_BY_METHOD",
    "OBJECTIVE_MINIMUM_VARIANCE_FALLBACK",
    "OBJECTIVE_NEGATIVE_SHARPE",
    "OPTIMISER_DIAGNOSTICS_COLUMNS",
    "POSITIVE_RETURN_TOLERANCE",
    "REBALANCE_CONVENTION",
    "RISK_FREE_RATE",
    "SOLVER_ALGORITHM",
    "SOLVER_MAX_ITER",
    "SOLVER_TOLERANCE",
    "BacktestResult",
    "CovarianceEstimate",
    "SolverDiagnostics",
    "annualised_expected_returns",
    "annualised_geometric_return",
    "annualised_volatility",
    "cap_forces_equal_weight",
    "daily_risk_free_rate",
    "drawdown_series",
    "equal_weight",
    "ex_ante_sharpe",
    "fund_returns_frame",
    "fund_weights_frame",
    "growth_of_one",
    "max_drawdown",
    "maximum_feasible_expected_return",
    "maximum_sharpe",
    "maximum_sharpe_weights",
    "metrics_frame",
    "metrics_from_returns",
    "minimum_variance",
    "minimum_variance_weights",
    "month_start_rebalance_dates",
    "performance_metrics",
    "portfolio_variance",
    "prepare_covariance",
    "return_oriented_start",
    "risk_contribution_dispersion",
    "risk_contribution_shares",
    "risk_parity",
    "risk_parity_weights",
    "sharpe_ratio",
    "walk_forward_backtest",
]
