"""Station 3 extension - a look-ahead-safe sentiment tilt on Equity Risk Parity.

The fund
--------
`Equity Risk Parity + Sentiment` differs from the reviewed `Equity Risk Parity`
fund in exactly one way: at each existing monthly rebalance the base risk-parity
weights are multiplied by a sector sentiment factor and renormalised. Same
universe, same eligibility, same 252-observation estimation window, same
rebalance dates, same drift accounting between rebalances.

The equation
------------
For ticker i in sector s at rebalance date t:

    signal_s(t)   = mean of the trailing 20 observed equity trading days of
                    lagged_sentiment_index for sector s, ending on or before t
    rank_s(t)     = 2 * (rank(signal_s) - 1) / (S - 1) - 1        in [-1, 1]
    untilted_i    = risk_parity_weights(returns strictly before t)
    tilted_i      = untilted_i * (1 + TILT_STRENGTH * rank_s(t))
    weight_i      = tilted_i / sum_j(tilted_j)

with TILT_STRENGTH = 0.25 - a 25% MULTIPLICATIVE tilt, not a 25-percentage-point
reallocation. The best-ranked sector's names are scaled by 1.25, the worst by
0.75, and the middle of the cross-section barely moves.

Why the timing is safe
----------------------
`lagged_sentiment_index` at date d already equals the RAW sector index from the
previous observed equity trading date. The signal window ends on or before t, so
the newest raw sentiment inside the signal is dated at or before the trading day
BEFORE t. A Saturday or Monday headline aligned to Monday can therefore first
influence Tuesday's decision, never Monday's. `same_day_raw_sentiment_used` is
computed per rebalance and must be False everywhere.

`headline_count`, `tickers_with_news`, and `coverage_rate` in the sentiment
artifact describe the SAME date's raw news, so this module never reads them. A
coverage filter would need its own explicitly lagged measure first.

What this is not
----------------
A tilt whose strength was chosen before looking at the outcome, evaluated on one
sample. `fusion_sensitivity` re-runs it at other strengths for robustness only -
0.25 stays the declared specification whatever the realised numbers say.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import portfolios

# A 25% multiplicative tilt, fixed ex ante and never tuned on the realised path.
TILT_STRENGTH = 0.25
# Trailing observed equity trading days of the LAGGED index averaged per sector.
SIGNAL_WINDOW = 20
# Strengths re-run for robustness only. 0.00 must reproduce the base fund.
SENSITIVITY_STRENGTHS = (0.00, 0.10, 0.25, 0.50)

SIGNAL_COLUMN = "lagged_sentiment_index"
CONTEMPORANEOUS_COLUMNS = ("headline_count", "tickers_with_news", "coverage_rate")

FUSION_EQUATION = (
    "weight_i = base_i * (1 + 0.25 * sector_rank_i) / sum_j(base_j * (1 + 0.25 * sector_rank_j)), "
    "where base = risk_parity_weights(252 returns strictly before t, max_weight 0.10) and "
    "sector_rank in [-1, 1] is the centred cross-sectional rank of the trailing 20-day mean of "
    "lagged_sentiment_index ending on or before t"
)
FUSION_TIMING_NOTE = (
    "lagged_sentiment_index at date d holds the raw sector index from the previous observed "
    "equity trading date, and the signal window ends on or before the rebalance date, so the "
    "newest raw sentiment used is dated at or before the trading day before the rebalance"
)

FUSION_DIAGNOSTICS_COLUMNS = [
    "fund_name", "asset_family", "method", "rebalance_date",
    "return_window_start", "return_window_end",
    "signal_window_start", "signal_window_end", "signal_observations",
    "minimum_sector_signal", "maximum_sector_signal",
    "minimum_sector_rank", "maximum_sector_rank", "maximum_absolute_sector_rank",
    "tilt_strength", "base_max_weight", "tilted_max_weight", "max_weight_bound",
    "active_share_vs_base", "base_to_tilt_turnover", "weight_sum",
    "latest_raw_sentiment_date", "same_day_raw_sentiment_used",
]

COMPARISON_METRICS = [
    ("annualised_return", "higher"),
    ("annualised_volatility", "lower"),
    ("sharpe_ratio", "higher"),
    ("max_drawdown", "higher"),          # less negative is better
    ("final_growth_of_1", "higher"),
    ("average_turnover", "lower"),
    ("max_turnover", "lower"),
]


# ---------------------------------------------------------------------------
# 1. Tradable signal
# ---------------------------------------------------------------------------

def prepare_signal_frame(sector_index: pd.DataFrame) -> pd.DataFrame:
    """Validate the sector index and pivot the LAGGED column to date x sector.

    Only `lagged_sentiment_index` survives: `raw_sentiment_index` is the same
    day's news and would be look-ahead if traded on, and the coverage columns
    are contemporaneous too.

    The first observed date has no lagged value for any sector (nothing precedes
    it), so that leading all-missing row is dropped and the frame must be
    complete afterwards - a gap in the middle raises rather than being filled.
    """
    required = {"date", "sector", SIGNAL_COLUMN}
    missing = required - set(sector_index.columns)
    if missing:
        raise ValueError(f"sector index is missing required column(s): {sorted(missing)}")
    if sector_index.duplicated(["date", "sector"]).any():
        raise ValueError("sector index has duplicate (date, sector) rows")

    wide = sector_index.pivot(index="date", columns="sector", values=SIGNAL_COLUMN).sort_index()
    if wide.shape[1] == 0:
        raise ValueError("sector index contains no sectors")

    leading = wide.isna().all(axis=1)
    if leading.any():
        first_valid = int(np.argmax(~leading.to_numpy()))
        wide = wide.iloc[first_valid:]
    if wide.isna().to_numpy().any():
        gaps = wide.index[wide.isna().any(axis=1)]
        raise ValueError(
            f"{len(gaps)} date(s) have a missing lagged sentiment value for at least one "
            f"sector, e.g. {[str(d.date()) for d in gaps[:3]]}; refusing to fill them"
        )
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError("lagged sentiment contains non-finite values")
    return wide


def sector_signal_at(
    signal_wide: pd.DataFrame,
    rebalance_date: pd.Timestamp,
    window: int = SIGNAL_WINDOW,
) -> tuple[pd.Series, dict]:
    """Mean lagged sentiment per sector over the trailing `window` dates up to t.

    Every observation used is dated ON OR BEFORE `rebalance_date`; because each
    is itself a one-day-lagged value, no raw sentiment dated t enters. Raises
    when fewer than `window` observations exist rather than quietly shortening
    the window or reaching forward.

    Returns the per-sector means and a metadata dict describing the window,
    including `latest_raw_sentiment_date` - the trading date whose raw index is
    the newest one represented in the signal.
    """
    rebalance_date = pd.Timestamp(rebalance_date)
    available = signal_wide.loc[signal_wide.index <= rebalance_date]
    if len(available) < window:
        raise ValueError(
            f"insufficient lagged-sentiment history for {rebalance_date.date()}: "
            f"{len(available)} observation(s) on or before it, need {window}"
        )

    used = available.tail(window)
    if used.index.max() > rebalance_date:
        raise AssertionError("signal window reached past the rebalance date")
    if not np.isfinite(used.to_numpy()).all():
        raise ValueError(f"non-finite lagged sentiment inside the window ending {used.index.max()}")

    # The newest raw index inside the signal sits one observed date before the
    # window's last date, because every value in the window is already lagged.
    end_position = signal_wide.index.get_loc(used.index[-1])
    latest_raw_date = (
        signal_wide.index[end_position - 1] if end_position >= 1 else pd.NaT
    )
    meta = {
        "signal_window_start": used.index[0],
        "signal_window_end": used.index[-1],
        "signal_observations": len(used),
        "latest_raw_sentiment_date": latest_raw_date,
        "same_day_raw_sentiment_used": bool(
            pd.notna(latest_raw_date) and latest_raw_date >= rebalance_date
        ),
    }
    return used.mean(axis=0), meta


def centred_rank_scores(sector_signal: pd.Series) -> pd.Series:
    """Cross-sectional centred rank in [-1, 1], deterministic under ties.

    `rank(method="average")` on a sector-sorted Series gives ties the same
    average rank, so the mapping is deterministic and order-independent. The
    scale is `2*(rank - 1)/(S - 1) - 1`, so the weakest sector scores -1, the
    strongest +1, and the cross-section is centred on 0.

    If every sector carries the same signal there is no cross-sectional
    information, and all scores are exactly 0 - the base portfolio is then left
    untouched by construction.
    """
    signal = sector_signal.sort_index()
    if signal.empty:
        raise ValueError("sector signal is empty")
    if not np.isfinite(signal.to_numpy()).all():
        raise ValueError("sector signal contains non-finite values")

    n_sectors = len(signal)
    if n_sectors == 1 or signal.nunique() == 1:
        return pd.Series(0.0, index=signal.index, dtype=float)

    ranks = signal.rank(method="average")
    scores = 2.0 * (ranks - 1.0) / (n_sectors - 1.0) - 1.0
    if scores.abs().max() > 1.0 + 1e-12:
        raise AssertionError("centred rank scores escaped [-1, 1]")
    return scores.astype(float)


def map_sector_scores_to_tickers(
    sector_scores: pd.Series,
    sector_map: pd.Series,
    tickers: pd.Index | None = None,
) -> pd.Series:
    """Broadcast each sector's score to its tickers via the fixed sector map."""
    universe = pd.Index(sector_map.index if tickers is None else tickers)
    sectors = sector_map.reindex(universe)
    if sectors.isna().any():
        unmapped = sorted(sectors[sectors.isna()].index)
        raise ValueError(f"sector_map does not cover ticker(s): {unmapped}")

    unknown = sorted(set(sectors) - set(sector_scores.index))
    if unknown:
        raise ValueError(f"sentiment index has no score for sector(s): {unknown}")
    return sectors.map(sector_scores).astype(float)


# ---------------------------------------------------------------------------
# 2. The tilt
# ---------------------------------------------------------------------------

def tilt_weights(
    base_weights: pd.Series,
    ticker_scores: pd.Series,
    *,
    strength: float = TILT_STRENGTH,
    max_weight: float = portfolios.EQUITY_MAX_WEIGHT,
) -> pd.Series:
    """Apply `base * (1 + strength * score)` and renormalise to sum to one.

    Long-only is preserved for any `strength < 1` because the multiplier
    `1 + strength * score` with score in [-1, 1] stays positive. The cap is
    checked, never enforced by clipping: if a tilt would push a name above
    `max_weight` the function raises, because silently clipping and
    renormalising would change the rule without saying so.

    `strength = 0` returns the base weights unchanged.
    """
    if not np.isfinite(strength) or strength < 0:
        raise ValueError(f"tilt strength must be finite and non-negative; got {strength!r}")
    if strength >= 1.0:
        raise ValueError(
            f"tilt strength {strength!r} would allow a non-positive multiplier; "
            "keep it below 1 to stay long-only"
        )

    base = base_weights.astype(float)
    scores = ticker_scores.reindex(base.index)
    if scores.isna().any():
        raise ValueError("every ticker needs a sector score before tilting")
    if not np.isfinite(base.to_numpy()).all():
        raise ValueError("base weights contain non-finite values")

    multiplier = 1.0 + strength * scores
    if (multiplier <= 0).any():
        raise ValueError("tilt multiplier hit zero or below; the tilt would not be long-only")

    tilted = base * multiplier
    total = float(tilted.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"tilted weights sum to {total!r}; cannot renormalise")
    weights = tilted / total

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("tilted weights contain non-finite values")
    if weights.min() < -portfolios.CONSTRAINT_TOLERANCE:
        raise ValueError(f"tilted weights are not long-only; min {weights.min():.3e}")
    if weights.max() > max_weight + portfolios.CONSTRAINT_TOLERANCE:
        offender = weights.idxmax()
        raise ValueError(
            f"sentiment tilt pushed {offender} to {weights.max():.6f}, above the "
            f"maximum-weight bound {max_weight}; refusing to clip and renormalise silently"
        )
    if abs(weights.sum() - 1.0) > portfolios.CONSTRAINT_TOLERANCE:
        raise ValueError(f"tilted weights sum to {weights.sum()!r}, not 1")
    return weights


def active_share(weights: pd.Series, base_weights: pd.Series) -> float:
    """0.5 * sum|w - base| - the fraction of the portfolio positioned differently."""
    aligned = base_weights.reindex(weights.index).fillna(0.0)
    return 0.5 * float((weights - aligned).abs().sum())


def base_to_tilt_turnover(weights: pd.Series, base_weights: pd.Series) -> float:
    """0.5 * sum|w - base| - one-way turnover to move the base portfolio onto the tilt.

    Uses the project-wide one-way convention from `portfolios.TURNOVER_DEFINITION`,
    so this figure is directly comparable with the `average_turnover` and
    `max_turnover` reported for every fund. For two fully invested portfolios it
    equals the active share by definition; it is kept as a separate, explicitly
    named field because it answers a different question - the cost of the tilt
    step itself, rather than how differently the fund is positioned.
    """
    return active_share(weights, base_weights)


# ---------------------------------------------------------------------------
# 3. The walk-forward-compatible weight function
# ---------------------------------------------------------------------------

def sentiment_tilted_risk_parity(
    signal_wide: pd.DataFrame,
    sector_map: pd.Series,
    trading_calendar: pd.DatetimeIndex,
    *,
    strength: float = TILT_STRENGTH,
    window: int = SIGNAL_WINDOW,
    max_weight: float = portfolios.EQUITY_MAX_WEIGHT,
    periods_per_year: int = portfolios.EQUITY_PERIODS_PER_YEAR,
    diagnostics: list | None = None,
    base_solver_diagnostics: portfolios.SolverDiagnostics | None = None,
    fund_name: str = "Equity Risk Parity + Sentiment",
    asset_family: str = "Equity",
    method: str = "Risk Parity + Sentiment",
):
    """Build a `weight_fn(window_returns)` for `portfolios.walk_forward_backtest`.

    The engine hands the weight function only the historical return window, so
    the upcoming rebalance date is recovered from `trading_calendar` - a
    DatetimeIndex of dates, carrying no returns - as the first date strictly
    after the window's last date. No future return ever enters this closure.
    """
    calendar = pd.DatetimeIndex(trading_calendar).sort_values()

    def weight_fn(window_returns: pd.DataFrame) -> pd.Series:
        window_end = window_returns.index[-1]
        position = calendar.get_loc(window_end)
        if position + 1 >= len(calendar):
            raise ValueError(
                f"no trading date follows the window ending {window_end.date()}, so the "
                "rebalance date cannot be identified"
            )
        rebalance_date = calendar[position + 1]
        if not window_end < rebalance_date:
            raise AssertionError("return window does not end before the rebalance date")

        base = portfolios.risk_parity_weights(
            window_returns, max_weight=max_weight, periods_per_year=periods_per_year,
            diagnostics=base_solver_diagnostics,
        )
        signal, meta = sector_signal_at(signal_wide, rebalance_date, window=window)
        scores = centred_rank_scores(signal)
        ticker_scores = map_sector_scores_to_tickers(
            scores, sector_map, tickers=window_returns.columns
        )
        weights = tilt_weights(
            base, ticker_scores, strength=strength, max_weight=max_weight
        )

        if meta["same_day_raw_sentiment_used"]:
            raise AssertionError(
                f"same-day raw sentiment reached the {rebalance_date.date()} decision"
            )

        if diagnostics is not None:
            diagnostics.append({
                "fund_name": fund_name,
                "asset_family": asset_family,
                "method": method,
                "rebalance_date": rebalance_date,
                "return_window_start": window_returns.index[0],
                "return_window_end": window_end,
                "signal_window_start": meta["signal_window_start"],
                "signal_window_end": meta["signal_window_end"],
                "signal_observations": meta["signal_observations"],
                "minimum_sector_signal": float(signal.min()),
                "maximum_sector_signal": float(signal.max()),
                "minimum_sector_rank": float(scores.min()),
                "maximum_sector_rank": float(scores.max()),
                "maximum_absolute_sector_rank": float(scores.abs().max()),
                "tilt_strength": float(strength),
                "base_max_weight": float(base.max()),
                "tilted_max_weight": float(weights.max()),
                "max_weight_bound": float(max_weight),
                "active_share_vs_base": active_share(weights, base),
                "base_to_tilt_turnover": base_to_tilt_turnover(weights, base),
                "weight_sum": float(weights.sum()),
                "latest_raw_sentiment_date": meta["latest_raw_sentiment_date"],
                "same_day_raw_sentiment_used": meta["same_day_raw_sentiment_used"],
            })
        return weights

    weight_fn.__name__ = "sentiment_tilted_risk_parity_weights"
    return weight_fn


def fusion_diagnostics_frame(records: list[dict]) -> pd.DataFrame:
    """One row per fused rebalance, scalars only."""
    if not records:
        return pd.DataFrame(columns=FUSION_DIAGNOSTICS_COLUMNS)
    frame = pd.DataFrame(records)
    return frame[FUSION_DIAGNOSTICS_COLUMNS].sort_values("rebalance_date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Comparison and sensitivity
# ---------------------------------------------------------------------------

def fusion_comparison(base_metrics: dict, fused_metrics: dict) -> pd.DataFrame:
    """Base versus fused on the same live dates, with the direction of each change.

    `max_drawdown` is negative, so "higher is better" there means a shallower
    trough. Turnover is reported as a cost: lower is better.
    """
    if base_metrics["n_live_observations"] != fused_metrics["n_live_observations"]:
        raise ValueError("base and fused funds do not share the same number of live observations")
    if (base_metrics["live_start_date"] != fused_metrics["live_start_date"]
            or base_metrics["live_end_date"] != fused_metrics["live_end_date"]):
        raise ValueError("base and fused funds do not share the same live period")

    rows = []
    for metric, better in COMPARISON_METRICS:
        base_value = float(base_metrics[metric])
        fused_value = float(fused_metrics[metric])
        difference = fused_value - base_value
        if abs(difference) <= 1e-12:
            verdict = "unchanged"
        elif (difference > 0) == (better == "higher"):
            verdict = "improved"
        else:
            verdict = "reduced"
        rows.append({
            "metric": metric,
            "base_fund": base_metrics["fund_name"],
            "fused_fund": fused_metrics["fund_name"],
            "base_value": base_value,
            "fused_value": fused_value,
            "difference_fused_minus_base": difference,
            "better_direction": better,
            "fusion_effect": verdict,
            "live_start_date": base_metrics["live_start_date"],
            "live_end_date": base_metrics["live_end_date"],
            "n_live_observations": base_metrics["n_live_observations"],
            "tilt_strength": TILT_STRENGTH,
        })
    return pd.DataFrame(rows)


def run_fused_backtest(
    equity_returns: pd.DataFrame,
    signal_wide: pd.DataFrame,
    sector_map: pd.Series,
    *,
    strength: float = TILT_STRENGTH,
    window: int = SIGNAL_WINDOW,
    max_weight: float = portfolios.EQUITY_MAX_WEIGHT,
    periods_per_year: int = portfolios.EQUITY_PERIODS_PER_YEAR,
    estimation_window: int = portfolios.EQUITY_ESTIMATION_WINDOW,
    fund_name: str = "Equity Risk Parity + Sentiment",
    method: str = "Risk Parity + Sentiment",
) -> tuple[portfolios.BacktestResult, list[dict]]:
    """Run the tilted fund through the existing engine and collect fusion records."""
    records: list[dict] = []
    weight_fn = sentiment_tilted_risk_parity(
        signal_wide, sector_map, equity_returns.index,
        strength=strength, window=window, max_weight=max_weight,
        periods_per_year=periods_per_year, diagnostics=records,
        fund_name=fund_name, method=method,
    )
    result = portfolios.walk_forward_backtest(
        equity_returns, weight_fn,
        fund_name=fund_name, asset_family="Equity", method=method,
        window=estimation_window, periods_per_year=periods_per_year,
    )
    return result, records


def fusion_sensitivity(
    equity_returns: pd.DataFrame,
    signal_wide: pd.DataFrame,
    sector_map: pd.Series,
    base_result: portfolios.BacktestResult,
    strengths: tuple[float, ...] = SENSITIVITY_STRENGTHS,
    **kwargs,
) -> pd.DataFrame:
    """Re-run the tilt at several strengths - robustness, NOT parameter selection.

    The declared specification stays TILT_STRENGTH = 0.25 whichever strength
    happens to look best on this one realised sample. Strength 0.00 must
    reproduce the base fund exactly, which the returned frame reports as
    `max_abs_return_diff_vs_base`.
    """
    base_returns = base_result.daily["daily_return"]
    base_metrics = portfolios.performance_metrics(base_result)
    rows = []
    for strength in strengths:
        result, _ = run_fused_backtest(
            equity_returns, signal_wide, sector_map, strength=strength,
            fund_name=f"Equity Risk Parity + Sentiment (strength {strength:.2f})",
            **kwargs,
        )
        metrics = portfolios.performance_metrics(result)
        aligned = result.daily["daily_return"].reindex(base_returns.index)
        keys = ["rebalance_date", "ticker"]
        weight_gap = (
            result.weights.set_index(keys)["target_weight"]
            - base_result.weights.set_index(keys)["target_weight"]
        ).abs()
        rows.append({
            "tilt_strength": strength,
            "is_declared_specification": bool(np.isclose(strength, TILT_STRENGTH)),
            "n_live_observations": metrics["n_live_observations"],
            "annualised_return": metrics["annualised_return"],
            "annualised_volatility": metrics["annualised_volatility"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "max_drawdown": metrics["max_drawdown"],
            "final_growth_of_1": metrics["final_growth_of_1"],
            "average_turnover": metrics["average_turnover"],
            "max_turnover": metrics["max_turnover"],
            "return_diff_vs_base": metrics["annualised_return"] - base_metrics["annualised_return"],
            "volatility_diff_vs_base": (
                metrics["annualised_volatility"] - base_metrics["annualised_volatility"]
            ),
            "sharpe_diff_vs_base": metrics["sharpe_ratio"] - base_metrics["sharpe_ratio"],
            "max_drawdown_diff_vs_base": metrics["max_drawdown"] - base_metrics["max_drawdown"],
            "turnover_diff_vs_base": (
                metrics["average_turnover"] - base_metrics["average_turnover"]
            ),
            "max_abs_weight_diff_vs_base": float(weight_gap.max()),
            "max_abs_return_diff_vs_base": float((aligned - base_returns).abs().max()),
            "analysis_type": "sensitivity, not parameter optimisation",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. The generic research overlay (sleeve-preserving, cap-aware)
# ---------------------------------------------------------------------------
#
# Everything above this line is the PUBLISHED path and is left exactly as it
# was: `Equity Risk Parity + Sentiment` at strength 0.25 keeps its behaviour,
# including the 6.9e-18 renormalisation residual its sensitivity artifact
# records at strength 0. Removing that residual here would change a locked
# artifact the next time the pipeline runs, so the strength-zero fast path lives
# in the new overlay path only.
#
# The overlay generalises the published tilt in three ways:
#
#   * the base weights come from a caller-supplied weight function, so Equal
#     Weight, Minimum Variance and Maximum Sharpe can be tilted too;
#   * the equity and crypto universes are DECLARED by the caller, never guessed
#     from what happens to be missing from the sector map;
#   * the equity sleeve is tilted inside itself, so a Combined fund's crypto
#     weight at that rebalance is exactly what the base optimiser chose.

CAP_REDISTRIBUTION_MAX_ITERATIONS = 100

OVERLAY_CAP_RULE = (
    "after the multiplicative tilt and the sleeve renormalisation, any equity name above "
    "the per-asset cap is set to the cap and the excess is redistributed pro rata by "
    "current weight among the eligible equity names still below it, repeated until no name "
    "is above the cap; eligibility requires a strictly positive base weight, so the rule "
    "never activates a holding the base optimiser left out"
)
OVERLAY_SLEEVE_RULE = (
    "the tilt is applied inside the equity sleeve and renormalised back to the base equity "
    "total, so every cryptocurrency weight at that rebalance is the base weight unchanged "
    "and no crypto asset is ever assigned an equity-sector sentiment score"
)
OVERLAY_STRENGTH_ZERO_RULE = (
    "strength 0.0 returns the validated base weights unchanged, before any sleeve split, "
    "multiplication, renormalisation or cap redistribution, so a zero-strength overlay "
    "reproduces its base fund exactly rather than to floating-point tolerance"
)

FALLBACK_NONE = ""
FALLBACK_NO_EQUITY_SLEEVE = "no equity sleeve to tilt: the base equity weight is zero"
FALLBACK_CAP_INFEASIBLE = (
    "cap redistribution is infeasible: the equity sleeve exceeds what the eligible equity "
    "names can hold at the cap"
)
FALLBACK_CAP_NOT_CONVERGED = (
    f"cap redistribution did not converge within {CAP_REDISTRIBUTION_MAX_ITERATIONS} "
    "iterations"
)

OVERLAY_DIAGNOSTIC_KEYS = [
    "equity_sleeve_before", "equity_sleeve_after",
    "crypto_sleeve_before", "crypto_sleeve_after",
    "n_names_capped", "redistributed_mass", "cap_rule_applied",
    "cap_iterations", "n_eligible_for_redistribution",
    "fallback_reason", "base_to_tilt_turnover",
    "tilt_strength", "max_weight_bound",
]

OVERLAY_DIAGNOSTICS_COLUMNS = [
    "scenario_name", "base_fund", "asset_family", "method", "rebalance_date",
    "return_window_start", "return_window_end",
    "signal_window_start", "signal_window_end", "signal_observations",
    "minimum_sector_signal", "maximum_sector_signal",
    "minimum_sector_rank", "maximum_sector_rank", "maximum_absolute_sector_rank",
    "tilt_strength", "base_max_weight", "tilted_max_weight", "max_weight_bound",
    "equity_sleeve_before", "equity_sleeve_after",
    "crypto_sleeve_before", "crypto_sleeve_after",
    "n_names_capped", "redistributed_mass", "cap_rule_applied", "cap_iterations",
    "n_eligible_for_redistribution", "fallback_reason",
    "active_share_vs_base", "base_to_tilt_turnover", "weight_sum",
    "latest_raw_sentiment_date", "same_day_raw_sentiment_used",
]


@dataclass(frozen=True)
class AssetUniverse:
    """The declared split of a fund's panel into equity and crypto names.

    Declared, never inferred. Treating "absent from the sector map" as crypto
    would turn a mis-typed ticker or a sector-map gap into a silent crypto
    holding that the tilt then skips, which is exactly the failure this class
    exists to make impossible.
    """

    equity: tuple[str, ...]
    crypto: tuple[str, ...]

    @property
    def tickers(self) -> tuple[str, ...]:
        return self.equity + self.crypto

    def validate_panel(self, tickers) -> None:
        """Every panel ticker must be declared exactly once, and vice versa."""
        panel = pd.Index(tickers)
        if panel.has_duplicates:
            duplicated = sorted(panel[panel.duplicated()].unique())
            raise ValueError(f"the panel repeats ticker(s): {duplicated}")
        declared, seen = set(self.tickers), set(panel)
        undeclared = sorted(seen - declared)
        if undeclared:
            raise ValueError(
                f"ticker(s) in the panel are in neither declared universe: {undeclared}"
            )
        unused = sorted(declared - seen)
        if unused:
            raise ValueError(f"declared ticker(s) missing from the panel: {unused}")


def declare_universe(
    equity_tickers, crypto_tickers, sector_map: pd.Series
) -> AssetUniverse:
    """Build an `AssetUniverse` after checking coverage is complete and disjoint."""
    equity = pd.Index(equity_tickers)
    crypto = pd.Index(crypto_tickers)
    for name, index in (("equity", equity), ("crypto", crypto)):
        if index.has_duplicates:
            duplicated = sorted(index[index.duplicated()].unique())
            raise ValueError(f"the declared {name} universe repeats: {duplicated}")

    overlap = sorted(set(equity) & set(crypto))
    if overlap:
        raise ValueError(f"ticker(s) declared as both equity and crypto: {overlap}")
    if len(equity) == 0 and len(crypto) == 0:
        raise ValueError("the declared universe is empty")

    mapped = sector_map.reindex(equity)
    unmapped = sorted(mapped[mapped.isna()].index)
    if unmapped:
        raise ValueError(f"sector_map does not cover equity ticker(s): {unmapped}")
    # A crypto ticker carrying a sector would let an equity-sector score reach a
    # coin further down. Catch it at declaration instead.
    crypto_with_sector = sorted(set(crypto) & set(sector_map.dropna().index))
    if crypto_with_sector:
        raise ValueError(
            f"crypto ticker(s) appear in sector_map and would be scored as equity: "
            f"{crypto_with_sector}"
        )
    return AssetUniverse(equity=tuple(equity), crypto=tuple(crypto))


def redistribute_to_cap(
    weights: pd.Series, max_weight: float, *, eligible: pd.Index
) -> tuple[pd.Series, dict]:
    """Push every name back under `max_weight`, keeping the total unchanged.

    Deterministic and order-independent: each pass sets the offenders to the cap
    and shares the freed mass among the still-eligible names in proportion to
    their current weight. `eligible` is the set allowed to absorb mass - names
    the base optimiser gave a zero weight are excluded, so the rule redistributes
    within the base portfolio rather than inventing a new holding.
    """
    working = weights.astype(float).copy()
    total = float(working.sum())
    eligible_index = pd.Index(eligible).intersection(working.index)

    capacity = len(eligible_index) * max_weight + portfolios.CONSTRAINT_TOLERANCE
    if len(eligible_index) and total > capacity:
        return weights, {"converged": False, "reason": FALLBACK_CAP_INFEASIBLE,
                         "n_names_capped": 0, "redistributed_mass": 0.0, "iterations": 0}

    moved = 0.0
    for iteration in range(1, CAP_REDISTRIBUTION_MAX_ITERATIONS + 1):
        over = working.index[working > max_weight + portfolios.CONSTRAINT_TOLERANCE]
        if len(over) == 0:
            capped = int((working > max_weight - portfolios.CONSTRAINT_TOLERANCE).sum())
            return working, {"converged": True, "reason": FALLBACK_NONE,
                             "n_names_capped": capped,
                             "redistributed_mass": float(moved),
                             "iterations": iteration - 1}
        excess = float((working[over] - max_weight).sum())
        working.loc[over] = max_weight
        moved += excess
        room = eligible_index.difference(over)
        room = room[working[room] < max_weight - portfolios.CONSTRAINT_TOLERANCE]
        headroom = float(working[room].sum())
        if len(room) == 0 or headroom <= 0:
            return weights, {"converged": False, "reason": FALLBACK_CAP_INFEASIBLE,
                             "n_names_capped": 0, "redistributed_mass": 0.0,
                             "iterations": iteration}
        working.loc[room] = working[room] + excess * working[room] / headroom

    return weights, {"converged": False, "reason": FALLBACK_CAP_NOT_CONVERGED,
                     "n_names_capped": 0, "redistributed_mass": 0.0,
                     "iterations": CAP_REDISTRIBUTION_MAX_ITERATIONS}


def sleeve_preserving_tilt(
    base_weights: pd.Series,
    ticker_scores: pd.Series,
    universe: AssetUniverse,
    *,
    strength: float = TILT_STRENGTH,
    max_weight: float = portfolios.EQUITY_MAX_WEIGHT,
) -> tuple[pd.Series, dict]:
    """Tilt the equity sleeve by sentiment, leaving the crypto sleeve alone.

    Returns the weights and a diagnostics dict carrying both sleeve totals
    before and after, the cap-rule outcome, and any fallback reason. The weights
    are always valid: when the rule cannot be applied the base weights come back
    unchanged with the reason recorded, rather than a repaired portfolio.

    Every input is validated before any early return, in this order: the tilt
    strength and bound; universe coverage; base finiteness, long-only, sum-to-one
    and the per-asset bound across the whole declared panel; then the equity
    scores. Only then can the strength-zero fast path or a fallback return the
    base weights - so a fallback can never hand back an invalid portfolio.
    """
    if not np.isfinite(strength) or strength < 0:
        raise ValueError(f"tilt strength must be finite and non-negative; got {strength!r}")
    if strength >= 1.0:
        raise ValueError(
            f"tilt strength {strength!r} would allow a non-positive multiplier; "
            "keep it below 1 to stay long-only"
        )
    if not np.isfinite(max_weight) or max_weight <= 0:
        raise ValueError(f"max_weight must be finite and positive; got {max_weight!r}")

    base = base_weights.astype(float)
    universe.validate_panel(base.index)
    if not np.isfinite(base.to_numpy()).all():
        raise ValueError("base weights contain non-finite values")
    if base.min() < -portfolios.CONSTRAINT_TOLERANCE:
        raise ValueError(f"base weights are not long-only; min {base.min():.3e}")
    if abs(float(base.sum()) - 1.0) > portfolios.CONSTRAINT_TOLERANCE:
        raise ValueError(f"base weights sum to {float(base.sum())!r}, not 1")
    # Every early return hands the BASE weights back, so a base that already
    # breaches the declared bound has to be rejected here rather than escaping
    # through the fast path or a fallback. The bound covers the whole declared
    # panel, crypto included: a Combined fund's coins are bounded too.
    over_cap = base.index[base > max_weight + portfolios.CONSTRAINT_TOLERANCE]
    if len(over_cap):
        offender = base[over_cap].idxmax()
        raise ValueError(
            f"base weight for {offender} is {float(base[offender]):.6f}, above the declared "
            f"maximum-weight bound {max_weight}; the overlay will not return or tilt an "
            f"already-invalid portfolio ({len(over_cap)} name(s) above the bound)"
        )

    equity = pd.Index(universe.equity)
    crypto = pd.Index(universe.crypto)
    sleeve_before = float(base[equity].sum()) if len(equity) else 0.0
    crypto_before = float(base[crypto].sum()) if len(crypto) else 0.0

    # Scores are validated before the fast path too: strength 0.0 skips the
    # arithmetic, never the checks. `scores` is unused when strength is 0, but a
    # caller passing a broken score vector should hear about it either way.
    scores = pd.Series(dtype=float)
    if len(equity):
        scores = ticker_scores.reindex(equity)
        if scores.isna().any():
            missing = sorted(scores[scores.isna()].index)
            raise ValueError(
                f"every equity ticker needs a sector score before tilting: {missing}"
            )
        if not np.isfinite(scores.to_numpy()).all():
            raise ValueError("sector scores contain non-finite values")
        outside = scores.index[scores.abs() > 1.0 + portfolios.CONSTRAINT_TOLERANCE]
        if len(outside):
            worst = scores[outside].abs().idxmax()
            raise ValueError(
                f"sector score for {worst} is {float(scores[worst]):.6f}, outside the centred "
                "rank range [-1, 1]"
            )

    def diagnostics(after: pd.Series, *, reason: str, cap: dict | None,
                    applied: bool) -> dict:
        cap = cap or {}
        return {
            "equity_sleeve_before": sleeve_before,
            "equity_sleeve_after": float(after[equity].sum()) if len(equity) else 0.0,
            "crypto_sleeve_before": crypto_before,
            "crypto_sleeve_after": float(after[crypto].sum()) if len(crypto) else 0.0,
            "n_names_capped": int(cap.get("n_names_capped", 0)),
            "redistributed_mass": float(cap.get("redistributed_mass", 0.0)),
            "cap_rule_applied": bool(applied),
            "cap_iterations": int(cap.get("iterations", 0)),
            "n_eligible_for_redistribution": int(cap.get("n_eligible", 0)),
            "fallback_reason": reason,
            "base_to_tilt_turnover": base_to_tilt_turnover(after, base),
            "tilt_strength": float(strength),
            "max_weight_bound": float(max_weight),
        }

    # The strength-zero fast path: validated inputs, then the base weights
    # themselves. No arithmetic runs, so the result is bit-for-bit identical.
    if strength == 0.0:
        return base.copy(), diagnostics(base, reason=FALLBACK_NONE, cap=None, applied=False)

    if sleeve_before <= portfolios.CONSTRAINT_TOLERANCE:
        return base.copy(), diagnostics(
            base, reason=FALLBACK_NO_EQUITY_SLEEVE, cap=None, applied=False
        )

    multiplier = 1.0 + strength * scores
    if (multiplier <= 0).any():
        raise ValueError("tilt multiplier hit zero or below; the tilt would not be long-only")

    tilted = base[equity] * multiplier
    total = float(tilted.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"tilted equity weights sum to {total!r}; cannot renormalise")
    # Back to the base equity total, so the crypto sleeve keeps its own share.
    tilted = tilted / total * sleeve_before

    cap_info: dict = {}
    applied = False
    if float(tilted.max()) > max_weight + portfolios.CONSTRAINT_TOLERANCE:
        applied = True
        # Only names the base optimiser actually held may absorb the excess.
        eligible = equity[base[equity] > portfolios.CONSTRAINT_TOLERANCE]
        tilted, cap_info = redistribute_to_cap(tilted, max_weight, eligible=eligible)
        cap_info["n_eligible"] = len(eligible)
        if not cap_info["converged"]:
            return base.copy(), diagnostics(
                base, reason=cap_info["reason"], cap=None, applied=False
            )

    weights = pd.concat([tilted, base[crypto]]).reindex(base.index)

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("overlay weights contain non-finite values")
    if weights.min() < -portfolios.CONSTRAINT_TOLERANCE:
        raise ValueError(f"overlay weights are not long-only; min {weights.min():.3e}")
    if weights.max() > max_weight + portfolios.CONSTRAINT_TOLERANCE:
        offender = weights.idxmax()
        raise ValueError(
            f"overlay left {offender} at {weights.max():.6f}, above the maximum-weight "
            f"bound {max_weight}"
        )
    if abs(float(weights.sum()) - 1.0) > portfolios.CONSTRAINT_TOLERANCE:
        raise ValueError(f"overlay weights sum to {float(weights.sum())!r}, not 1")
    if len(crypto) and not weights[crypto].equals(base[crypto]):
        raise AssertionError("the overlay altered a crypto weight")
    if abs(float(weights[equity].sum()) - sleeve_before) > portfolios.CONSTRAINT_TOLERANCE:
        raise AssertionError("the overlay did not preserve the equity sleeve")

    return weights, diagnostics(weights, reason=FALLBACK_NONE, cap=cap_info, applied=applied)


def sentiment_overlay_weight_fn(
    base_weight_fn,
    signal_wide: pd.DataFrame,
    sector_map: pd.Series,
    universe: AssetUniverse,
    trading_calendar,
    *,
    strength: float = TILT_STRENGTH,
    window: int = SIGNAL_WINDOW,
    max_weight: float = portfolios.EQUITY_MAX_WEIGHT,
    diagnostics: list | None = None,
    scenario_name: str = "",
    base_fund: str = "",
    asset_family: str = "",
    method: str = "",
):
    """Wrap any base weight function in the sleeve-preserving sentiment overlay.

    `base_weight_fn` is called with the historical return window exactly as
    `portfolios.walk_forward_backtest` would call it, so the base fund's own
    estimation rules are untouched. The rebalance date is recovered from
    `trading_calendar`, which carries dates only - no future return can reach
    this closure.
    """
    calendar = pd.DatetimeIndex(trading_calendar).sort_values()

    def weight_fn(window_returns: pd.DataFrame) -> pd.Series:
        window_end = window_returns.index[-1]
        position = calendar.get_loc(window_end)
        if position + 1 >= len(calendar):
            raise ValueError(
                f"no trading date follows the window ending {window_end.date()}, so the "
                "rebalance date cannot be identified"
            )
        rebalance_date = calendar[position + 1]
        if not window_end < rebalance_date:
            raise AssertionError("return window does not end before the rebalance date")

        base = base_weight_fn(window_returns)
        signal, meta = sector_signal_at(signal_wide, rebalance_date, window=window)
        if meta["signal_observations"] != window:
            raise AssertionError(
                f"signal window holds {meta['signal_observations']} observations, not {window}"
            )
        if meta["same_day_raw_sentiment_used"]:
            raise AssertionError(
                f"same-day raw sentiment reached the {rebalance_date.date()} decision"
            )
        latest_raw = meta["latest_raw_sentiment_date"]
        if pd.isna(latest_raw) or latest_raw >= rebalance_date:
            raise AssertionError(
                f"the newest raw sentiment date {latest_raw} is not strictly before the "
                f"{rebalance_date.date()} rebalance"
            )

        scores = centred_rank_scores(signal)
        ticker_scores = map_sector_scores_to_tickers(
            scores, sector_map, tickers=pd.Index(universe.equity)
        )
        weights, overlay = sleeve_preserving_tilt(
            base, ticker_scores, universe, strength=strength, max_weight=max_weight,
        )

        if diagnostics is not None:
            diagnostics.append({
                "scenario_name": scenario_name,
                "base_fund": base_fund,
                "asset_family": asset_family,
                "method": method,
                "rebalance_date": rebalance_date,
                "return_window_start": window_returns.index[0],
                "return_window_end": window_end,
                "signal_window_start": meta["signal_window_start"],
                "signal_window_end": meta["signal_window_end"],
                "signal_observations": meta["signal_observations"],
                "minimum_sector_signal": float(signal.min()),
                "maximum_sector_signal": float(signal.max()),
                "minimum_sector_rank": float(scores.min()),
                "maximum_sector_rank": float(scores.max()),
                "maximum_absolute_sector_rank": float(scores.abs().max()),
                "base_max_weight": float(base.max()),
                "tilted_max_weight": float(weights.max()),
                "active_share_vs_base": active_share(weights, base),
                "weight_sum": float(weights.sum()),
                "latest_raw_sentiment_date": latest_raw,
                "same_day_raw_sentiment_used": meta["same_day_raw_sentiment_used"],
                **overlay,
            })
        return weights

    weight_fn.__name__ = "sentiment_overlay_weights"
    return weight_fn


def overlay_diagnostics_frame(records: list[dict]) -> pd.DataFrame:
    """One row per overlaid rebalance, scalars only."""
    if not records:
        return pd.DataFrame(columns=OVERLAY_DIAGNOSTICS_COLUMNS)
    frame = pd.DataFrame(records)
    return (frame[OVERLAY_DIAGNOSTICS_COLUMNS]
            .sort_values(["scenario_name", "rebalance_date"])
            .reset_index(drop=True))


__all__ = [
    "CAP_REDISTRIBUTION_MAX_ITERATIONS",
    "COMPARISON_METRICS",
    "CONTEMPORANEOUS_COLUMNS",
    "FALLBACK_CAP_INFEASIBLE",
    "FALLBACK_CAP_NOT_CONVERGED",
    "FALLBACK_NONE",
    "FALLBACK_NO_EQUITY_SLEEVE",
    "FUSION_DIAGNOSTICS_COLUMNS",
    "FUSION_EQUATION",
    "FUSION_TIMING_NOTE",
    "OVERLAY_CAP_RULE",
    "OVERLAY_DIAGNOSTICS_COLUMNS",
    "OVERLAY_DIAGNOSTIC_KEYS",
    "OVERLAY_SLEEVE_RULE",
    "OVERLAY_STRENGTH_ZERO_RULE",
    "SENSITIVITY_STRENGTHS",
    "SIGNAL_COLUMN",
    "SIGNAL_WINDOW",
    "TILT_STRENGTH",
    "AssetUniverse",
    "active_share",
    "base_to_tilt_turnover",
    "centred_rank_scores",
    "declare_universe",
    "fusion_comparison",
    "fusion_diagnostics_frame",
    "fusion_sensitivity",
    "map_sector_scores_to_tickers",
    "overlay_diagnostics_frame",
    "prepare_signal_frame",
    "redistribute_to_cap",
    "run_fused_backtest",
    "sector_signal_at",
    "sentiment_overlay_weight_fn",
    "sentiment_tilted_risk_parity",
    "sleeve_preserving_tilt",
    "tilt_weights",
]
