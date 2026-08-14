"""Reproduce Part B results. Run from the project root:

    python scripts/run_part_b.py

What this script does, in order:

1. Builds and verifies the migrated Part A data foundation (Stations 1-2).
2. Runs twelve funds - Equal Weight, Minimum Variance, Risk Parity, and Maximum
   Sharpe across the Combined, Equity, and Crypto asset families - through the
   one walk-forward engine, and writes results/data/fund_returns.csv,
   results/data/fund_weights.csv, results/tables/performance_metrics.csv, and
   results/tables/optimiser_diagnostics.csv.
3. Builds the standalone VADER sector sentiment index and writes
   results/data/sector_sentiment_index.csv.
4. Builds one sentiment-fusion extension - Equity Risk Parity + Sentiment - and
   writes results/tables/fusion_diagnostics.csv,
   results/tables/fusion_comparison.csv, and
   results/tables/fusion_sensitivity.csv.

Thirteen investable funds result: twelve base funds plus the one fusion
extension. The fund artifacts are assembled after the fused fund exists, so each
is written exactly once with all thirteen funds in it. optimiser_diagnostics.csv
stays limited to the nine base optimised solves, keeping base and tilted weights
unmixed - Equal Weight needs no solver, and the tilted fund's underlying solve is
reported in fusion_diagnostics.csv instead.

Sentiment stays deliberately narrow: `Equity Risk Parity + Sentiment` remains the
ONLY sentiment-based investable fund. There is no sentiment-tilted Maximum Sharpe
fund, and FinVADER remains a non-investable research scenario built by
scripts/run_finvader_study.py.

The four methods are compared like-for-like WITHIN each asset family: inside a
family they share the return panel, the estimation window, the rebalance dates,
the live period, and the periods-per-year factor. They are not comparable that
way ACROSS families - Combined and Equity run on the equity trading calendar
with a 252-observation window, while Crypto runs on its own 7-day calendar with
a 365-observation window, so its live dates and observation count differ by
construction.

Maximum Sharpe is the only method that estimates expected returns, so it carries
extra diagnostics (multi-start selection, the constrained defensive-fallback
test, and the ex-ante Sharpe it acted on). See src/portfolios.py.

Each artifact is assembled in full and written exactly once. The artifacts are
long-format, so later funds and methods append rows without changing the schema
the app reads.
"""
from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import foundation, fusion, portfolios, sentiment  # noqa: E402

DATA_OUT = ROOT / "results" / "data"
TABLES_OUT = ROOT / "results" / "tables"
ISO_DATE = "%Y-%m-%d"

# --- Family-driven configuration ------------------------------------------
# One entry per asset family. Everything that differs between families lives
# here; the run loop below is identical for all twelve base funds, so no optimisation
# code is duplicated per family.
#
# Crypto deliberately keeps its own calendar: a 365-observation window, 365
# periods per year, and a looser cap. Ten assets capped at 0.10 would sum to
# exactly 1, leaving equal weight as the only feasible portfolio.
#
# One entry per method, applied to every family. Maximum Sharpe is last because
# it is the newest and the only one that estimates expected returns; the loop
# itself is unchanged.
METHODS = [
    ("Equal Weight", None),
    ("Minimum Variance", portfolios.minimum_variance),
    ("Risk Parity", portfolios.risk_parity),
    ("Maximum Sharpe", portfolios.maximum_sharpe),
]


@dataclass(frozen=True)
class FamilyConfig:
    """The panel and conventions for one asset family."""

    asset_family: str
    panel: pd.DataFrame
    calendar: str
    periods_per_year: int
    window: int
    max_weight: float

    @property
    def n_assets(self) -> int:
        return self.panel.shape[1]

    def fund_name(self, method: str) -> str:
        return f"{self.asset_family} {method}"


def family_configs(data) -> list[FamilyConfig]:
    return [
        FamilyConfig(
            asset_family="Combined",
            panel=data.combined_returns,
            calendar="equity trading calendar (~252 days/yr), crypto returns left-aligned",
            periods_per_year=portfolios.COMBINED_PERIODS_PER_YEAR,
            window=portfolios.EQUITY_ESTIMATION_WINDOW,
            max_weight=portfolios.COMBINED_MAX_WEIGHT,
        ),
        FamilyConfig(
            asset_family="Equity",
            panel=data.equity_returns_wide,
            calendar="equity trading calendar (~252 days/yr)",
            periods_per_year=portfolios.EQUITY_PERIODS_PER_YEAR,
            window=portfolios.EQUITY_ESTIMATION_WINDOW,
            max_weight=portfolios.EQUITY_MAX_WEIGHT,
        ),
        FamilyConfig(
            asset_family="Crypto",
            panel=data.crypto_returns_wide,
            calendar="full 7-day crypto calendar (365 days/yr, weekends included)",
            periods_per_year=portfolios.CRYPTO_PERIODS_PER_YEAR,
            window=portfolios.CRYPTO_ESTIMATION_WINDOW,
            max_weight=portfolios.CRYPTO_MAX_WEIGHT,
        ),
    ]


def run_family(config: FamilyConfig) -> list[dict]:
    """Backtest all three methods for one family on one shared panel."""
    runs = []
    for method, factory in METHODS:
        diagnostics = None if factory is None else portfolios.SolverDiagnostics()
        weight_fn = (
            portfolios.equal_weight if factory is None
            else factory(
                max_weight=config.max_weight,
                periods_per_year=config.periods_per_year,
                diagnostics=diagnostics,
            )
        )
        result = portfolios.walk_forward_backtest(
            config.panel,
            weight_fn,
            fund_name=config.fund_name(method),
            asset_family=config.asset_family,
            method=method,
            window=config.window,
            periods_per_year=config.periods_per_year,
        )
        runs.append({
            "config": config,
            "method": method,
            "result": result,
            "metrics": portfolios.performance_metrics(result),
            "diagnostics": diagnostics,
        })
    return runs


def _span(index) -> str:
    return f"{index.min().date()} to {index.max().date()}"


def _write_csv(df: pd.DataFrame, path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format=ISO_DATE)
    return path


METRICS_HEADER = (
    f"  {'fund':28s} {'family':9s} {'ppy':>4s} {'win':>4s} {'obs':>5s} {'reb':>4s} "
    f"{'ann.ret':>9s} {'vol':>8s} {'Sharpe':>7s} {'maxDD':>9s} {'growth$1':>9s} "
    f"{'avg TO':>8s} {'max TO':>8s} {'max w':>7s}"
)


def _metrics_row(run: dict) -> str:
    m, res = run["metrics"], run["result"]
    return (f"  {m['fund_name']:28s} {m['asset_family']:9s} {m['periods_per_year']:4d} "
            f"{m['estimation_window_days']:4d} {m['n_live_observations']:5d} "
            f"{m['n_rebalances']:4d} {m['annualised_return']:8.2%} "
            f"{m['annualised_volatility']:7.2%} {m['sharpe_ratio']:7.4f} "
            f"{m['max_drawdown']:8.2%} {m['final_growth_of_1']:9.4f} "
            f"{m['average_turnover']:7.2%} {m['max_turnover']:7.2%} "
            f"{float(res.weights['target_weight'].max()):6.4f}")


def report_family(config: FamilyConfig, runs: list[dict]) -> None:
    """Panel, conventions, comparison, solver quality, and gap to Equal Weight."""
    first = runs[0]["result"]
    reb = first.rebalances
    weekend_live = int(sum(d.weekday() >= 5 for d in first.daily.index))

    print(f"\n  --- {config.asset_family} family "
          f"({config.n_assets} assets) ---------------------------------")
    print(f"    panel            : {config.panel.shape[0]} dates x {config.n_assets} assets | "
          f"{_span(config.panel.index)}")
    print(f"    calendar         : {config.calendar}")
    print(f"    window / ppy     : {config.window}-observation rolling window, "
          f"{config.periods_per_year} periods per year")
    print(f"    optimiser cap    : {config.max_weight:.2f} per asset "
          f"(equal weight is unconstrained at 1/N = {1 / config.n_assets:.6f})")
    print(f"    live period      : {_span(first.daily.index)} | "
          f"{len(first.daily)} observations, of which {weekend_live} fall on a weekend")
    print(f"    rebalances       : {len(reb)} | first window "
          f"{reb['window_start'].iloc[0].date()} to {reb['window_end'].iloc[0].date()} "
          f"({reb['n_window_observations'].iloc[0]} observations)")
    print(f"    eligible assets  : {reb['n_eligible_assets'].min()}-"
          f"{reb['n_eligible_assets'].max()} per rebalance")

    live = {(r["result"].first_live_date, r["result"].last_live_date, len(r["result"].daily))
            for r in runs}
    schedules = {tuple(r["result"].rebalances["rebalance_date"]) for r in runs}
    print(f"    like-for-like    : identical live dates {len(live) == 1}, "
          f"identical rebalance dates {len(schedules) == 1} across all "
          f"{len(runs)} methods")

    print(METRICS_HEADER)
    for run in runs:
        print(_metrics_row(run))

    equal_weight = runs[0]["result"]
    baseline_targets = equal_weight.weights.set_index(["rebalance_date", "ticker"])[
        "target_weight"
    ]
    for run in runs[1:]:
        res, diagnostics = run["result"], run["diagnostics"]
        targets = res.weights.set_index(["rebalance_date", "ticker"])["target_weight"]
        gap = (targets - baseline_targets).abs()
        active = gap.groupby(level="rebalance_date").sum() / 2.0
        frame = diagnostics.frame(res)
        print(f"    {res.method:17s}: vs Equal Weight - max |w - 1/N| {gap.max():.4f}, "
              f"mean active share {active.mean():.2%}, differs at "
              f"{int((active > 1e-6).sum())}/{len(active)} rebalances")
        print(f"    {'':17s}  solver - converged {int(frame['solver_success'].sum())}"
              f"/{len(frame)}, iterations {int(frame['n_iterations'].min())}-"
              f"{int(frame['n_iterations'].max())}, max constraint violation "
              f"{frame['max_constraint_violation'].max():.2e}, max regularisation "
              f"lambda {frame['regularisation_lambda'].max():.2e}")
        print(f"    {'':17s}  ppy recorded {int(frame['periods_per_year'].unique()[0])}, "
              f"cap {frame['max_weight_bound'].unique()[0]:.2f} active at "
              f"{int(frame['max_weight_active'].sum())}/{len(frame)} rebalances, "
              f"max weight {frame['max_weight_observed'].max():.4f}")
        print(f"    {'':17s}  ex-ante variance vs equal weight "
              f"{frame['variance_ratio_vs_equal_weight'].min():.4f}-"
              f"{frame['variance_ratio_vs_equal_weight'].max():.4f}, risk-share "
              f"dispersion {frame['risk_contribution_dispersion'].max():.2e} "
              f"(equal weight up to "
              f"{frame['equal_weight_risk_contribution_dispersion'].max():.2e})")


def report_all_funds(all_runs: list[dict], title: str | None = None) -> None:
    print(f"\n  === {title or f'All {len(all_runs)} funds'} ===")
    print(METRICS_HEADER)
    for run in all_runs:
        print(_metrics_row(run))
    print("    Note: Crypto funds are annualised with 365 periods on the 7-day crypto "
          "calendar, so their live window and observation count differ from the "
          "252-day equity and combined funds by construction.")


def write_artifacts(all_runs: list[dict]) -> list[pathlib.Path]:
    """Assemble each long-format artifact in full, then write it exactly once."""
    returns = pd.concat(
        [portfolios.fund_returns_frame(r["result"]) for r in all_runs], ignore_index=True
    )
    weights = pd.concat(
        [portfolios.fund_weights_frame(r["result"]) for r in all_runs], ignore_index=True
    )
    metrics = pd.concat(
        [portfolios.metrics_frame(r["metrics"]) for r in all_runs], ignore_index=True
    )
    # Optimiser diagnostics cover the base optimised solves only. The fused
    # fund's underlying risk-parity solve is reported in fusion_diagnostics.csv
    # instead, so this table never mixes base and tilted weights.
    base_optimised = [
        r for r in all_runs if r["diagnostics"] is not None and not r.get("is_fusion")
    ]
    diagnostics = pd.concat(
        [r["diagnostics"].frame(r["result"]) for r in base_optimised], ignore_index=True
    )

    written = [
        _write_csv(returns, DATA_OUT / "fund_returns.csv"),
        _write_csv(weights, DATA_OUT / "fund_weights.csv"),
        _write_csv(metrics, TABLES_OUT / "performance_metrics.csv"),
        _write_csv(diagnostics, TABLES_OUT / "optimiser_diagnostics.csv"),
    ]

    # Row counts derived from the runs themselves, then asserted against what
    # landed on disk - never hard-coded.
    expected = {
        "fund_returns.csv": sum(len(r["result"].daily) for r in all_runs),
        "fund_weights.csv": sum(len(r["result"].weights) for r in all_runs),
        "performance_metrics.csv": len(all_runs),
        "optimiser_diagnostics.csv": sum(
            len(r["result"].rebalances) for r in base_optimised
        ),
    }
    print("\n  Artifacts written (each once)")
    for path in written:
        rows = len(pd.read_csv(path))
        assert rows == expected[path.name], (path.name, rows, expected[path.name])
        print(f"    {path.relative_to(ROOT)!s:45s} {rows:,} rows (expected "
              f"{expected[path.name]:,})")
    return written


def build_sentiment_index(data) -> pd.DataFrame:
    """Score the aligned headlines with VADER and write the sector index once.

    Returns the in-memory index so the fusion extension consumes exactly the
    frame that was written, without re-reading or re-scoring it.
    """
    index, diag = sentiment.build_sector_sentiment_index(
        data.headline_panel, data.equity_trading_calendar, data.sector_map
    )
    audit = sentiment.lag_audit(index)

    print("\n=== Station 3: standalone sector sentiment index (VADER) ===")
    print(f"  headlines        : {diag['input_aligned_headlines']:,} aligned -> "
          f"{diag['scored_headlines']:,} scored (raw title, casing and punctuation intact)")
    print(f"  compound scores  : min {diag['headline_score_min']:.4f}, "
          f"max {diag['headline_score_max']:.4f}, mean {diag['headline_score_mean']:.4f}")
    print(f"  exactly zero     : {diag['headlines_scored_exactly_zero']:,} headlines "
          f"({diag['headlines_scored_exactly_zero_pct']:.2f}%) - plain VADER reads much "
          f"finance wording as neutral, and many are false neutrals")
    print(f"  ticker-days      : {diag['ticker_days_total']:,} "
          f"({diag['trading_dates']} trading dates x {diag['tickers']} tickers) | "
          f"with news {diag['ticker_days_with_news']:,} "
          f"({diag['ticker_day_coverage_rate']:.2%}), without news "
          f"{diag['ticker_days_without_news']:,}")
    print(f"  structure        : {diag['sectors']} sectors, "
          f"{diag['tickers_per_sector']} tickers per sector | "
          f"{diag['date_range'][0]} to {diag['date_range'][1]}")
    print(f"  daily coverage   : min {diag['daily_coverage_min']:.2%}, median "
          f"{diag['daily_coverage_median']:.2%}, mean {diag['daily_coverage_mean']:.2%}, "
          f"max {diag['daily_coverage_max']:.2%} of a sector's 5 tickers covered")
    print(f"  raw index range  : [{diag['raw_index_min']:.4f}, {diag['raw_index_max']:.4f}] "
          f"(equal weight across tickers, never weighted by headline count)")
    print(f"  lag              : {audit['lag_matches_previous_trading_date']}/"
          f"{audit['rows_checked']} rows equal the previous observed trading date's raw "
          f"index, {audit['lag_mismatches']} mismatches, "
          f"{audit['same_day_leaks']} same-day leaks | missing lagged values "
          f"{audit['missing_lagged_values']} (one per sector at the start, "
          f"{audit['sectors']} sectors)")
    print(f"  duplicates       : {diag['duplicate_date_sector_rows']} duplicate date-sector "
          f"rows in {diag['sector_day_rows']:,} output rows")
    print(f"  no-news policy   : {diag['no_news_treatment']}")

    path = _write_csv(index, DATA_OUT / "sector_sentiment_index.csv")
    diagnostics_path = _write_csv(
        pd.DataFrame([{**{k: v for k, v in diag.items() if not isinstance(v, tuple | list)},
                       "date_start": diag["date_range"][0],
                       "date_end": diag["date_range"][1],
                       "tickers_per_sector": str(diag["tickers_per_sector"]),
                       "lag_matches_previous_trading_date":
                           audit["lag_matches_previous_trading_date"],
                       "lag_mismatches": audit["lag_mismatches"],
                       "same_day_leaks": audit["same_day_leaks"]}]),
        TABLES_OUT / "sentiment_diagnostics.csv",
    )
    print("\n  Artifacts written (each once)")
    for written in (path, diagnostics_path):
        print(f"    {written.relative_to(ROOT)!s:45s} {len(pd.read_csv(written)):,} rows")
    return index


def build_fusion_fund(data, sector_index: pd.DataFrame, base_runs: list[dict]) -> dict:
    """Tilt Equity Risk Parity by the lagged sector sentiment signal.

    Consumes the reviewed sentiment index in memory, runs the tilted fund
    through the same engine as the base funds, and writes the fusion
    diagnostics, the base-versus-fused comparison, and the sensitivity table.
    """
    base_run = next(r for r in base_runs if r["metrics"]["fund_name"] == "Equity Risk Parity")
    base_result, base_metrics = base_run["result"], base_run["metrics"]
    equity_returns = data.equity_returns_wide
    signal_wide = fusion.prepare_signal_frame(sector_index)

    result, records = fusion.run_fused_backtest(
        equity_returns, signal_wide, data.sector_map, strength=fusion.TILT_STRENGTH,
    )
    metrics = portfolios.performance_metrics(result)
    diagnostics = fusion.fusion_diagnostics_frame(records)
    comparison = fusion.fusion_comparison(base_metrics, metrics)
    sensitivity = fusion.fusion_sensitivity(
        equity_returns, signal_wide, data.sector_map, base_result,
    )

    print("\n=== Station 3 extension: sentiment fusion (one fund) ===")
    print(f"  fund             : {metrics['fund_name']} "
          f"({metrics['asset_family']} / {metrics['method']})")
    print(f"  base fund        : {base_metrics['fund_name']} - identical universe, window, "
          f"rebalance dates, and live period")
    print(f"  equation         : {fusion.FUSION_EQUATION}")
    print(f"  tilt strength    : {fusion.TILT_STRENGTH} (multiplicative, fixed ex ante; "
          f"{fusion.SIGNAL_WINDOW}-day signal window)")
    print(f"  timing           : {fusion.FUSION_TIMING_NOTE}")
    print(f"  same live period : {metrics['live_start_date'] == base_metrics['live_start_date']} "
          f"and {metrics['live_end_date'] == base_metrics['live_end_date']} | "
          f"{metrics['n_live_observations']} observations, "
          f"{metrics['n_rebalances']} rebalances")
    print(f"  signal windows   : {diagnostics['signal_observations'].min()}-"
          f"{diagnostics['signal_observations'].max()} observations | sector ranks span "
          f"[{diagnostics['minimum_sector_rank'].min():+.2f}, "
          f"{diagnostics['maximum_sector_rank'].max():+.2f}]")
    print(f"  same-day raw sentiment used: "
          f"{bool(diagnostics['same_day_raw_sentiment_used'].any())} "
          f"(False at all {len(diagnostics)} rebalances)")
    print(f"  active share     : mean {diagnostics['active_share_vs_base'].mean():.2%}, "
          f"max {diagnostics['active_share_vs_base'].max():.2%} vs the base weights | "
          f"max tilted weight {diagnostics['tilted_max_weight'].max():.4f} "
          f"(cap {diagnostics['max_weight_bound'].iloc[0]:.2f})")

    print("\n  Base vs fused (same live dates)")
    print(f"    {'metric':24s} {'base':>12s} {'fused':>12s} {'difference':>12s}  effect")
    for _, row in comparison.iterrows():
        print(f"    {row['metric']:24s} {row['base_value']:12.4f} {row['fused_value']:12.4f} "
              f"{row['difference_fused_minus_base']:+12.4f}  {row['fusion_effect']}")

    print("\n  Sensitivity to the tilt strength (robustness only, not parameter selection)")
    print(f"    {'strength':>9s} {'ann.ret':>9s} {'vol':>8s} {'Sharpe':>8s} {'maxDD':>9s} "
          f"{'avg TO':>8s} {'d Sharpe':>9s} {'spec':>6s}")
    for _, row in sensitivity.iterrows():
        print(f"    {row['tilt_strength']:9.2f} {row['annualised_return']:8.2%} "
              f"{row['annualised_volatility']:7.2%} {row['sharpe_ratio']:8.4f} "
              f"{row['max_drawdown']:8.2%} {row['average_turnover']:7.2%} "
              f"{row['sharpe_diff_vs_base']:+9.4f} "
              f"{'yes' if row['is_declared_specification'] else '':>6s}")
    zero_row = sensitivity[sensitivity["tilt_strength"] == 0.0].iloc[0]
    print(f"    strength 0.00 reproduces the base fund: max |return difference| "
          f"{zero_row['max_abs_return_diff_vs_base']:.2e}, max |weight difference| "
          f"{zero_row['max_abs_weight_diff_vs_base']:.2e}")
    sharpe_signs = set(np.sign(sensitivity.loc[sensitivity["tilt_strength"] > 0,
                                              "sharpe_diff_vs_base"]))
    print(f"    direction of the Sharpe conclusion across positive strengths: "
          f"{'stable' if len(sharpe_signs) == 1 else 'mixed'} "
          f"({'all lower' if sharpe_signs == {-1.0} else 'see table'})")

    written = [
        _write_csv(diagnostics, TABLES_OUT / "fusion_diagnostics.csv"),
        _write_csv(comparison, TABLES_OUT / "fusion_comparison.csv"),
        _write_csv(sensitivity, TABLES_OUT / "fusion_sensitivity.csv"),
    ]
    print("\n  Artifacts written (each once)")
    for path in written:
        print(f"    {path.relative_to(ROOT)!s:45s} {len(pd.read_csv(path)):,} rows")

    return {
        "config": None,
        "method": metrics["method"],
        "result": result,
        "metrics": metrics,
        # The underlying risk-parity solve is described in fusion_diagnostics.csv,
        # so this run contributes no rows to optimiser_diagnostics.csv.
        "diagnostics": None,
        "is_fusion": True,
    }


def main() -> None:
    data = foundation.build_data_foundation()
    eq_report = data.reports["equity_prices"]
    cr_report = data.reports["crypto_prices"]
    news_report = data.reports["news_headlines"]
    align = data.reports["headline_alignment"]

    print("=== Station 1: clean panels "
          f"(window {eq_report['sample_window'][0]} to {eq_report['sample_window'][1]}) ===")
    for label, report in [("equities", eq_report), ("crypto", cr_report)]:
        print(f"  {label:9s}: {report['rows_final']:,} rows | "
              f"{report['tickers']} tickers | {report['observed_dates']} dates | "
              f"{report['date_span'][0]} to {report['date_span'][1]}")
        print(f"             dropped outside window: {report['rows_removed_outside_window']} | "
              f"duplicate ticker-date rows removed: {report['duplicate_rows_removed']} | "
              f"extreme returns flagged/kept: {report['extreme_returns_flagged']}"
              f"/{report['extreme_returns_flagged'] - report['extreme_returns_removed']}")
        print(f"             missing-date audit ({report['expected_calendar_basis']} calendar, "
              f"{report['expected_calendar_dates']} dates): "
              f"{report['genuine_missing_ticker_date_obs']} ticker-date observation(s) missing "
              f"across {len(report['tickers_with_genuine_gaps'])} ticker(s)"
              + (f" {report['tickers_with_genuine_gaps']}"
                 if report["tickers_with_genuine_gaps"] else ""))
        if "common_non_observed_weekdays" in report:
            print(f"             common non-observed weekdays (all tickers, generic Mon-Fri "
                  f"reference, not exchange-verified): "
                  f"{report['common_non_observed_weekdays']} "
                  f"e.g. {report['common_non_observed_weekdays_sample']}")
        print(f"             {report['missing_dates_action']}")
    print(f"  headlines: {news_report['rows_raw']:,} raw -> {news_report['rows_final']:,} clean | "
          f"{news_report['tickers']} tickers | {news_report['sectors']} sectors | "
          f"{news_report['date_span'][0]} to {news_report['date_span'][1]}")
    print(f"             exact duplicates removed on "
          f"{'+'.join(news_report['duplicate_check_keys'])}: "
          f"{news_report['duplicate_rows_removed']:,} | "
          f"raw tz: {news_report['raw_date_timezone']} -> tz-naive calendar day | "
          f"intraday timestamps normalised: {news_report['rows_with_intraday_timestamp']}")

    print("\n=== Station 2: returns (computed within ticker, before any merge) ===")
    print(f"  equity returns : {data.equity_returns_wide.shape[0]} dates x "
          f"{data.equity_returns_wide.shape[1]} tickers | "
          f"{_span(data.equity_returns_wide.index)} | "
          f"annualise with {data.annualisation_factor(foundation.EQUITY)}")
    print(f"  crypto returns : {data.crypto_returns_wide.shape[0]} dates x "
          f"{data.crypto_returns_wide.shape[1]} tickers | "
          f"{_span(data.crypto_returns_wide.index)} | 7-day calendar retained | "
          f"annualise with {data.annualisation_factor(foundation.CRYPTO)}")
    print(f"  combined panel : {data.combined_returns.shape[0]} dates x "
          f"{data.combined_returns.shape[1]} tickers | "
          f"{_span(data.combined_returns.index)} | equity trading calendar")
    print(f"                   {len(data.equity_tickers)} equity + "
          f"{len(data.crypto_tickers)} crypto columns | "
          f"crypto cells missing on equity dates: "
          f"{int(data.combined_returns[data.crypto_tickers].isna().sum().sum())}")

    print("\n=== Station 2: headline text panel ===")
    print(f"  aligned: {align['aligned_headlines']:,} of {align['input_headlines']:,} | "
          f"same-day {align['same_day_assignments']:,} | "
          f"next-trading-day {align['forward_mapped_assignments']:,} | "
          f"unassignable after {align['last_equity_trading_date']}: "
          f"{align['unassignable_headlines']}")
    print(f"  columns: {list(data.headline_panel.columns)}")
    print(f"  sectors: {data.sector_map.nunique()} across {len(data.sector_map)} equities")

    # -----------------------------------------------------------------------
    # Station 3: twelve base funds - four methods across three asset families
    # -----------------------------------------------------------------------
    all_runs: list[dict] = []
    print(f"\n=== Station 3: out-of-sample funds (3 families x {len(METHODS)} methods) ===")
    print(f"  shared assumptions: rf = {portfolios.RISK_FREE_RATE:.0f}, "
          f"{portfolios.REBALANCE_FREQUENCY} rebalancing, "
          f"{portfolios.TRANSACTION_COST_ASSUMPTION}")
    print(f"  rebalance convention: {portfolios.REBALANCE_CONVENTION}")

    for config in family_configs(data):
        runs = run_family(config)
        all_runs.extend(runs)
        report_family(config, runs)

    base_runs = list(all_runs)
    report_all_funds(base_runs, title=f"{len(base_runs)} base funds")

    # -----------------------------------------------------------------------
    # Station 3: the standalone VADER sector sentiment index
    # -----------------------------------------------------------------------
    sector_index = build_sentiment_index(data)

    # -----------------------------------------------------------------------
    # Station 3 extension: one sentiment-tilted equity fund
    # -----------------------------------------------------------------------
    fused_run = build_fusion_fund(data, sector_index, base_runs)
    all_runs.append(fused_run)

    report_all_funds(
        all_runs,
        title=f"{len(all_runs)} investable funds ({len(base_runs)} base + 1 fusion extension)",
    )
    write_artifacts(all_runs)

    # TODO next: fold the sentiment signal into the equity funds (fusion, Station 3)
    # TODO next: further optimisation methods, e.g. maximum Sharpe (Station 3)
    # TODO next: figures and the Streamlit app (Station 4)


if __name__ == "__main__":
    main()
