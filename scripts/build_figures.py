"""Build the Part B exhibits and fact-sheet tables. Run from the project root:

    python scripts/build_figures.py

Reads ONLY the precomputed artifacts under results/data and results/tables. It
downloads nothing, scores no text, solves no portfolio, and never re-runs
scripts/run_part_b.py - the model layer is locked, and this script is a
presentation layer over it. Every number is validated against
performance_metrics.csv before it is plotted.

Outputs
-------
results/figures/fig01..fig08*.png, fig10*  the core analytical exhibits
results/tables/fund_fact_sheet_summary.csv one row per fund
results/tables/current_fund_holdings.csv   latest target holdings, ranked
results/tables/latest_fund_allocations.csv latest holdings by sector/asset class
results/tables/figure_manifest.csv         what each figure answers and its caveat
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import visuals as vz  # noqa: E402

DATA = ROOT / "results" / "data"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

SOURCE_FUNDS = "results/data/fund_returns.csv, results/data/fund_weights.csv"
SOURCE_METRICS = "results/tables/performance_metrics.csv"
SOURCE_SENTIMENT = "results/data/sector_sentiment_index.csv"
CALENDAR_NOTE = (
    "Combined and Equity funds are annualised with 252 trading days, Crypto with 365 calendar "
    "days; the families run on different calendars, so their live samples are not date-matched"
)
COST_NOTE = "zero transaction costs assumed, so turnover is measured but not charged"
CRYPTO_TICKER_SUFFIX = "-USD"
CRYPTO_LABEL = "Crypto"
BASE_FUND = "Equity Risk Parity"
FUSED_FUND = "Equity Risk Parity + Sentiment"
EXPECTED_FUNDS = 13
EXPECTED_STRENGTHS = [0.00, 0.10, 0.25, 0.50]
DECLARED_STRENGTH = 0.25
ROLLING_WINDOW = 20

# PRESENTATION ONLY. A constrained optimiser drives an excluded asset to zero
# but leaves float residue behind - on this data the largest such residue is
# 8.8e-17, while the smallest genuine holding is 1.9e-3. Anything at or below
# this threshold is numerical dust and is hidden from the client-facing
# holdings, allocations, counts, rankings, and figures. The model weights in
# fund_weights.csv are never modified or renormalised: this filter changes what
# is DISPLAYED, not what was held.
HOLDING_PRESENTATION_TOLERANCE = 1e-8
# The excluded dust must stay far below anything an investor could act on. A
# fund shedding more than this in total is a real allocation, not rounding, and
# must fail rather than quietly disappear from the fact sheet.
MAX_EXCLUDED_HOLDING_MASS = 1e-8

# The project's fixed equity sector map, held here as static metadata so this
# script never touches the hosted data. Validated against both artifacts in
# `build_sector_map`.
EQUITY_SECTORS = {
    "Comm": ["CMCSA", "EA", "T", "TMUS", "TTWO"],
    "Consumer": ["DIS", "KO", "NKE", "SBUX", "WMT"],
    "Energy": ["COP", "CVX", "OXY", "SLB", "XOM"],
    "Financials": ["GS", "MS", "USB", "V", "WFC"],
    "Healthcare": ["ABBV", "ABT", "AMGN", "GILD", "MRK"],
    "Industrials": ["BA", "CAT", "GE", "MMM", "UPS"],
    "Materials": ["DD", "DOW", "NEM", "NUE", "SHW"],
    "RealEstate": ["AMT", "CCI", "O", "PLD", "PSA"],
    "Tech": ["ADBE", "AMD", "INTC", "NVDA", "QCOM"],
    "Utilities": ["AEP", "D", "DUK", "NEE", "SO"],
}


# ---------------------------------------------------------------------------
# Load and validate
# ---------------------------------------------------------------------------

def load_artifacts() -> dict[str, pd.DataFrame]:
    """Read every input artifact, or fail with the exact missing filename."""
    spec = {
        "returns": (DATA / "fund_returns.csv", ["date", "rebalance_date"]),
        "weights": (DATA / "fund_weights.csv", ["rebalance_date", "window_start", "window_end"]),
        "sentiment": (DATA / "sector_sentiment_index.csv", ["date"]),
        "metrics": (TABLES / "performance_metrics.csv", ["live_start_date", "live_end_date"]),
        "comparison": (TABLES / "fusion_comparison.csv", ["live_start_date", "live_end_date"]),
        "sensitivity": (TABLES / "fusion_sensitivity.csv", []),
        "fusion_diagnostics": (TABLES / "fusion_diagnostics.csv",
                               ["rebalance_date", "signal_window_start", "signal_window_end"]),
    }
    loaded = {}
    for name, (path, date_columns) in spec.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{path.relative_to(ROOT)} is missing - run scripts/run_part_b.py first"
            )
        loaded[name] = pd.read_csv(path, parse_dates=date_columns)
    return loaded


def validate(artifacts: dict[str, pd.DataFrame]) -> dict:
    """Reconstruct every plotted quantity before any of it is drawn."""
    returns, weights, metrics = artifacts["returns"], artifacts["weights"], artifacts["metrics"]
    sentiment, sensitivity = artifacts["sentiment"], artifacts["sensitivity"]
    checks: dict[str, object] = {}

    funds = sorted(metrics["fund_name"].unique())
    if not (len(funds) == EXPECTED_FUNDS == metrics["fund_name"].nunique()):
        raise ValueError(
            f"expected {EXPECTED_FUNDS} funds in the metrics table; found {len(funds)}"
        )
    for name, frame in [("returns", returns), ("weights", weights)]:
        if sorted(frame["fund_name"].unique()) != funds:
            raise ValueError(
                f"{name} does not carry the same {EXPECTED_FUNDS} funds as the "
                "metrics table"
            )
    checks["funds"] = funds

    required = {
        "returns": {"fund_name", "asset_family", "method", "date", "daily_return",
                    "growth_of_1", "drawdown"},
        "weights": {"fund_name", "asset_family", "method", "rebalance_date", "ticker",
                    "target_weight", "is_latest_rebalance"},
        "sentiment": {"date", "sector", "raw_sentiment_index", "lagged_sentiment_index",
                      "coverage_rate"},
        "metrics": {"annualised_return", "annualised_volatility", "sharpe_ratio",
                    "max_drawdown", "final_growth_of_1", "average_turnover", "max_turnover",
                    "periods_per_year", "n_live_observations", "n_rebalances"},
    }
    for key, columns in required.items():
        missing = columns - set(artifacts[key].columns)
        if missing:
            raise ValueError(f"{key} is missing column(s): {sorted(missing)}")

    # Daily dates unique per fund; growth and drawdown reconstruct from returns.
    worst_growth = worst_drawdown = 0.0
    for fund, group in returns.groupby("fund_name"):
        if group["date"].duplicated().any():
            raise ValueError(f"{fund} has duplicate daily dates")
        ordered = group.sort_values("date")
        series = ordered["daily_return"].to_numpy()
        growth = np.cumprod(1.0 + series)
        # High-water mark starts at the initial wealth of $1.
        drawdown = growth / np.maximum(1.0, np.maximum.accumulate(growth)) - 1.0
        worst_growth = max(worst_growth, float(np.abs(growth - ordered["growth_of_1"]).max()))
        worst_drawdown = max(worst_drawdown, float(np.abs(drawdown - ordered["drawdown"]).max()))

        row = metrics.loc[metrics["fund_name"] == fund].iloc[0]
        ppy, n = int(row["periods_per_year"]), len(series)
        recomputed = {
            "annualised_return": float(np.prod(1 + series)) ** (ppy / n) - 1,
            "annualised_volatility": float(pd.Series(series).std(ddof=1) * np.sqrt(ppy)),
            "sharpe_ratio": float(
                np.sqrt(ppy) * pd.Series(series).mean() / pd.Series(series).std(ddof=1)
            ),
            "max_drawdown": float(drawdown.min()),
            "final_growth_of_1": float(growth[-1]),
            "n_live_observations": n,
        }
        for metric, value in recomputed.items():
            if not np.isclose(row[metric], value, atol=1e-10):
                raise ValueError(
                    f"{fund}: {metric} in performance_metrics.csv ({row[metric]!r}) does not "
                    f"match the value reconstructed from fund_returns.csv ({value!r})"
                )
    if worst_growth > 1e-10 or worst_drawdown > 1e-10:
        raise ValueError("growth or drawdown columns do not reconstruct from daily returns")
    checks["max_growth_reconstruction_error"] = worst_growth
    checks["max_drawdown_reconstruction_error"] = worst_drawdown

    # Latest target weights sum to one for every fund.
    latest = weights[weights["is_latest_rebalance"]]
    sums = latest.groupby("fund_name")["target_weight"].sum()
    if not np.allclose(sums, 1.0, atol=1e-9, rtol=0.0):
        raise ValueError(f"latest target weights do not sum to 1: {sums.to_dict()}")
    if latest["fund_name"].nunique() != EXPECTED_FUNDS:
        raise ValueError("not every fund has a latest rebalance flagged")
    checks["max_weight_sum_error"] = float(np.abs(sums - 1.0).max())

    # Sentiment keys unique; sensitivity strengths intact.
    if sentiment.duplicated(["date", "sector"]).any():
        raise ValueError("sector_sentiment_index.csv has duplicate (date, sector) rows")
    checks["sentiment_sectors"] = int(sentiment["sector"].nunique())
    strengths = sorted(round(float(s), 2) for s in sensitivity["tilt_strength"])
    if strengths != EXPECTED_STRENGTHS:
        raise ValueError(f"fusion sensitivity strengths changed: {strengths}")
    declared = sensitivity.loc[sensitivity["is_declared_specification"], "tilt_strength"]
    if len(declared) != 1 or not np.isclose(float(declared.iloc[0]), DECLARED_STRENGTH):
        raise ValueError("the declared fusion specification is no longer 0.25")
    checks["declared_strength"] = DECLARED_STRENGTH
    return checks


# ---------------------------------------------------------------------------
# Shared shaping helpers
# ---------------------------------------------------------------------------

def asset_class_of(ticker: str) -> str:
    return CRYPTO_LABEL if str(ticker).endswith(CRYPTO_TICKER_SUFFIX) else "Equity"


def build_sector_map(weights: pd.DataFrame, sentiment: pd.DataFrame) -> pd.Series:
    """The project's fixed ticker -> sector map, as static metadata.

    Held as a constant rather than loaded from the hosted ZIP so this script
    stays offline and reads nothing but the precomputed artifacts. It is then
    validated against both artifacts: the tickers must match the equity funds'
    holdings exactly, and the sector labels must match those in the sentiment
    index exactly - so a drift in either would fail loudly instead of silently
    mislabelling an exhibit.
    """
    mapping = pd.Series(
        {ticker: sector for sector, tickers in EQUITY_SECTORS.items() for ticker in tickers},
        name="sector",
    ).rename_axis("ticker").sort_index()

    equity_tickers = set(
        weights.loc[weights["asset_family"] == "Equity", "ticker"].unique()
    )
    if equity_tickers != set(mapping.index):
        raise ValueError(
            "the static sector map no longer matches the equity universe in fund_weights.csv: "
            f"missing {sorted(equity_tickers - set(mapping.index))}, "
            f"unexpected {sorted(set(mapping.index) - equity_tickers)}"
        )
    if set(mapping.unique()) != set(sentiment["sector"].unique()):
        raise ValueError(
            "sector labels differ between the static map and sector_sentiment_index.csv: "
            f"{sorted(set(mapping.unique()) ^ set(sentiment['sector'].unique()))}"
        )
    return mapping


def family_of(fund: str, metrics: pd.DataFrame) -> str:
    return metrics.loc[metrics["fund_name"] == fund, "asset_family"].iloc[0]


def ordered_funds(metrics: pd.DataFrame) -> list[str]:
    """Deterministic fund order: family, then method."""
    order = metrics.copy()
    order["family_rank"] = order["asset_family"].map(
        {f: i for i, f in enumerate(vz.FAMILY_ORDER)}
    )
    order["method_rank"] = order["method"].map({m: i for i, m in enumerate(vz.METHOD_ORDER)})
    return list(order.sort_values(["family_rank", "method_rank"])["fund_name"])


def family_panels(fig_width=vz.WIDTH_FULL, height=vz.HEIGHT_PANEL, sharey=False):
    fig, axes = plt.subplots(1, 3, figsize=(fig_width, height), sharey=sharey)
    return fig, dict(zip(vz.FAMILY_ORDER, axes, strict=True))


def sample_label(frame: pd.DataFrame, column: str = "date") -> str:
    return f"{frame[column].min():%d %b %Y} to {frame[column].max():%d %b %Y}"


# ---------------------------------------------------------------------------
# Figure 1 - risk/return map
# ---------------------------------------------------------------------------

def figure_01(metrics: pd.DataFrame) -> pathlib.Path:
    fig, panels = family_panels(height=vz.HEIGHT_PANEL + 0.35)
    vz.figure_title(
        fig,
        "Crypto funds carried far more volatility",
        "Each dot is one fund. Farther left = lower risk; higher = greater realised return. "
        "Read each family on its own scale.",
    )

    for family, ax in panels.items():
        rows = metrics[metrics["asset_family"] == family]
        pad_x = max(0.012, 0.20 * (rows["annualised_volatility"].max()
                                   - rows["annualised_volatility"].min()))
        pad_y = max(0.018, 0.22 * (rows["annualised_return"].max()
                                   - rows["annualised_return"].min()))
        ax.set_xlim(rows["annualised_volatility"].min() - pad_x,
                    rows["annualised_volatility"].max() + pad_x)
        ax.set_ylim(rows["annualised_return"].min() - pad_y,
                    rows["annualised_return"].max() + pad_y)

        for _, row in rows.iterrows():
            method = str(row["method"])
            x = float(row["annualised_volatility"])
            y = float(row["annualised_return"])
            ax.scatter(
                x, y, s=92, color=vz.method_color(method),
                marker=vz.method_marker(method), edgecolor="white",
                linewidth=0.9, zorder=3, alpha=0.96,
            )
        vz.panel_title(ax, family, f"{len(rows)} funds")
        ax.xaxis.set_major_formatter(vz.percent_formatter())
        ax.yaxis.set_major_formatter(vz.percent_formatter())
        ax.grid(True, axis="both")

    fig.text(0.50, 0.225, "Risk: annualised volatility (lower is steadier)",
             ha="center", va="center",
             fontsize=vz.SIZE_LABEL, color=vz.INK, fontweight="semibold")
    fig.text(0.028, 0.535, "Return: annualised geometric return (higher means greater)",
             ha="center", va="center",
             rotation=90, fontsize=vz.SIZE_LABEL, color=vz.INK, fontweight="semibold")
    vz.method_legend(fig, vz.METHOD_ORDER, y=0.155, with_markers=True)
    fig.subplots_adjust(left=0.082, right=0.972, top=0.725, bottom=0.285, wspace=0.35)
    vz.source_note(
        fig, source=SOURCE_METRICS, sample="family-specific live out-of-sample periods, 2021-2023",
        units="decimal fractions per year",
        limitation=f"Panel scales differ. Sharpe ratios are shown separately in Figure 10. "
        f"{CALENDAR_NOTE}",
    )
    return vz.export(fig, FIGURES / "fig01_fund_risk_return_map.png")


# ---------------------------------------------------------------------------
# Figure 2 - growth of $1
# ---------------------------------------------------------------------------

def figure_02(returns: pd.DataFrame, metrics: pd.DataFrame) -> pathlib.Path:
    fig, panels = family_panels(height=vz.HEIGHT_PANEL + 0.3)
    vz.figure_title(
        fig,
        "Growth of $1 invested, out of sample",
        "Realised cumulative return of each fund over its own live period. Log scale, "
        "dollar ticks.",
    )

    for family, ax in panels.items():
        rows = returns[returns["asset_family"] == family]
        values = []
        for method in vz.METHOD_ORDER:
            series = rows[rows["method"] == method].sort_values("date")
            if series.empty:
                continue
            values.append(series["growth_of_1"].to_numpy())
            dashes = vz.method_dashes(method)
            ax.plot(series["date"], series["growth_of_1"],
                    color=vz.method_color(method), linewidth=1.25, alpha=0.92,
                    dashes=dashes if dashes[0] else (1, 0), zorder=3)
        ax.axhline(1.0, color=vz.ZERO_LINE, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        vz.dollar_log_ticks(ax, np.concatenate(values))
        vz.year_axis(ax, rows["date"])
        span = rows.groupby("fund_name")["date"].agg(["min", "max"]).iloc[0]
        vz.panel_title(ax, family, f"live {span['min']:%b %Y} - {span['max']:%b %Y}")
    panels["Combined"].set_ylabel("Growth of $1")

    vz.method_legend(fig, vz.METHOD_ORDER, y=0.125)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.735, bottom=0.265, wspace=0.24)
    vz.source_note(
        fig, source="results/data/fund_returns.csv",
        sample="live periods per panel subtitle",
        units="dollars per $1 invested at the first live date",
        limitation=f"{CALENDAR_NOTE}; {COST_NOTE}",
    )
    del metrics
    return vz.export(fig, FIGURES / "fig02_growth_of_one_dollar.png")


# ---------------------------------------------------------------------------
# Figure 3 - drawdowns
# ---------------------------------------------------------------------------

def figure_03(returns: pd.DataFrame) -> pathlib.Path:
    fig, panels = family_panels(height=vz.HEIGHT_PANEL + 0.3)
    vz.figure_title(
        fig,
        "Drawdown from the running high-water mark",
        "Depth and persistence of losses, measured against a high-water mark that starts at the "
        "initial $1. Each panel keeps its own scale.",
    )

    for family, ax in panels.items():
        rows = returns[returns["asset_family"] == family]
        for method in vz.METHOD_ORDER:
            series = rows[rows["method"] == method].sort_values("date")
            if series.empty:
                continue
            dashes = vz.method_dashes(method)
            ax.plot(series["date"], series["drawdown"], color=vz.method_color(method),
                    linewidth=1.05, alpha=0.9, dashes=dashes if dashes[0] else (1, 0), zorder=3)
        floor = float(rows["drawdown"].min())
        ax.set_ylim(floor * 1.12, 0.02)                 # keep 0 visible at the top
        vz.zero_line(ax)
        ax.yaxis.set_major_formatter(vz.percent_formatter())
        vz.year_axis(ax, rows["date"])
        vz.panel_title(ax, family, f"deepest {floor:.1%}")
    panels["Combined"].set_ylabel("Drawdown")

    vz.method_legend(fig, vz.METHOD_ORDER, y=0.125)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.735, bottom=0.265, wspace=0.24)
    vz.source_note(
        fig, source="results/data/fund_returns.csv", sample=sample_label(returns),
        units="percent below the running high-water mark",
        limitation="Panels use independent y-scales: crypto drawdowns are several times deeper, "
                   "so a shared scale would flatten the equity and combined lines",
    )
    return vz.export(fig, FIGURES / "fig03_drawdowns.png")


# ---------------------------------------------------------------------------
# Figure 4 - latest allocations
# ---------------------------------------------------------------------------

def figure_04(allocations: pd.DataFrame, metrics: pd.DataFrame) -> pathlib.Path:
    matrix = allocations.pivot(index="fund_name", columns="sector_or_asset_class",
                              values="target_weight").fillna(0.0)
    fund_order = ordered_funds(metrics)
    matrix = matrix.loc[fund_order]
    # Crypto last, equity sectors by overall size.
    columns = [c for c in matrix.columns if c != CRYPTO_LABEL]
    columns = sorted(columns, key=lambda c: -matrix[c].sum()) + (
        [CRYPTO_LABEL] if CRYPTO_LABEL in matrix.columns else []
    )
    matrix = matrix[columns]

    fig, ax = plt.subplots(figsize=(vz.WIDTH_FULL, vz.HEIGHT_PANEL + 0.9))
    # The three crypto-only funds sit at 100%, which would compress every equity
    # sector into one pale band. Cap the colour scale just above the largest
    # diversified weight and let those cells saturate - they are labelled anyway.
    values = matrix.to_numpy()
    diversified_max = float(values[values < 0.99].max())
    colour_cap = np.ceil(diversified_max * 20) / 20
    mesh = ax.pcolormesh(values, cmap="YlGnBu", vmin=0.0, vmax=colour_cap,
                         edgecolors=vz.CANVAS, linewidth=1.2)
    ax.set_xticks(np.arange(len(columns)) + 0.5)
    ax.set_xticklabels(columns, rotation=32, ha="right")
    ax.set_yticks(np.arange(len(fund_order)) + 0.5)
    ax.set_yticklabels(fund_order)
    ax.invert_yaxis()
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    threshold = colour_cap * 0.55
    for row_index, fund in enumerate(fund_order):
        for column_index, column in enumerate(columns):
            value = float(matrix.loc[fund, column])
            if value <= 0.0005:
                continue
            ax.text(column_index + 0.5, row_index + 0.5, f"{value:.0%}",
                    ha="center", va="center", fontsize=vz.SIZE_NOTE,
                    color="white" if value > threshold else vz.INK)

    bar = fig.colorbar(mesh, ax=ax, pad=0.015, fraction=0.030, extend="max")
    bar.set_label(f"Share of fund (scale capped at {colour_cap:.0%})", fontsize=vz.SIZE_TICK)
    bar.ax.yaxis.set_major_formatter(vz.percent_formatter())
    bar.outline.set_visible(False)

    vz.figure_title(
        fig, "Current holdings by sector and asset class, thirteen funds",
        "Target weights from each fund's most recent rebalance, aggregated from tickers to the "
        "ten equity sectors plus crypto. Rows sum to 100%.",
    )
    fig.subplots_adjust(left=0.215, right=0.945, top=0.845, bottom=0.200)
    # 9. One shared rebalance date reads as a single date, not a null range.
    first = allocations["latest_rebalance_date"].min()
    last = allocations["latest_rebalance_date"].max()
    when = (f"{first:%d %b %Y}" if first == last
            else f"{first:%d %b %Y} to {last:%d %b %Y}")
    vz.source_note(
        fig, source="results/data/fund_weights.csv",
        sample=f"latest rebalance per fund, {when}",
        units="percent of fund",
        limitation="Blank cells are a zero target weight, not missing data; crypto-only funds hold "
                   "no equity sector and vice versa",
    )
    return vz.export(fig, FIGURES / "fig04_latest_fund_allocations.png")


# ---------------------------------------------------------------------------
# Figure 5 - combined asset-class exposure through time
# ---------------------------------------------------------------------------

def figure_05(weights: pd.DataFrame) -> pathlib.Path:
    combined = weights[weights["asset_family"] == "Combined"].copy()
    combined["asset_class"] = combined["ticker"].map(asset_class_of)
    exposure = (
        combined.groupby(["method", "rebalance_date", "asset_class"])["target_weight"]
        .sum().unstack("asset_class").fillna(0.0)
    )

    methods = [m for m in vz.METHOD_ORDER if m in exposure.index.get_level_values("method")]
    fig, axes = plt.subplots(1, len(methods), figsize=(vz.WIDTH_FULL, vz.HEIGHT_PANEL),
                             sharey=True)
    vz.figure_title(
        fig, "How the Combined funds actually split equities and crypto",
        "Target weights at each monthly rebalance, aggregated to 50 equities versus 10 "
        "cryptocurrencies. Points are rebalance dates, not daily weights.",
    )

    for ax, method in zip(np.atleast_1d(axes), methods, strict=True):
        rows = exposure.loc[method].sort_index()
        for asset_class in ["Equity", CRYPTO_LABEL]:
            if asset_class not in rows.columns:
                continue
            ax.plot(rows.index, rows[asset_class], color=vz.ASSET_CLASS_COLORS[asset_class],
                    linewidth=1.4, marker="o", markersize=2.6, zorder=3)
        crypto_mean = float(rows.get(CRYPTO_LABEL, pd.Series([0.0])).mean())
        vz.panel_title(ax, method, f"crypto averages {crypto_mean:.1%} of the fund")
        ax.yaxis.set_major_formatter(vz.percent_formatter())
        ax.set_ylim(-0.03, 1.03)
        vz.year_axis(ax, rows.index)
    np.atleast_1d(axes)[0].set_ylabel("Share of fund at rebalance")

    handles = [Line2D([0], [0], color=vz.ASSET_CLASS_COLORS[a], linewidth=2.0, marker="o",
                      markersize=4, label=f"{a} ({'50 stocks' if a == 'Equity' else '10 coins'})")
               for a in ["Equity", CRYPTO_LABEL]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.115),
               ncol=2, fontsize=vz.SIZE_TICK, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.715, bottom=0.265, wspace=0.14)
    vz.source_note(
        fig, source=SOURCE_FUNDS,
        sample=f"{exposure.index.get_level_values('rebalance_date').min():%b %Y} to "
               f"{exposure.index.get_level_values('rebalance_date').max():%b %Y}, "
               "36 monthly rebalances",
        units="percent of fund at the rebalance date",
        limitation="Crypto is in the investable universe of all three Combined funds; Minimum "
                   "Variance nevertheless allocates almost nothing to it",
    )
    return vz.export(fig, FIGURES / "fig05_combined_asset_class_exposure.png")


# ---------------------------------------------------------------------------
# Figure 6 - sector sentiment index
# ---------------------------------------------------------------------------

def figure_06(sentiment: pd.DataFrame) -> pathlib.Path:
    wide = sentiment.pivot(index="date", columns="sector",
                           values="raw_sentiment_index").sort_index()
    rolling = wide.rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean().dropna(how="all")
    sectors = list(wide.columns)
    coverage = sentiment.groupby("sector")["coverage_rate"].mean()

    fig, axes = plt.subplots(5, 2, figsize=(vz.WIDTH_FULL, vz.HEIGHT_TALL + 1.5),
                             sharex=True, sharey=True)
    vz.figure_title(
        fig, "Standalone VADER news-sentiment index, ten equity sectors",
        f"Headline scores averaged within ticker-day, then equal-weighted across each sector's "
        f"five tickers; {ROLLING_WINDOW}-trading-day rolling mean.",
    )

    # Keep zero visible and clearly labelled, but do not reserve half the panel
    # for a range the index never reaches.
    high = float(np.nanmax(rolling.to_numpy())) * 1.12
    low = min(-0.06, float(np.nanmin(rolling.to_numpy())) * 1.12)
    for ax, sector in zip(axes.ravel(), sectors, strict=True):
        series = rolling[sector].dropna()
        ax.fill_between(series.index, 0.0, series.to_numpy(),
                        where=series.to_numpy() >= 0, color=vz.PALETTE["teal"], alpha=0.28)
        ax.fill_between(series.index, 0.0, series.to_numpy(),
                        where=series.to_numpy() < 0, color=vz.PALETTE["vermillion"], alpha=0.28)
        ax.plot(series.index, series.to_numpy(), color=vz.PALETTE["slate"],
                linewidth=1.0, zorder=3)
        vz.zero_line(ax)
        ax.set_ylim(low, high)
        vz.year_axis(ax, series.index)
        ax.set_title(f"{sector}   ({coverage[sector]:.0%} ticker-day coverage)",
                     loc="left", fontsize=vz.SIZE_TICK + 0.6, fontweight="bold")
        ax.tick_params(labelsize=vz.SIZE_TICK - 0.5)
    for row in range(5):
        axes[row, 0].set_ylabel("Index", fontsize=vz.SIZE_TICK)

    fig.subplots_adjust(left=0.062, right=0.988, top=0.885, bottom=0.105,
                        wspace=0.10, hspace=0.62)
    vz.source_note(
        fig, source=SOURCE_SENTIMENT, sample=sample_label(sentiment),
        units="mean VADER compound score, -1 to +1",
        limitation="plain VADER scores 48.9% of these headlines exactly zero and skews "
                   "positive; no-news ticker-days are neutral-filled, pulling thinly covered "
                   "sectors towards the axis. Raw descriptive index, not the lagged signal",
        y=0.008,
    )
    return vz.export(fig, FIGURES / "fig06_sector_sentiment_index.png")


# ---------------------------------------------------------------------------
# Figure 7 - base versus fused
# ---------------------------------------------------------------------------

def figure_07(returns: pd.DataFrame, comparison: pd.DataFrame) -> pathlib.Path:
    pair = returns[returns["fund_name"].isin([BASE_FUND, FUSED_FUND])]
    fig = plt.figure(figsize=(vz.WIDTH_FULL, vz.HEIGHT_TALL))
    # Two independent bands: the time-series row and, well below it, the
    # scorecard row - so the mini-panel headings cannot land on the date axis.
    top_grid = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.815, bottom=0.520,
                                wspace=0.22)
    score_grid = fig.add_gridspec(1, 5, left=0.075, right=0.985, top=0.300, bottom=0.150,
                                  wspace=0.62)
    ax_growth, ax_drawdown = fig.add_subplot(top_grid[0, 0]), fig.add_subplot(top_grid[0, 1])
    score_axes = [fig.add_subplot(score_grid[0, i]) for i in range(5)]

    vz.figure_title(
        fig,
        "Does the sentiment tilt add value? Equity Risk Parity, with and without the "
        "sentiment tilt",
        "Same universe, estimation window, rebalance dates, and live period; the funds differ "
        "only by the 25% multiplicative sector-sentiment tilt.",
    )

    styles = {BASE_FUND: (vz.method_color("Risk Parity"), (1, 0), "Risk Parity (base)"),
              FUSED_FUND: (vz.method_color("Risk Parity + Sentiment"),
                           vz.method_dashes("Risk Parity + Sentiment"), "+ Sentiment tilt")}
    growth_values = []
    for fund, (color, dashes, label) in styles.items():
        series = pair[pair["fund_name"] == fund].sort_values("date")
        growth_values.append(series["growth_of_1"].to_numpy())
        ax_growth.plot(series["date"], series["growth_of_1"], color=color, linewidth=1.5,
                       dashes=dashes, label=label, zorder=3)
        ax_drawdown.plot(series["date"], series["drawdown"], color=color, linewidth=1.2,
                         dashes=dashes, label=label, zorder=3)

    ax_growth.axhline(1.0, color=vz.ZERO_LINE, linewidth=0.8, linestyle=(0, (3, 3)))
    vz.dollar_log_ticks(ax_growth, np.concatenate(growth_values))
    vz.year_axis(ax_growth, pair["date"])
    vz.panel_title(ax_growth, "A. Growth of $1")
    ax_growth.set_ylabel("Growth of $1")
    ax_growth.legend(loc="upper left", fontsize=vz.SIZE_TICK)

    vz.zero_line(ax_drawdown)
    ax_drawdown.yaxis.set_major_formatter(vz.percent_formatter())
    ax_drawdown.set_ylim(float(pair["drawdown"].min()) * 1.12, 0.015)
    vz.year_axis(ax_drawdown, pair["date"])
    vz.panel_title(ax_drawdown, "B. Drawdown")
    ax_drawdown.set_ylabel("Drawdown")

    _scorecard(score_axes, comparison)
    fig.text(0.012, 0.400, "C. Fact-sheet metrics, each on its own scale",
             fontsize=vz.SIZE_PANEL, fontweight="bold", color=vz.INK, ha="left", va="bottom")
    vz.source_note(
        fig, source=f"{SOURCE_FUNDS}, results/tables/fusion_comparison.csv",
        sample=sample_label(pair), units="see each metric",
        limitation=f"the tilt reduced return and Sharpe and roughly doubled turnover; "
                   f"{COST_NOTE}. One sample, one signal, one strength - descriptive evidence, "
                   f"not proof about predictability",
        y=0.010,
    )
    return vz.export(fig, FIGURES / "fig07_fusion_base_vs_sentiment.png")


def _scorecard(axes, comparison: pd.DataFrame) -> None:
    """Five mini panels, one metric each, so no two units share a numeric axis."""
    display = [
        ("annualised_return", "Annualised return", "percent"),
        ("annualised_volatility", "Annualised volatility", "percent"),
        ("sharpe_ratio", "Sharpe ratio", "ratio"),
        ("max_drawdown", "Maximum drawdown", "percent"),
        ("average_turnover", "Average turnover", "percent"),
    ]
    base_color = vz.method_color("Risk Parity")
    fused_color = vz.method_color("Risk Parity + Sentiment")

    for ax, (key, label, unit) in zip(axes, display, strict=True):
        row = comparison[comparison["metric"] == key].iloc[0]
        base, fused = float(row["base_value"]), float(row["fused_value"])
        fmt = (lambda v: f"{v:.2%}") if unit == "percent" else (lambda v: f"{v:.3f}")

        ax.barh([1, 0], [base, fused], height=0.62,
                color=[base_color, fused_color], zorder=3)
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["base", "+ tilt"], fontsize=vz.SIZE_NOTE + 0.6)
        ax.set_ylim(-0.75, 1.6)
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])

        span = max(abs(base), abs(fused))
        negative = min(base, fused) < 0
        ax.set_xlim(-span * 1.75 if negative else 0, span * 0.30 if negative else span * 1.55)
        ax.axvline(0.0, color=vz.ZERO_LINE, linewidth=0.8, zorder=2)

        for position, (value, color) in enumerate([(fused, fused_color), (base, base_color)]):
            if value < 0:
                # Just beyond the far end of a leftward bar: outside the fill, so
                # the label keeps its colour contrast against the canvas.
                ax.text(value - span * 0.05, position, fmt(value), ha="right", va="center",
                        fontsize=vz.SIZE_NOTE + 0.4, color=color, fontweight="bold")
            else:
                ax.text(value + span * 0.04, position, fmt(value), ha="left", va="center",
                        fontsize=vz.SIZE_NOTE + 0.4, color=color, fontweight="bold")

        difference = fused - base
        verdict = "worse" if row["fusion_effect"] == "reduced" else "better"
        ax.text(0.0, 1.34, label, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=vz.SIZE_TICK, fontweight="bold", color=vz.INK)
        ax.text(0.0, 1.09, f"{difference:+.4f}  {verdict} with the tilt",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=vz.SIZE_NOTE,
                color=vz.PALETTE["vermillion"] if verdict == "worse" else vz.PALETTE["teal"])


# ---------------------------------------------------------------------------
# Figure 8 - sensitivity
# ---------------------------------------------------------------------------

def figure_08(sensitivity: pd.DataFrame) -> pathlib.Path:
    table = sensitivity.sort_values("tilt_strength")
    panels = [
        ("sharpe_ratio", "Sharpe ratio", "ratio", False),
        ("annualised_return", "Annualised return", "percent", False),
        ("average_turnover", "Average turnover", "percent", True),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(vz.WIDTH_FULL, vz.HEIGHT_PANEL))
    vz.figure_title(
        fig, "Sensitivity of the fusion result to the tilt strength",
        "Robustness check, not parameter selection. Strength 0.00 reproduces the base fund "
        "exactly; 0.25 was declared before the outcome was seen.",
    )

    strengths = table["tilt_strength"].to_numpy()
    for ax, (column, label, unit, higher_is_worse) in zip(axes, panels, strict=True):
        values = table[column].to_numpy()
        ax.plot(strengths, values, color=vz.PALETTE["slate"], linewidth=1.3, zorder=2)
        for strength, value in zip(strengths, values, strict=True):
            declared = np.isclose(strength, DECLARED_STRENGTH)
            ax.scatter([strength], [value], s=118 if declared else 58,
                       color=vz.method_color("Risk Parity + Sentiment") if declared
                       else vz.PALETTE["slate"],
                       marker="^" if declared else "o",
                       edgecolor="white", linewidth=0.9, zorder=4)
            ax.annotate(f"{value:.2%}" if unit == "percent" else f"{value:.3f}",
                        (strength, value),
                        xytext=(0, 12 if (declared or higher_is_worse) else -15),
                        textcoords="offset points", ha="center",
                        fontsize=vz.SIZE_NOTE, color=vz.INK if declared else vz.INK_SOFT,
                        fontweight="bold" if declared else "normal")
        ax.axvline(DECLARED_STRENGTH, color=vz.method_color("Risk Parity + Sentiment"),
                   linewidth=0.9, linestyle=(0, (4, 3)), alpha=0.75, zorder=1)
        direction = "rises with the tilt" if higher_is_worse else "falls as the tilt grows"
        vz.panel_title(ax, label, direction)
        ax.set_xlabel("Tilt strength")
        ax.set_xticks(strengths)
        ax.set_xticklabels([f"{s:.2f}" for s in strengths])
        if unit == "percent":
            ax.yaxis.set_major_formatter(vz.percent_formatter(1))
        pad = (values.max() - values.min()) * 0.35 or abs(values.mean()) * 0.1
        ax.set_ylim(values.min() - pad, values.max() + pad)
        ax.set_xlim(-0.04, 0.54)
    axes[0].set_ylabel("Value")

    handles = [
        Line2D([0], [0], color=vz.PALETTE["slate"], marker="o", markersize=5, linewidth=1.3,
               label="Sensitivity variant (not investable)"),
        Line2D([0], [0], color=vz.method_color("Risk Parity + Sentiment"), marker="^",
               markersize=7, linewidth=0, label="Declared specification, strength 0.25"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.135), ncol=2,
               fontsize=vz.SIZE_TICK, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.720, bottom=0.285, wspace=0.30)
    vz.source_note(
        fig, source="results/tables/fusion_sensitivity.csv",
        sample="Equity live period, 04 Jan 2021 to 29 Dec 2023, 753 observations",
        units="Sharpe as a ratio; return and turnover as decimal fractions",
        limitation="Four strengths on one sample: the decline in Sharpe is monotonic here, which "
                   "is descriptive of this period and is not a statistical test",
    )
    return vz.export(fig, FIGURES / "fig08_fusion_sensitivity.png")


# ---------------------------------------------------------------------------
# Figure 10 - Sharpe ratios across the fund shelf
# ---------------------------------------------------------------------------

def figure_10(metrics: pd.DataFrame) -> pathlib.Path:
    """Show the required cross-fund, cross-method Sharpe comparison explicitly."""
    display_method = {
        "Equal Weight": "Equal weight",
        "Minimum Variance": "Min variance",
        "Risk Parity": "Risk parity",
        "Maximum Sharpe": "Max Sharpe",
        "Risk Parity + Sentiment": "Risk parity + sentiment",
    }
    unlabelled = sorted(set(metrics["method"]) - set(display_method))
    if unlabelled:
        raise ValueError(f"figure 10 has no display label for method(s): {unlabelled}")
    fig, panels = family_panels(height=vz.HEIGHT_PANEL + 0.3, sharey=False)
    vz.figure_title(
        fig,
        "Risk-adjusted performance across the fund shelf",
        "Higher Sharpe ratios indicate more average excess return per unit of volatility; "
        "the assumed risk-free rate is zero.",
    )

    for family, ax in panels.items():
        rows = metrics[metrics["asset_family"] == family].copy()
        rows["method_rank"] = rows["method"].map(
            {method: rank for rank, method in enumerate(vz.METHOD_ORDER)}
        )
        rows = rows.sort_values("method_rank", ascending=False)
        positions = np.arange(len(rows))
        bars = ax.barh(
            positions,
            rows["sharpe_ratio"],
            color=[vz.method_color(method) for method in rows["method"]],
            height=0.58,
            alpha=0.92,
        )
        ax.set_yticks(positions, [display_method[method] for method in rows["method"]])
        ax.tick_params(axis="y", labelsize=7.8)
        ax.set_xlim(0.0, 1.25)
        ax.set_xlabel("Sharpe ratio")
        vz.panel_title(ax, family, f"{int(rows['periods_per_year'].iloc[0])} periods per year")
        for bar, value in zip(bars, rows["sharpe_ratio"], strict=True):
            ax.text(
                min(float(value) + 0.035, 1.20),
                bar.get_y() + bar.get_height() / 2,
                f"{float(value):.3f}",
                va="center",
                ha="left",
                fontsize=vz.SIZE_TICK,
                color=vz.INK,
            )

    vz.source_note(
        fig,
        source=SOURCE_METRICS,
        sample=("04 Jan 2021 to 29 Dec 2023 for Combined and Equity; "
                "01 Jan 2021 to 31 Dec 2023 for Crypto"),
        units="annualised Sharpe ratio",
        limitation="Family calendars differ; risk-free rate and transaction costs are zero",
    )
    fig.subplots_adjust(left=0.11, right=0.975, top=0.76, bottom=0.19, wspace=0.48)
    return vz.export(fig, FIGURES / "fig10_sharpe_ratios.png")


# ---------------------------------------------------------------------------
# Fact-sheet and holdings tables
# ---------------------------------------------------------------------------

def build_holdings_tables(
    weights: pd.DataFrame,
    metrics: pd.DataFrame,
    sector_map: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Ranked current holdings, the same holdings by sector, and a dust audit.

    Positions at or below `HOLDING_PRESENTATION_TOLERANCE` are optimiser dust
    and are excluded from these client-facing tables. The exclusion is audited:
    the dropped mass per fund must stay below `MAX_EXCLUDED_HOLDING_MASS`, so a
    genuinely small-but-real allocation can never vanish silently.
    """
    at_latest = weights[weights["is_latest_rebalance"]]
    latest = at_latest[at_latest["target_weight"] > HOLDING_PRESENTATION_TOLERANCE].copy()

    # Audit what the presentation threshold removed, before anything is shown.
    excluded = at_latest[
        (at_latest["target_weight"] > 0)
        & (at_latest["target_weight"] <= HOLDING_PRESENTATION_TOLERANCE)
    ]
    dropped_mass = excluded.groupby("fund_name")["target_weight"].sum()
    material = dropped_mass[dropped_mass > MAX_EXCLUDED_HOLDING_MASS]
    if not material.empty:
        raise ValueError(
            "the holdings presentation threshold would hide a material allocation: "
            f"{material.to_dict()} exceeds {MAX_EXCLUDED_HOLDING_MASS:g} - investigate the "
            "optimiser output rather than raising the threshold"
        )

    latest["sector_or_asset_class"] = np.where(
        latest["ticker"].map(asset_class_of) == CRYPTO_LABEL,
        CRYPTO_LABEL,
        latest["ticker"].map(sector_map),
    )
    if latest["sector_or_asset_class"].isna().any():
        unmapped = sorted(latest.loc[latest["sector_or_asset_class"].isna(), "ticker"].unique())
        raise ValueError(f"no sector for ticker(s): {unmapped}")

    latest = latest.rename(columns={"rebalance_date": "latest_rebalance_date"})
    latest["holding_rank"] = (
        latest.groupby("fund_name")["target_weight"]
        .rank(ascending=False, method="first").astype(int)
    )
    holdings = latest[[
        "fund_name", "asset_family", "method", "latest_rebalance_date", "ticker",
        "sector_or_asset_class", "target_weight", "holding_rank",
    ]].sort_values(["fund_name", "holding_rank", "ticker"]).reset_index(drop=True)

    allocations = (
        holdings.groupby(["fund_name", "asset_family", "method", "latest_rebalance_date",
                          "sector_or_asset_class"], as_index=False)["target_weight"].sum()
        .sort_values(["fund_name", "sector_or_asset_class"]).reset_index(drop=True)
    )
    # The retained allocations are NOT renormalised, so they may fall short of 1
    # by exactly the dust that was hidden. The tolerance therefore has to admit
    # the presentation threshold as well as ordinary float noise.
    allocation_tolerance = MAX_EXCLUDED_HOLDING_MASS + 1e-9
    sums = allocations.groupby("fund_name")["target_weight"].sum()
    # rtol=0.0 is required, not cosmetic: numpy's default rtol=1e-5 would add
    # 1e-5 * 1.0 to the bound here, making the effective tolerance ~1e-5 -
    # roughly a thousand times looser than the figure declared above.
    if not np.allclose(sums, 1.0, atol=allocation_tolerance, rtol=0.0):
        raise ValueError(
            f"aggregated allocations do not sum to 1 within {allocation_tolerance:g}: "
            f"{sums.to_dict()}"
        )

    combined = allocations[allocations["asset_family"] == "Combined"]
    classes = set(combined["sector_or_asset_class"])
    if CRYPTO_LABEL not in classes or len(classes) < 2:
        raise ValueError("Combined allocations are not split into equity sectors and crypto")

    audit = {
        "presentation_tolerance": HOLDING_PRESENTATION_TOLERANCE,
        "positions_at_latest_rebalance": len(at_latest),
        "positions_shown": len(holdings),
        "dust_positions_excluded": len(excluded),
        "funds_with_dust": int(dropped_mass.gt(0).sum()),
        "max_excluded_mass_any_fund": float(dropped_mass.max()) if len(dropped_mass) else 0.0,
        "largest_single_excluded_weight": (
            float(excluded["target_weight"].max()) if len(excluded) else 0.0
        ),
        "smallest_shown_weight": float(holdings["target_weight"].min()),
        "max_allocation_sum_error": float((sums - 1.0).abs().max()),
    }
    del metrics
    return holdings, allocations, audit


def build_fact_sheet(metrics: pd.DataFrame, holdings: pd.DataFrame) -> pd.DataFrame:
    """One machine-readable row per fund: performance plus current holdings."""
    columns = [
        "fund_name", "asset_family", "method", "live_start_date", "live_end_date",
        "periods_per_year", "estimation_window_days", "n_live_observations", "n_rebalances",
        "annualised_return", "annualised_volatility", "sharpe_ratio", "max_drawdown",
        "final_growth_of_1", "average_turnover", "max_turnover",
    ]
    sheet = metrics[columns].copy()

    grouped = holdings.groupby("fund_name")
    summary = pd.DataFrame({
        "latest_rebalance_date": grouped["latest_rebalance_date"].first(),
        "number_of_current_holdings": grouped["ticker"].nunique(),
        "maximum_current_weight": grouped["target_weight"].max(),
        "top_five_holdings": grouped.apply(
            lambda g: "; ".join(
                f"{row.ticker} {row.target_weight:.4f}"
                for row in g.nsmallest(5, "holding_rank").itertuples()
            ),
            include_groups=False,
        ),
    })
    sheet = sheet.merge(summary, left_on="fund_name", right_index=True, how="left")
    if sheet["number_of_current_holdings"].isna().any():
        raise ValueError("a fund has no current holdings")

    order = {name: index for index, name in enumerate(ordered_funds(metrics))}
    return sheet.sort_values("fund_name", key=lambda s: s.map(order)).reset_index(drop=True)


def build_manifest(paths: dict[int, pathlib.Path]) -> pd.DataFrame:
    """What each figure answers, what it reads, and its most important caveat."""
    equity_sample = ("04 Jan 2021 to 29 Dec 2023 (Combined, Equity); "
                     "01 Jan 2021 to 31 Dec 2023 (Crypto)")
    rows = [
        (1, "Risk and return map",
         "Where does each fund sit on the risk-return plane, within its family?",
         "performance_metrics.csv", equity_sample, "decimal fractions per year",
         "Cross-family samples are not date-matched; Crypto annualises with 365"),
        (2, "Growth of $1",
         "What did $1 invested at the first live date become?",
         "fund_returns.csv", equity_sample, "dollars per $1",
         "Log scale; zero transaction costs assumed"),
        (3, "Drawdowns",
         "How deep and how persistent were the losses?",
         "fund_returns.csv", equity_sample, "percent below the high-water mark",
         "Panels use independent y-scales so crypto does not flatten the others"),
        (4, "Current allocations",
         "What does each fund hold right now, by sector and asset class?",
         "fund_weights.csv, latest_fund_allocations.csv", "latest rebalance per fund",
         "percent of fund", "Target weights at the last rebalance, not drifted live weights"),
        (5, "Combined asset-class exposure",
         "How much crypto do the Combined funds actually hold through time?",
         "fund_weights.csv", "Jan 2021 to Dec 2023, 36 monthly rebalances",
         "percent of fund at rebalance",
         "Rebalance target weights only; weights drift between rebalances"),
        (6, "Sector sentiment index",
         "How did headline sentiment move across the ten equity sectors?",
         "sector_sentiment_index.csv", "02 Jan 2020 to 29 Dec 2023",
         "mean VADER compound score, -1 to +1",
         "48.9% of headlines score exactly zero; no-news ticker-days are neutral-filled"),
        (7, "Base versus sentiment-tilted fund",
         "Did the sentiment tilt improve Equity Risk Parity?",
         "fund_returns.csv, fusion_comparison.csv", "04 Jan 2021 to 29 Dec 2023",
         "dollars, percent, and ratio by panel",
         "The tilt reduced return and Sharpe on this one sample; costs are not charged"),
        (8, "Fusion sensitivity",
         "Is the fusion conclusion stable across tilt strengths?",
         "fusion_sensitivity.csv", "04 Jan 2021 to 29 Dec 2023",
         "ratio and decimal fractions",
         "Sensitivity analysis, not parameter selection; 0.25 was declared ex ante"),
        (10, "Sharpe ratios across funds and methods",
         "Which fund delivered the strongest risk-adjusted performance within each family?",
         "performance_metrics.csv", equity_sample, "annualised Sharpe ratio",
         "Cross-family samples are not date-matched; risk-free rate and costs are zero"),
    ]
    manifest = pd.DataFrame(rows, columns=[
        "figure_number", "short_title", "analytical_question", "input_artifacts",
        "sample_period", "units", "important_limitation",
    ])
    manifest.insert(1, "filename", manifest["figure_number"].map(lambda n: paths[n].name))
    manifest["source"] = "Own calculations from the precomputed Part B artifacts"
    return manifest[[
        "figure_number", "filename", "short_title", "analytical_question", "input_artifacts",
        "sample_period", "units", "source", "important_limitation",
    ]]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    vz.apply_style()
    artifacts = load_artifacts()
    checks = validate(artifacts)

    print("=== Inputs validated (no model result recomputed) ===")
    print(f"  funds                 : {len(checks['funds'])} unique across returns, weights, "
          f"and metrics")
    print(f"  growth reconstruction : max error {checks['max_growth_reconstruction_error']:.2e}")
    print(f"  drawdown reconstruction: max error "
          f"{checks['max_drawdown_reconstruction_error']:.2e} (high-water mark starts at $1)")
    print(f"  latest weight sums    : max |sum - 1| {checks['max_weight_sum_error']:.2e}")
    print(f"  sentiment             : {checks['sentiment_sectors']} sectors, unique date-sector "
          f"keys")
    print(f"  fusion sensitivity    : strengths {EXPECTED_STRENGTHS}, declared "
          f"{checks['declared_strength']}")

    sector_map = build_sector_map(artifacts["weights"], artifacts["sentiment"])
    holdings, allocations, audit = build_holdings_tables(
        artifacts["weights"], artifacts["metrics"], sector_map
    )
    print(f"  holdings shown        : {audit['positions_shown']} of "
          f"{audit['positions_at_latest_rebalance']} latest-rebalance positions "
          f"(threshold {audit['presentation_tolerance']:g}, presentation only)")
    print(f"  optimiser dust hidden : {audit['dust_positions_excluded']} position(s) across "
          f"{audit['funds_with_dust']} fund(s) | largest excluded weight "
          f"{audit['largest_single_excluded_weight']:.2e}, largest excluded mass per fund "
          f"{audit['max_excluded_mass_any_fund']:.2e}")
    print(f"  smallest weight shown : {audit['smallest_shown_weight']:.3e} | allocations still "
          f"sum to 1 within {audit['max_allocation_sum_error']:.2e} without renormalisation")
    fact_sheet = build_fact_sheet(artifacts["metrics"], holdings)

    print("\n=== Figures ===")
    paths = {
        1: figure_01(artifacts["metrics"]),
        2: figure_02(artifacts["returns"], artifacts["metrics"]),
        3: figure_03(artifacts["returns"]),
        4: figure_04(allocations, artifacts["metrics"]),
        5: figure_05(artifacts["weights"]),
        6: figure_06(artifacts["sentiment"]),
        7: figure_07(artifacts["returns"], artifacts["comparison"]),
        8: figure_08(artifacts["sensitivity"]),
        10: figure_10(artifacts["metrics"]),
    }
    for number, path in paths.items():
        size_kb = path.stat().st_size / 1024
        print(f"  fig{number:02d}  {path.relative_to(ROOT)!s:52s} {size_kb:7.0f} KB")

    manifest = build_manifest(paths)
    print("\n=== Tables ===")
    for frame, name in [
        (fact_sheet, "fund_fact_sheet_summary.csv"),
        (holdings, "current_fund_holdings.csv"),
        (allocations, "latest_fund_allocations.csv"),
        (manifest, "figure_manifest.csv"),
    ]:
        path = TABLES / name
        frame.to_csv(path, index=False, date_format="%Y-%m-%d")
        print(f"  {path.relative_to(ROOT)!s:52s} {len(frame):5d} rows x {frame.shape[1]} columns")

    print("\n  Model artifacts were read only - none was rewritten by this script.")


if __name__ == "__main__":
    main()
