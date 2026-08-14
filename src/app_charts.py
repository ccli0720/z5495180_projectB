"""Interactive Plotly charts for the app, in the project's visual language.

The colours and the reading conventions match `src/visuals.py` and the eight
static figures, so a fund looks the same in the app as it does in the report.
These are built directly with Plotly rather than importing `visuals`: nothing
here should trigger a Matplotlib render on a user interaction.

Design: restrained navy/slate chrome, teal for the systematic base evidence,
purple for the sentiment-tilted fund, amber reserved for warnings and negative
comparisons. Legends sit above the plot so they never cover data, and every axis
is formatted as a percentage, a dollar amount, or a plain ratio.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# --- Palette (aligned with src/visuals.py) ---------------------------------
NAVY = "#1F2A37"
SLATE = "#4C5B61"
SLATE_SOFT = "#7C8B93"
CANVAS = "#FFFFFF"
GRID = "#E4E7E4"
ZERO = "#98A2A8"

TEAL = "#009E73"        # systematic base evidence
PURPLE = "#7B52AB"      # the sentiment-tilted fund
MAGENTA = "#CC79A7"     # Maximum Sharpe (Okabe-Ito; not gold, which is Crypto)
BLUE = "#0072B2"
VERMILLION = "#D55E00"
AMBER = "#B45309"       # warnings and negative comparisons only
GOLD = "#E69F00"

# Method colours, identical to the locked figures.
METHOD_COLORS = {
    "Equal Weight": BLUE,
    "Minimum Variance": VERMILLION,
    "Risk Parity": TEAL,
    "Maximum Sharpe": MAGENTA,
    "Risk Parity + Sentiment": PURPLE,
}
# Colour carries the method (matching the static figures); the dash carries the
# asset family, so Combined and Equity Equal Weight - same method, same colour -
# stay distinguishable when compared side by side.
FAMILY_DASH = {"Combined": "solid", "Equity": "dash", "Crypto": "dot"}
ASSET_CLASS_COLORS = {"Crypto": GOLD}

# Marker symbol carries the asset family on the risk-return scatter, so colour
# is free to carry the method truthfully.
FAMILY_SYMBOLS = {"Combined": "circle", "Equity": "square", "Crypto": "diamond"}
FAMILY_SYMBOL_FALLBACK = "x"

# A stable style for each of the ten published sectors. Ten categories exceed
# any comfortable colourblind-safe palette, so a colour may repeat only when the
# dash differs: every (colour, dash) pair below is unique, and a sector always
# gets the same style whatever order it was selected in.
SECTOR_STYLES: dict[str, tuple[str, str]] = {
    "Comm":        (TEAL, "solid"),
    "Consumer":    (BLUE, "solid"),
    "Energy":      (PURPLE, "solid"),
    "Financials":  (VERMILLION, "solid"),
    "Healthcare":  (SLATE, "solid"),
    "Industrials": (TEAL, "dash"),
    "Materials":   (BLUE, "dash"),
    "RealEstate":  (PURPLE, "dash"),
    "Tech":        (VERMILLION, "dash"),
    "Utilities":   (SLATE, "dash"),
}
# An unpublished sector still plots, in a neutral dotted grey that no mapped
# sector uses, rather than colliding with a real one.
SECTOR_STYLE_FALLBACK = (SLATE_SOFT, "dot")

FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
HEIGHT = 380
HEIGHT_TALL = 460


def method_color(method: str, fallback: str = SLATE) -> str:
    return METHOD_COLORS.get(method, fallback)


def family_dash(family: str) -> str:
    """Line style by asset family; colour is reserved for the method."""
    return FAMILY_DASH.get(family, "solid")


def family_symbol(family: str) -> str:
    """Marker shape by asset family, for the risk-return scatter."""
    return FAMILY_SYMBOLS.get(family, FAMILY_SYMBOL_FALLBACK)


def sector_style(sector: str) -> tuple[str, str]:
    """Stable (colour, dash) for a sector, independent of selection order."""
    return SECTOR_STYLES.get(sector, SECTOR_STYLE_FALLBACK)


def sector_color(name: str, index: int = 0) -> str:
    """Crypto keeps its own accent; equity sectors share one calm colour.

    Each bar is directly labelled, so hue carries no extra meaning here - and a
    rotating palette would repeat itself once past eight sectors.
    """
    del index
    return ASSET_CLASS_COLORS.get(name, TEAL)


def _base_layout(fig: go.Figure, *, height: int = HEIGHT, legend: bool = True,
                 y_title: str = "", x_title: str = "") -> go.Figure:
    """One layout for every chart: legend above the data, quiet grid, no clutter."""
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 56 if legend else 24, "b": 8},
        paper_bgcolor=CANVAS,
        plot_bgcolor=CANVAS,
        font={"family": FONT, "size": 13, "color": NAVY},
        hovermode="x unified",
        hoverlabel={"bgcolor": "white", "font_size": 12, "bordercolor": GRID},
        showlegend=legend,
        legend={
            "orientation": "h", "yanchor": "bottom", "y": 1.02,
            "xanchor": "left", "x": 0, "title": None,
            "bgcolor": "rgba(0,0,0,0)", "font": {"size": 12},
        },
        dragmode=False,
    )
    fig.update_xaxes(
        title_text=x_title, showgrid=False, zeroline=False,
        linecolor=GRID, ticks="outside", tickcolor=GRID, tickfont={"color": SLATE},
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_title, gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)",
        ticks="", tickfont={"color": SLATE}, automargin=True,
    )
    return fig


def empty_chart(message: str) -> go.Figure:
    """A calm placeholder instead of a broken axis when nothing is selected."""
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False,
                       font={"family": FONT, "size": 13, "color": SLATE_SOFT},
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_layout(height=220, paper_bgcolor=CANVAS, plot_bgcolor=CANVAS,
                      margin={"l": 8, "r": 8, "t": 8, "b": 8},
                      xaxis={"visible": False}, yaxis={"visible": False})
    return fig


# ---------------------------------------------------------------------------
# Fund evidence
# ---------------------------------------------------------------------------

def risk_return_scatter(comparison: pd.DataFrame) -> go.Figure:
    """Annualised return against volatility, one marker per fund.

    Dual encoding, and the legend states both halves of it:
      - colour  = portfolio method (one real trace per method, so the coloured
                  legend swatch means exactly what it shows);
      - symbol  = asset family (circle Combined, square Equity, diamond Crypto),
                  carried by a second, greyed legend group that never implies a
                  colour meaning.
    Marker size still grows with the Sharpe ratio.
    """
    if comparison.empty:
        return empty_chart("Select at least one fund to plot.")

    fig = go.Figure()
    for method in [m for m in METHOD_COLORS if m in set(comparison["method"])]:
        rows = comparison[comparison["method"] == method]
        fig.add_trace(go.Scatter(
            x=rows["annualised_volatility"], y=rows["annualised_return"],
            # No text labels: colour and symbol already identify every fund, so a
            # printed family name would be redundant and, with the full shelf in a
            # small panel, would collide. Hover carries the full identity.
            mode="markers", name=str(method), legendgroup="method",
            legendgrouptitle_text="Method (colour)",
            marker={
                "size": [max(13.0, 13.0 + 15.0 * float(s)) for s in rows["sharpe_ratio"]],
                "color": method_color(method),
                "symbol": [family_symbol(f) for f in rows["asset_family"]],
                "line": {"width": 1.4, "color": "white"},
                "opacity": 0.92,
            },
            customdata=rows[["fund_name", "sharpe_ratio", "periods_per_year"]].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Annualised return %{y:.2%}"
                "<br>Annualised volatility %{x:.2%}"
                "<br>Sharpe ratio %{customdata[1]:.3f}"
                "<br>Annualised with %{customdata[2]} periods per year<extra></extra>"
            ),
        ))

    # Symbol key: shape only, in a neutral grey so no colour meaning is implied.
    for family in [f for f in FAMILY_SYMBOLS if f in set(comparison["asset_family"])]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=str(family),
            legendgroup="family", legendgrouptitle_text="Family (symbol)",
            marker={"size": 10, "color": SLATE_SOFT, "symbol": family_symbol(family),
                    "line": {"width": 1.2, "color": "white"}},
            hoverinfo="skip", showlegend=True,
        ))

    _base_layout(fig, y_title="Annualised return", x_title="Annualised volatility")
    fig.update_layout(legend={"groupclick": "toggleitem"})
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return fig


def growth_chart(returns: pd.DataFrame, funds: list[str], *, log_scale: bool = True
                 ) -> go.Figure:
    """Growth of $1, log scale by default, dollar ticks."""
    if returns.empty or not funds:
        return empty_chart("Select at least one fund to plot its growth of $1.")

    fig = go.Figure()
    for fund in funds:
        rows = returns[returns["fund_name"] == fund]
        if rows.empty:
            continue
        method = str(rows["method"].iloc[0])
        family = str(rows["asset_family"].iloc[0])
        fig.add_trace(go.Scatter(
            x=rows["date"], y=rows["growth_of_1"], name=fund, mode="lines",
            line={"color": method_color(method), "width": 1.7,
                  "dash": family_dash(family)},
            hovertemplate="<b>" + fund + "</b>: $%{y:,.3f}<extra></extra>",
        ))
    fig.add_hline(y=1.0, line={"color": ZERO, "width": 1, "dash": "dot"})
    _base_layout(fig, y_title="Growth of $1")
    fig.update_yaxes(tickprefix="$", tickformat=",.2f",
                     type="log" if log_scale else "linear")
    return fig


def drawdown_chart(returns: pd.DataFrame, funds: list[str]) -> go.Figure:
    """Drawdown from the running high-water mark, which starts at the initial $1."""
    if returns.empty or not funds:
        return empty_chart("Select at least one fund to plot its drawdown.")

    fig = go.Figure()
    for fund in funds:
        rows = returns[returns["fund_name"] == fund]
        if rows.empty:
            continue
        method = str(rows["method"].iloc[0])
        family = str(rows["asset_family"].iloc[0])
        fig.add_trace(go.Scatter(
            x=rows["date"], y=rows["drawdown"], name=fund, mode="lines",
            line={"color": method_color(method), "width": 1.4,
                  "dash": family_dash(family)},
            hovertemplate="<b>" + fund + "</b>: %{y:.2%}<extra></extra>",
        ))
    fig.add_hline(y=0.0, line={"color": ZERO, "width": 1})
    _base_layout(fig, y_title="Drawdown")
    fig.update_yaxes(tickformat=".0%")
    return fig


def holdings_bar(holdings: pd.DataFrame, *, top: int = 15) -> go.Figure:
    """Largest current positions, target weight at the latest rebalance."""
    if holdings.empty:
        return empty_chart("This fund has no published holdings.")

    rows = holdings.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=rows["target_weight"], y=rows["ticker"], orientation="h",
        marker={"color": TEAL, "line": {"width": 0}},
        hovertemplate="<b>%{y}</b>: %{x:.2%}<extra></extra>",
        text=[f"{w:.2%}" for w in rows["target_weight"]],
        textposition="outside", textfont={"size": 11, "color": SLATE},
        cliponaxis=False,
    ))
    shown = min(top, len(holdings))
    _base_layout(fig, height=max(260, 26 * shown + 90), legend=False,
                 x_title="Target weight")
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID,
                     range=[0, float(rows["target_weight"].max()) * 1.22])
    fig.update_yaxes(type="category")
    return fig


def allocation_bar(allocation: pd.DataFrame, *,
                   value_column: str = "target_weight",
                   label_column: str = "sector_or_asset_class") -> go.Figure:
    """Sector / asset-class split, crypto in its own accent colour."""
    if allocation.empty:
        return empty_chart("No allocation to display yet.")

    rows = allocation.sort_values(value_column, ascending=True)
    colors = [sector_color(str(name), i) for i, name in enumerate(rows[label_column])]
    fig = go.Figure(go.Bar(
        x=rows[value_column], y=rows[label_column], orientation="h",
        marker={"color": colors, "line": {"width": 0}},
        hovertemplate="<b>%{y}</b>: %{x:.2%}<extra></extra>",
        text=[f"{v:.1%}" for v in rows[value_column]],
        textposition="outside", textfont={"size": 11, "color": SLATE},
        cliponaxis=False,
    ))
    _base_layout(fig, height=max(240, 28 * len(rows) + 80), legend=False,
                 x_title="Share of portfolio")
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID,
                     range=[0, float(rows[value_column].max()) * 1.24])
    fig.update_yaxes(type="category")
    return fig


def comparison_bar(comparison: pd.DataFrame, metric: str, title: str,
                   *, percent: bool = True) -> go.Figure:
    """One metric across the selected funds, coloured by method."""
    if comparison.empty:
        return empty_chart("Select at least one fund.")

    rows = comparison.sort_values(metric, ascending=True)
    fig = go.Figure(go.Bar(
        x=rows[metric], y=rows["fund_name"], orientation="h",
        marker={"color": [method_color(m) for m in rows["method"]], "line": {"width": 0}},
        text=[f"{v:.2%}" if percent else f"{v:.3f}" for v in rows[metric]],
        textposition="outside", textfont={"size": 11, "color": SLATE},
        hovertemplate="<b>%{y}</b>: %{x}<extra></extra>",
        cliponaxis=False,
    ))
    _base_layout(fig, height=max(240, 30 * len(rows) + 80), legend=False, x_title=title)
    span = float(rows[metric].max()) - min(0.0, float(rows[metric].min()))
    fig.update_xaxes(tickformat=".0%" if percent else ".2f", showgrid=True, gridcolor=GRID,
                     range=[min(0.0, float(rows[metric].min()) * 1.25),
                            float(rows[metric].max()) + span * 0.22])
    fig.update_yaxes(type="category")
    return fig


# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------

def sentiment_chart(series: pd.DataFrame, *, show_daily: bool = True,
                    rolling_window: int = 20) -> go.Figure:
    """Faint daily series under a clear rolling mean, one colour per sector."""
    if series.empty:
        return empty_chart("Select at least one sector to plot its sentiment.")

    fig = go.Figure()
    for sector, rows in series.groupby("sector", sort=True):
        color, dash = sector_style(str(sector))
        if show_daily:
            # Same colour as its rolling line, but faint and solid so the
            # rolling line stays the dominant mark.
            fig.add_trace(go.Scatter(
                x=rows["date"], y=rows["value"], name=f"{sector} (daily)",
                mode="lines", line={"color": color, "width": 0.5},
                opacity=0.16, hoverinfo="skip", showlegend=False,
            ))
        fig.add_trace(go.Scatter(
            x=rows["date"], y=rows["rolling"], name=str(sector), mode="lines",
            line={"color": color, "width": 2.0, "dash": dash},
            hovertemplate=f"<b>{sector}</b>: %{{y:.4f}}<extra></extra>",
        ))
    fig.add_hline(y=0.0, line={"color": ZERO, "width": 1})
    _base_layout(fig, height=HEIGHT_TALL,
                 y_title=f"Sentiment index ({rolling_window}-day mean)")
    fig.update_yaxes(tickformat=".2f")
    return fig


def coverage_chart(series: pd.DataFrame) -> go.Figure:
    """Share of each sector's five tickers carrying news, as a rolling mean."""
    if series.empty:
        return empty_chart("Select at least one sector.")

    fig = go.Figure()
    for sector, rows in series.groupby("sector", sort=True):
        color, dash = sector_style(str(sector))
        smoothed = rows["coverage_rate"].rolling(20, min_periods=20).mean()
        fig.add_trace(go.Scatter(
            x=rows["date"], y=smoothed, name=str(sector), mode="lines",
            line={"color": color, "width": 1.6, "dash": dash},
            hovertemplate=f"<b>{sector}</b>: %{{y:.0%}}<extra></extra>",
        ))
    _base_layout(fig, height=300, y_title="Tickers covered (20-day mean)")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig


def fusion_effect_chart(comparison: pd.DataFrame) -> go.Figure:
    """Base against sentiment-tilted, one small panel per metric unit."""
    metrics = {
        "annualised_return": ("Annualised return", True),
        "annualised_volatility": ("Annualised volatility", True),
        "sharpe_ratio": ("Sharpe ratio", False),
        "average_turnover": ("Average turnover", True),
    }
    rows = comparison[comparison["metric"].isin(metrics)]
    if rows.empty:
        return empty_chart("Fusion comparison unavailable.")

    labels, base_values, fused_values, adverse = [], [], [], []
    for metric, (label, _percent) in metrics.items():
        row = rows[rows["metric"] == metric]
        if row.empty:
            continue
        labels.append(label)
        base_values.append(float(row["base_value"].iloc[0]))
        fused_values.append(float(row["fused_value"].iloc[0]))
        # The verdict comes from the locked comparison table, not from the sign:
        # a rise is bad for turnover and good for return.
        adverse.append(str(row["fusion_effect"].iloc[0]) == "reduced")

    # Percent and ratio units cannot share an axis, so plot the relative change.
    relative = [
        (fused - base) / abs(base) if base else 0.0
        for base, fused in zip(base_values, fused_values, strict=True)
    ]
    fig = go.Figure(go.Bar(
        x=relative, y=labels, orientation="h",
        marker={"color": [AMBER if bad else TEAL for bad in adverse], "line": {"width": 0}},
        text=[f"{value:+.1%}" for value in relative],
        textposition="outside", textfont={"size": 11, "color": SLATE},
        hovertemplate="<b>%{y}</b>: %{x:+.2%} relative change<extra></extra>",
        cliponaxis=False,
    ))
    fig.add_vline(x=0.0, line={"color": ZERO, "width": 1})
    _base_layout(fig, height=280, legend=False,
                 x_title="Change with the sentiment tilt, relative to the base fund")
    low, high = min(relative), max(relative)
    pad = max(abs(low), abs(high)) * 0.35 or 0.05
    fig.update_xaxes(tickformat="+.0%", showgrid=True, gridcolor=GRID,
                     range=[low - pad, high + pad])
    fig.update_yaxes(type="category")
    return fig


def sensitivity_chart(sensitivity: pd.DataFrame) -> go.Figure:
    """Sharpe against tilt strength, with the declared specification marked."""
    rows = sensitivity.sort_values("tilt_strength")
    declared = rows[rows["is_declared_specification"]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rows["tilt_strength"], y=rows["sharpe_ratio"], mode="lines+markers",
        name="Sensitivity variant", line={"color": SLATE, "width": 1.8},
        marker={"size": 9, "color": SLATE},
        hovertemplate="Tilt %{x:.2f}: Sharpe %{y:.3f}<extra></extra>",
    ))
    if not declared.empty:
        fig.add_trace(go.Scatter(
            x=declared["tilt_strength"], y=declared["sharpe_ratio"], mode="markers",
            name="Declared specification (0.25)",
            marker={"size": 16, "color": PURPLE, "symbol": "triangle-up",
                    "line": {"width": 1.4, "color": "white"}},
            hovertemplate="Declared 0.25: Sharpe %{y:.3f}<extra></extra>",
        ))
    _base_layout(fig, height=320, y_title="Sharpe ratio", x_title="Sentiment tilt strength")
    fig.update_xaxes(tickvals=list(rows["tilt_strength"]), tickformat=".2f")
    fig.update_yaxes(tickformat=".2f")
    return fig


# ---------------------------------------------------------------------------
# Fund-level sentiment evidence
# ---------------------------------------------------------------------------
#
# Three charts over the validated sentiment-link tables. None of them encodes a
# judgement: there is no green-good / red-bad axis anywhere, because "high news
# tone" is not good news and "low" is not bad news - both are positions against a
# sector's own past readings. Colour separates COVERED from NOT COVERED, and
# nothing else.

MOOD_STATE_ORDER = ("low", "normal", "high")
SIGNAL_UNAVAILABLE = "Not available"


def _as_of_label(exposure: pd.DataFrame) -> str:
    """`Target weight at 01 Dec 2023`, taken from the data rather than typed."""
    stamp = pd.to_datetime(exposure["as_of_date"]).max()
    return f"Target weight at {stamp:%d %b %Y}"


def sentiment_exposure_bar(exposure: pd.DataFrame) -> go.Figure:
    """Where one fund's money sits, split by whether the news index covers it.

    Two colours, one meaning: TEAL for a sector the equity news index scores,
    SLATE_SOFT for weight it does not cover - a cryptocurrency sleeve, most
    often. That is a statement about DATA COVERAGE, not about quality, and the
    chart never suggests the sentiment reading moved these weights: for twelve of
    the thirteen funds the weights are return-only, and the covered/uncovered
    split says only which holdings a sentiment reading is even about.

    A sector with no signal shows "Not available" rather than 0.00, because zero
    is a real reading on a -1 to +1 scale and would be read as neutral news.
    """
    if exposure.empty:
        return empty_chart("No exposure to display for this fund.")

    rows = exposure.sort_values(["weight", "category"], ascending=[True, False],
                                kind="mergesort")
    covered = rows["is_sentiment_mapped"].astype(bool)
    colors = [TEAL if flag else SLATE_SOFT for flag in covered]

    signals = [SIGNAL_UNAVAILABLE if pd.isna(value) else f"{float(value):+.4f}"
               for value in rows["sector_signal"]]
    labels = list(rows["coverage_label"]) if "coverage_label" in rows.columns else [
        "Covered by equity news" if flag else "Not covered by this news dataset"
        for flag in covered
    ]

    fig = go.Figure(go.Bar(
        x=rows["weight"], y=rows["category"], orientation="h",
        marker={"color": colors, "line": {"width": 0}},
        customdata=list(zip(labels, signals, strict=True)),
        hovertemplate=("<b>%{y}</b>: %{x:.2%}<br>%{customdata[0]}"
                       "<br>Sector news reading: %{customdata[1]}<extra></extra>"),
        text=[f"{value:.1%}" for value in rows["weight"]],
        textposition="outside", textfont={"size": 11, "color": SLATE},
        cliponaxis=False,
    ))
    _base_layout(fig, height=max(240, 28 * len(rows) + 90), legend=False,
                 x_title=_as_of_label(rows))
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID,
                     range=[0, float(rows["weight"].max()) * 1.26])
    fig.update_yaxes(type="category")
    return fig


def mood_period_return_bar(summary: pd.DataFrame) -> go.Figure:
    """What one fund did during low, normal and high news-tone periods.

    The three bars share one colour on purpose. Colouring them by outcome would
    say that a mood state is good or bad, when the state only describes where the
    news tone sat against its own history. The order is the mood scale, never the
    returns, so the chart cannot be read as a ranking of periods.

    No error bars: this table carries no state-specific standard error, and
    drawing one from the fund-level HAC estimate would attach the wrong
    uncertainty to the wrong number.
    """
    if summary.empty:
        return empty_chart("No mood-period history to display for this fund.")

    rows = summary.copy()
    order = pd.Categorical(rows["mood_state"], categories=MOOD_STATE_ORDER, ordered=True)
    rows = (rows.assign(_order=order).sort_values("_order", kind="mergesort")
            .drop(columns="_order"))

    labels = list(rows["relative_state_label"]) if "relative_state_label" in rows.columns \
        else list(rows["mood_state"])
    customdata = list(zip(
        rows["n_days"], rows["n_episodes"], rows["share_positive_days"],
        [f"{pd.Timestamp(value):%d %b %Y}" for value in rows["first_date"]],
        [f"{pd.Timestamp(value):%d %b %Y}" for value in rows["last_date"]],
        strict=True,
    ))
    fig = go.Figure(go.Bar(
        x=labels, y=rows["annualised_mean_return"],
        marker={"color": TEAL, "line": {"width": 0}},
        customdata=customdata,
        hovertemplate=("<b>%{x}</b><br>Historical annualised mean return: %{y:.2%}"
                       "<br>Days: %{customdata[0]:,}<br>Separate episodes: %{customdata[1]}"
                       "<br>Share of positive days: %{customdata[2]:.1%}"
                       "<br>%{customdata[3]} to %{customdata[4]}<extra></extra>"),
        text=[f"{value:.1%}" for value in rows["annualised_mean_return"]],
        textposition="outside", textfont={"size": 11, "color": SLATE},
        cliponaxis=False,
    ))
    _base_layout(fig, height=320, legend=False,
                 y_title="Historical annualised mean return")
    fig.update_yaxes(tickformat=".0%", zeroline=True, zerolinecolor=ZERO,
                     zerolinewidth=1)
    fig.update_xaxes(type="category")
    fig.update_layout(hovermode="closest")
    return fig


def mood_contrast_interval_chart(contrast: dict) -> go.Figure:
    """One fund's high-minus-low difference, with its resampled interval.

    A point and a line, drawn in neutral navy and slate, plus a zero reference so
    a reader can see for themselves where the interval sits. Deliberately absent:
    any verdict. The chart does not say significant or insignificant, does not
    colour the interval by which side of zero it falls on, and makes no claim
    that news tone caused the difference.
    """
    if not contrast:
        return empty_chart("No mood-period contrast to display for this fund.")

    estimate = float(contrast["high_minus_low_annualised"])
    low = float(contrast["bootstrap_ci_low"])
    high = float(contrast["bootstrap_ci_high"])
    standard_error = float(contrast["newey_west_se"])
    row_label = "High mood minus low mood"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[low, high], y=[row_label, row_label], mode="lines",
        line={"color": SLATE, "width": 6}, opacity=0.55,
        hovertemplate=(f"Resampled interval: {low:.2%} to {high:.2%}<extra></extra>"),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[estimate], y=[row_label], mode="markers",
        marker={"color": NAVY, "size": 13, "line": {"width": 0}},
        hovertemplate=(
            f"Historical annualised difference: {estimate:.2%}"
            f"<br>Resampled interval: {low:.2%} to {high:.2%}"
            f"<br>Newey-West standard error: {standard_error:.2%}<extra></extra>"
        ),
        showlegend=False,
    ))

    span = max(abs(low), abs(high), abs(estimate)) or 1.0
    fig.add_shape(type="line", x0=0.0, x1=0.0, y0=-0.5, y1=0.5,
                  line={"color": ZERO, "width": 1, "dash": "dot"})
    _base_layout(fig, height=200, legend=False,
                 x_title="Historical annualised return difference")
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID,
                     zeroline=True, zerolinecolor=ZERO, zerolinewidth=1,
                     range=[-span * 1.25, span * 1.25])
    fig.update_yaxes(type="category")
    fig.update_layout(hovermode="closest")
    return fig


__all__ = [
    "AMBER",
    "CANVAS",
    "GRID",
    "METHOD_COLORS",
    "MOOD_STATE_ORDER",
    "NAVY",
    "PURPLE",
    "SIGNAL_UNAVAILABLE",
    "SLATE",
    "TEAL",
    "allocation_bar",
    "comparison_bar",
    "coverage_chart",
    "drawdown_chart",
    "empty_chart",
    "family_dash",
    "family_symbol",
    "fusion_effect_chart",
    "growth_chart",
    "holdings_bar",
    "method_color",
    "mood_contrast_interval_chart",
    "mood_period_return_bar",
    "risk_return_scatter",
    "sector_color",
    "sector_style",
    "sensitivity_chart",
    "sentiment_chart",
    "sentiment_exposure_bar",
]
