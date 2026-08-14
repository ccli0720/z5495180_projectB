"""The project's own visual system for the Part B exhibits.

One place defines every colour, font size, formatter, and export setting, so all
eight figures read as one family rather than eight separate charts.

Design decisions
----------------
Palette: built on Okabe-Ito, which is distinguishable under the common forms of
colour blindness and stays legible in greyscale because the four method colours
also differ in lightness. It is not the repo's FT template - this project uses a
light neutral canvas, a single teal-to-vermillion method ramp ordered by how
concentrated the method is, and one reserved accent for the sentiment extension.

Method colours are fixed globally: Equal Weight (blue) is the naive baseline,
Minimum Variance (vermillion) the most concentrated, Risk Parity (teal) the
middle ground, and Risk Parity + Sentiment (purple) the extension - a
deliberately different hue family so the fused fund never looks like another
base method.

Typography: one sans stack, four sizes only (title, subtitle/axis, tick, note).
Grid: horizontal only, behind the data, low contrast.

Export: 300 DPI minimum, deterministic, A4/Word-safe widths in inches.
"""
from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, PercentFormatter

# --- Canvas and ink --------------------------------------------------------
CANVAS = "#FBFBF9"          # warm near-white, softer than pure white in Word
INK = "#1A1A1A"             # body text
INK_SOFT = "#5B5B5B"        # secondary text and notes
GRID = "#DEDEDA"
AXIS = "#9A9A94"
ZERO_LINE = "#7A7A74"

# --- Okabe-Ito derived palette (colourblind-safe) --------------------------
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "teal": "#009E73",
    "purple": "#7B52AB",
    "gold": "#E69F00",
    "sky": "#56B4E9",
    "magenta": "#CC79A7",
    "slate": "#4C5B61",
}

# Fixed method colours - identical in every figure.
METHOD_COLORS = {
    "Equal Weight": PALETTE["blue"],
    "Minimum Variance": PALETTE["vermillion"],
    "Risk Parity": PALETTE["teal"],
    "Risk Parity + Sentiment": PALETTE["purple"],
    # Okabe-Ito magenta: unused by any other method, and NOT gold, which is
    # already the Crypto asset-class accent and would collide in figures 02-05.
    "Maximum Sharpe": PALETTE["magenta"],
}
# Maximum Sharpe and the sentiment extension also get distinct markers and dash
# patterns, so they survive greyscale printing and overlapping lines - magenta
# and purple are close in luminance, so shape carries the distinction too.
METHOD_MARKERS = {
    "Equal Weight": "o",
    "Minimum Variance": "s",
    "Risk Parity": "D",
    "Risk Parity + Sentiment": "^",
    "Maximum Sharpe": "P",
}
METHOD_DASHES = {
    "Equal Weight": (None, None),
    "Minimum Variance": (None, None),
    "Risk Parity": (None, None),
    "Risk Parity + Sentiment": (4.5, 1.6),
    "Maximum Sharpe": (1.4, 1.4),
}
FAMILY_ORDER = ["Combined", "Equity", "Crypto"]
METHOD_ORDER = ["Equal Weight", "Minimum Variance", "Risk Parity", "Maximum Sharpe",
                "Risk Parity + Sentiment"]

# Asset-class / sector accents for allocation exhibits.
ASSET_CLASS_COLORS = {"Equity": PALETTE["blue"], "Crypto": PALETTE["gold"]}

# --- Typography ------------------------------------------------------------
FONT_STACK = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
SIZE_TITLE = 13.0
SIZE_PANEL = 10.5
SIZE_LABEL = 9.5
SIZE_TICK = 8.5
SIZE_NOTE = 7.6

# --- A4 / Word geometry (inches) ------------------------------------------
# A4 portrait with 2.5 cm margins leaves ~16.1 cm ≈ 6.3 in of text width; these
# widths land inside that once Word scales them, at 300 DPI or better.
WIDTH_FULL = 9.6
WIDTH_HALF = 4.8
HEIGHT_SHORT = 3.6
HEIGHT_PANEL = 4.4
HEIGHT_TALL = 6.4
EXPORT_DPI = 300

# Bottom space reserved for the source note, as a fraction of figure height.
NOTE_SPACE = {"short": 0.20, "panel": 0.17, "tall": 0.12}


def rc_params() -> dict:
    """The project's Matplotlib settings - no raw library defaults survive."""
    return {
        "figure.facecolor": CANVAS,
        "figure.dpi": 110,
        "savefig.facecolor": CANVAS,
        "savefig.dpi": EXPORT_DPI,
        "savefig.bbox": None,          # deterministic canvas size, no auto-crop
        "axes.facecolor": CANVAS,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "axes.labelsize": SIZE_LABEL,
        "axes.titlesize": SIZE_PANEL,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 1.0,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "font.size": SIZE_LABEL,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelsize": SIZE_TICK,
        "ytick.labelsize": SIZE_TICK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": SIZE_TICK,
        "legend.handlelength": 2.2,
        "legend.borderaxespad": 0.2,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0.6,
        "image.cmap": "RdBu_r",
    }


def apply_style() -> None:
    """Install the project style for the rest of the process."""
    mpl.rcParams.update(rc_params())


def method_color(method: str) -> str:
    return METHOD_COLORS.get(method, PALETTE["slate"])


def method_marker(method: str) -> str:
    return METHOD_MARKERS.get(method, "o")


def method_dashes(method: str):
    return METHOD_DASHES.get(method, (None, None))


# --- Formatters ------------------------------------------------------------

def percent_formatter(decimals: int = 0) -> PercentFormatter:
    """Decimal fractions (0.15) rendered as percentages (15%)."""
    return PercentFormatter(xmax=1.0, decimals=decimals)


def dollar_formatter() -> FuncFormatter:
    """Growth-of-$1 ticks as dollars - never a bare 'x' multiple."""
    def render(value, _position):
        if value >= 10:
            return f"${value:,.0f}"
        if value >= 1:
            return f"${value:,.1f}"
        return f"${value:,.2f}"
    return FuncFormatter(render)


def dollar_log_ticks(ax, values, candidates=None) -> None:
    """A readable round-dollar ladder on a log y-axis."""
    ladder = candidates or [0.1, 0.2, 0.3, 0.5, 0.75, 0.9, 1, 1.1, 1.25, 1.5, 1.75,
                            2, 2.5, 3, 4, 5, 7.5, 10, 15, 20, 35, 50]
    low, high = float(min(values)), float(max(values))
    keep = [v for v in ladder if low * 0.92 <= v <= high * 1.08]
    if len(keep) < 2:
        keep = [round(low, 2), round(high, 2)]
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(keep))
    ax.yaxis.set_major_formatter(dollar_formatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def year_axis(ax, series_index) -> None:
    """Sparse year ticks - never rotated date labels."""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    low, high = series_index.min(), series_index.max()
    pad = (high - low) / 60
    ax.set_xlim(low - pad, high + pad)


# --- Titles, notes, and panels --------------------------------------------

def figure_title(fig, title: str, subtitle: str | None = None, y: float = 0.985) -> None:
    """A concise bold title, optionally over one explanatory line."""
    fig.suptitle(title, x=0.012, ha="left", va="top", y=y,
                 fontsize=SIZE_TITLE, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, y - 0.052, subtitle, ha="left", va="top",
                 fontsize=SIZE_LABEL, color=INK_SOFT)


def source_note(fig, *, source: str, sample: str, units: str,
                limitation: str | None = None, y: float = 0.012) -> None:
    """The standing footer: sample period, units, source, and the caveat."""
    parts = [f"Sample: {sample}", f"Units: {units}", f"Source: {source}"]
    if limitation:
        parts.append(f"Note: {limitation}")
    fig.text(0.012, y, "  |  ".join(parts), ha="left", va="bottom",
             fontsize=SIZE_NOTE, color=INK_SOFT, wrap=True)


def panel_title(ax, title: str, subtitle: str | None = None) -> None:
    """Bold panel label with an optional grey line beneath it.

    Both lines are drawn as axes text rather than via `set_title`, so the
    subtitle sits in its own row instead of overprinting the title.
    """
    if subtitle:
        ax.text(0.0, 1.145, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=SIZE_PANEL, fontweight="bold", color=INK)
        ax.text(0.0, 1.020, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=SIZE_TICK, color=INK_SOFT)
    else:
        ax.text(0.0, 1.030, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=SIZE_PANEL, fontweight="bold", color=INK)


def zero_line(ax, axis: str = "y") -> None:
    if axis == "y":
        ax.axhline(0.0, color=ZERO_LINE, linewidth=0.9, zorder=1)
    else:
        ax.axvline(0.0, color=ZERO_LINE, linewidth=0.9, zorder=1)


def method_legend(fig, methods, *, ncol: int | None = None, y: float = 0.055,
                  with_markers: bool = False):
    """One shared legend below the panels, never on top of the data."""
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=method_color(m), linewidth=2.0,
               dashes=method_dashes(m) if method_dashes(m)[0] else (1, 0),
               marker=method_marker(m) if with_markers else None,
               markersize=5.0, label=m)
        for m in methods
    ]
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
                      ncol=ncol or len(methods), fontsize=SIZE_TICK, frameon=False)


# --- Export ----------------------------------------------------------------

def export(fig, path: pathlib.Path, *, dpi: int = EXPORT_DPI) -> pathlib.Path:
    """Write the PNG deterministically at >= 300 DPI, then close the figure."""
    if dpi < 300:
        raise ValueError(f"figures export at 300 DPI or better; got {dpi}")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=CANVAS, edgecolor="none",
                metadata={"Software": "", "Creation Time": ""})
    plt.close(fig)
    return path


__all__ = [
    "ASSET_CLASS_COLORS",
    "CANVAS",
    "EXPORT_DPI",
    "FAMILY_ORDER",
    "HEIGHT_PANEL",
    "HEIGHT_SHORT",
    "HEIGHT_TALL",
    "INK",
    "INK_SOFT",
    "METHOD_COLORS",
    "METHOD_MARKERS",
    "METHOD_ORDER",
    "PALETTE",
    "WIDTH_FULL",
    "WIDTH_HALF",
    "apply_style",
    "dollar_formatter",
    "dollar_log_ticks",
    "export",
    "figure_title",
    "method_color",
    "method_dashes",
    "method_legend",
    "method_marker",
    "panel_title",
    "percent_formatter",
    "rc_params",
    "source_note",
    "year_axis",
    "zero_line",
]
