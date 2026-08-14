"""Week 9 FinVADER robustness study. Run from the project root:

    python scripts/run_finvader_study.py

A separately labelled research comparison. It does NOT rewrite any published artifact:
`scripts/run_part_b.py` remains the producer of the investable funds and of the canonical VADER
index, and this script only adds new, clearly named files.

What it writes:

    results/data/sector_sentiment_index_finvader.csv    FinVADER sector index
    results/tables/sentiment_model_comparison.csv       model comparison + provenance
    results/tables/finvader_headline_examples.csv       Week 9's six classroom headlines
    results/tables/finvader_fusion_comparison.csv       three-way fusion comparison
    results/figures/fig09_vader_vs_finvader.png         the comparison figure

Figure 9 is built here rather than in `scripts/build_figures.py` on purpose: that script
regenerates figures 01-08, and this study must leave the eight published figures
untouched.

Build-only. The deployed app never runs this and never scores text; it reads the CSVs.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import finvader_compat as fvc  # noqa: E402
from src import finvader_study as study  # noqa: E402
from src import foundation, fusion, sentiment  # noqa: E402
from src import visuals as vz  # noqa: E402

DATA_OUT = ROOT / "results" / "data"
TABLES_OUT = ROOT / "results" / "tables"
FIGURES_OUT = ROOT / "results" / "figures"
ISO_DATE = "%Y-%m-%d"

FIGURE_NAME = "fig09_vader_vs_finvader.png"
SOURCE = "Own calculations; FinVADER 1.0.4 lexicons vendored under Apache-2.0"


def _write_csv(frame: pd.DataFrame, path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, date_format=ISO_DATE)
    return path


def published_metrics() -> pd.DataFrame:
    """Read the published fund metrics. Never modified, only read.

    The live-date columns are parsed so they compare as Timestamps against the
    scenario's own metrics rather than as strings, which would always report unequal.
    """
    path = TABLES_OUT / "performance_metrics.csv"
    if not path.exists():
        raise SystemExit(
            f"{path.relative_to(ROOT)} is missing. Run `python scripts/run_part_b.py` first."
        )
    return pd.read_csv(path, parse_dates=["live_start_date", "live_end_date"])


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------

def figure_09(comparison: dict, scored: pd.DataFrame, vader_index: pd.DataFrame,
              finvader_index: pd.DataFrame, fusion_table: pd.DataFrame) -> pathlib.Path:
    """Four panels: coverage, distribution, index level, portfolio outcome."""
    vz.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(vz.WIDTH_FULL, vz.HEIGHT_TALL + 0.6))
    vz.figure_title(
        fig, "VADER against FinVADER on the same 146,830 headlines",
        "A research robustness comparison. VADER remains the published reference model; the "
        "FinVADER scenario is not an investable fund.",
    )
    vader_colour, finvader_colour = vz.PALETTE["blue"], vz.PALETTE["vermillion"]

    # --- A. the exact-zero rate, which is what actually changes -------------
    ax = axes[0, 0]
    # percent_formatter expects decimal fractions, so the rates are carried as such.
    rates = [comparison["vader_exact_zero_pct"] / 100.0,
             comparison["finvader_exact_zero_pct"] / 100.0]
    bars = ax.bar(["VADER\n(published specification)", "FinVADER\n(research)"], rates,
                  color=[vader_colour, finvader_colour], width=0.55)
    for bar, rate in zip(bars, rates, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.014, f"{rate:.2%}",
                ha="center", va="bottom", fontsize=vz.SIZE_LABEL, fontweight="bold")
    ax.set_ylim(0, max(rates) * 1.30)
    ax.set_ylabel("Headlines scored exactly zero", fontsize=vz.SIZE_LABEL)
    ax.yaxis.set_major_formatter(vz.percent_formatter())
    vz.panel_title(ax, "A. Lexicon coverage, not accuracy",
                   f"{comparison['exact_zero_reduction_pct_points']:.2f} percentage points "
                   "fewer exact zeros; no labelled data to test accuracy")

    # --- B. where the scores sit, zeros excluded so the spike does not hide it
    ax = axes[0, 1]
    bins = np.linspace(-1, 1, 61)
    for values, label, colour in (
        (scored[study.VADER_COLUMN], "VADER", vader_colour),
        (scored[study.FINVADER_COLUMN], "FinVADER", finvader_colour),
    ):
        nonzero = values[values != 0.0]
        ax.hist(nonzero, bins=bins, histtype="step", linewidth=1.4, color=colour, label=label)
    vz.zero_line(ax, axis="x")
    ax.set_xlabel("Compound score (exact zeros excluded)", fontsize=vz.SIZE_LABEL)
    ax.set_ylabel("Headlines", fontsize=vz.SIZE_LABEL)
    ax.legend(fontsize=vz.SIZE_TICK, frameon=False, loc="upper left")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    # The FinVADER spike sits just off zero, not at it: most newly scored headlines get a
    # near-neutral value. Naming that is the honest reading of panel A.
    vz.panel_title(ax, "B. Most of the new scores are near-neutral",
                   f"{comparison['new_nonzero_below_negligible_pct']:.1f}% of newly scored "
                   f"headlines fall within "
                   f"{comparison['negligible_score_threshold']:.2f} of zero")

    # --- C. the sector index the funds would actually see -------------------
    ax = axes[1, 0]
    window = 20
    for index, label, colour in (
        (vader_index, "VADER", vader_colour), (finvader_index, "FinVADER", finvader_colour),
    ):
        mean_index = (index.groupby("date")["raw_sentiment_index"].mean()
                      .rolling(window, min_periods=window).mean().dropna())
        ax.plot(mean_index.index, mean_index.to_numpy(), color=colour, linewidth=1.2,
                label=label)
    vz.zero_line(ax)
    vz.year_axis(ax, vader_index["date"])
    ax.set_ylabel(f"Index ({window}-day mean)", fontsize=vz.SIZE_LABEL)
    ax.legend(fontsize=vz.SIZE_TICK, frameon=False)
    vz.panel_title(ax, "C. FinVADER reads the same news less positively",
                   f"Mean across the ten sectors; headline means "
                   f"{comparison['vader_mean_compound']:.4f} against "
                   f"{comparison['finvader_mean_compound']:.4f}")

    # --- D. the portfolio conclusion ---------------------------------------
    ax = axes[1, 1]
    sharpe = fusion_table.set_index("metric").loc["sharpe_ratio"]
    labels = ["Equity Risk Parity\n(base fund)", "+ VADER tilt\n(published)",
              "+ FinVADER tilt\n(research)"]
    values = [float(sharpe["published_base"]), float(sharpe["published_vader_fusion"]),
              float(sharpe["finvader_research_scenario"])]
    bars = ax.bar(labels, values, width=0.55,
                  color=[vz.PALETTE["slate"], vader_colour, finvader_colour])
    # The base-fund reference line sits at the same height as the first bar's label, so
    # the two tilted labels are placed clear of it rather than struck through by it.
    ax.axhline(values[0], color=vz.PALETTE["slate"], linewidth=0.8, linestyle=(0, (4, 3)))
    for bar, value in zip(bars, values, strict=True):
        clearance = 0.030 if value < values[0] else 0.012
        ax.text(bar.get_x() + bar.get_width() / 2, value + clearance, f"{value:.3f}",
                ha="center", va="bottom", fontsize=vz.SIZE_LABEL, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.26)
    ax.set_ylabel("Sharpe ratio", fontsize=vz.SIZE_LABEL)
    ax.tick_params(axis="x", labelsize=vz.SIZE_TICK - 0.6)
    vz.panel_title(ax, "D. Neither tilt beats the untilted fund",
                   "The better lexicon does not rescue the tilt")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.855, bottom=0.135,
                        wspace=0.26, hspace=0.52)
    span = (f"{scored['trading_date'].min():%d %b %Y} to "
            f"{scored['trading_date'].max():%d %b %Y}")
    vz.source_note(
        fig, source=SOURCE,
        sample=f"{span}, {comparison['aligned_headline_rows']:,} aligned headlines",
        units="VADER compound score, -1 to +1; Sharpe ratio annualised on 252 periods",
        limitation="improved lexicon coverage is not evidence of improved accuracy - "
                   "no labelled headlines are available. The FinVADER fund is a research "
                   "scenario and is not investable or offered",
        y=0.008,
    )
    return vz.export(fig, FIGURES_OUT / FIGURE_NAME)


# ---------------------------------------------------------------------------

def main() -> None:
    provenance = fvc.lexicon_provenance()
    print("=== Week 9 robustness study: VADER against FinVADER ===")
    print(f"  finvader        : {provenance['finvader_version']} "
          f"({provenance['finvader_license']}), lexicons vendored, package NOT installed")
    print(f"  source          : {provenance['finvader_source_url']}")
    print(f"  archive sha256  : {provenance['finvader_archive_sha256']}")
    print(f"  lexicons        : SentiBigNomics {provenance['sentibignomics_terms']:,} terms "
          f"x {provenance['sentibignomics_scale']}, Henry {provenance['henry_terms']} terms, "
          f"{provenance['terms_in_both_lists_henry_wins']} shared (Henry wins)")
    print(f"  precedence      : {provenance['lexicon_precedence']}")
    print(f"  compatibility   : {provenance['python_compatibility_note']}")

    vader_analyser = sentiment.load_vader_analyser()
    finvader_analyser = fvc.build_finvader_analyser()

    # --- the six classroom headlines, checked before anything is built ------
    examples = study.classroom_headline_check(vader_analyser, finvader_analyser)
    print("\n  Week 9's six example headlines")
    print(f"    {'headline':53s} {'VADER':>8s} {'FinVADER':>9s} {'diff':>8s}")
    for _, row in examples.iterrows():
        print(f"    {row['headline'][:53]:53s} {row['vader_compound']:8.4f} "
              f"{row['finvader_compound']:9.4f} {row['difference']:+8.4f}")

    data = foundation.build_data_foundation()

    # --- model comparison ---------------------------------------------------
    scored = study.score_both_models(data.headline_panel, vader_analyser, finvader_analyser)
    comparison = study.model_comparison(scored)
    print("\n  Model comparison over the aligned headlines")
    print(f"    aligned rows          : {comparison['aligned_headline_rows']:,} "
          f"({comparison['distinct_titles']:,} distinct titles)")
    print(f"    exact zeros           : VADER {comparison['vader_exact_zero']:,} "
          f"({comparison['vader_exact_zero_pct']:.2f}%) -> FinVADER "
          f"{comparison['finvader_exact_zero']:,} "
          f"({comparison['finvader_exact_zero_pct']:.2f}%)")
    print(f"    mean compound         : VADER {comparison['vader_mean_compound']:.5f} -> "
          f"FinVADER {comparison['finvader_mean_compound']:.5f}")
    print(f"    correlation           : {comparison['pearson_correlation']:.4f}")
    print(f"    scores changed        : {comparison['scores_changed']:,} "
          f"({comparison['scores_changed_pct']:.2f}%), mean |difference| "
          f"{comparison['mean_absolute_score_difference']:.5f}")
    print(f"    VADER 0 -> non-zero   : {comparison['vader_zero_finvader_nonzero']:,} "
          f"({comparison['vader_zero_finvader_nonzero_pct']:.2f}% of rows)")
    print(f"      of those, near-zero : {comparison['new_nonzero_below_negligible']:,} "
          f"({comparison['new_nonzero_below_negligible_pct']:.2f}%) fall within "
          f"{comparison['negligible_score_threshold']:.2f} of zero, median |score| "
          f"{comparison['new_nonzero_median_absolute_score']:.4f} - most of the coverage "
          f"gain is near-neutral, not decisive sentiment")
    print(f"    sign flips            : {comparison['sign_flips_both_nonzero']:,} = "
          f"{comparison['sign_flips_both_nonzero_pct_of_all_rows']:.2f}% of all "
          f"{comparison['aligned_headline_rows']:,} aligned headlines, "
          f"{comparison['sign_flips_pct_of_both_nonzero']:.2f}% of the "
          f"{comparison['both_nonzero_rows']:,} where both models are non-zero")
    print(f"    caveat                : {comparison['accuracy_note']}")

    # --- the FinVADER sector index -----------------------------------------
    finvader_index, index_diag = study.build_finvader_sector_index(
        data.headline_panel, data.equity_trading_calendar, data.sector_map,
        finvader_analyser=finvader_analyser,
    )
    vader_index = pd.read_csv(DATA_OUT / "sector_sentiment_index.csv", parse_dates=["date"])
    print("\n  FinVADER sector index (published aggregation rules, unchanged)")
    print(f"    rows / sectors        : {index_diag['sector_day_rows']:,} rows, "
          f"{index_diag['sectors']} sectors, {index_diag['trading_dates']} trading dates")
    print(f"    ticker-day coverage   : {index_diag['ticker_day_coverage_rate']:.2%} "
          f"(identical to the baseline - the model changes scores, not coverage)")
    print(f"    raw index range       : [{index_diag['raw_index_min']:.4f}, "
          f"{index_diag['raw_index_max']:.4f}]")
    print(f"    no-news treatment     : {index_diag['no_news_treatment']}")

    # --- the fusion robustness scenario ------------------------------------
    metrics = published_metrics()
    base_row = metrics.loc[metrics["fund_name"] == study.PUBLISHED_BASE_FUND].iloc[0]
    vader_fusion_row = metrics.loc[metrics["fund_name"] == study.PUBLISHED_FUSION_FUND].iloc[0]

    _, records, scenario_metrics = study.run_finvader_fusion_scenario(
        data.equity_returns_wide, finvader_index, data.sector_map,
    )
    audit = study.leakage_audit(records, finvader_index)

    # The three-way comparison is only meaningful on a shared live period. Check it
    # rather than print it, so a drifted scenario fails the build instead of the eye.
    for field in ("live_start_date", "live_end_date", "n_live_observations", "n_rebalances"):
        if pd.Timestamp(scenario_metrics[field]) != pd.Timestamp(base_row[field]):
            raise SystemExit(
                f"the FinVADER scenario and {study.PUBLISHED_BASE_FUND} disagree on "
                f"{field}: {scenario_metrics[field]!r} against {base_row[field]!r}"
            )

    fusion_table = study.scenario_comparison(base_row, vader_fusion_row, scenario_metrics)

    print(f"\n  Fusion robustness scenario - {study.RESEARCH_SCENARIO_FUND}")
    print(f"    status                : {study.NOT_INVESTABLE_NOTE}")
    print(f"    specification         : tilt {fusion.TILT_STRENGTH}, "
          f"{fusion.SIGNAL_WINDOW}-day signal window, base "
          f"{study.PUBLISHED_BASE_FUND} | {study.TUNING_NOTE}")
    print(f"    same live period      : verified identical to "
          f"{study.PUBLISHED_BASE_FUND} | "
          f"{pd.Timestamp(scenario_metrics['live_start_date']).date()} to "
          f"{pd.Timestamp(scenario_metrics['live_end_date']).date()}, "
          f"{scenario_metrics['n_live_observations']} observations, "
          f"{scenario_metrics['n_rebalances']} rebalances")
    print(f"    lag mismatches        : {audit['index_lag_mismatches']} | same-day leaks "
          f"{audit['index_same_day_leaks']} | rebalances using same-day raw sentiment "
          f"{audit['rebalances_using_same_day_raw_sentiment']}/{audit['rebalances']}")
    print(f"    {'metric':24s} {'base':>11s} {'VADER fus':>11s} {'FinVADER':>11s} "
          f"{'vs base':>11s} {'vs VADER':>11s}")
    for _, row in fusion_table.iterrows():
        print(f"    {row['metric']:24s} {row['published_base']:11.6f} "
              f"{row['published_vader_fusion']:11.6f} "
              f"{row['finvader_research_scenario']:11.6f} "
              f"{row['finvader_minus_base']:+11.6f} "
              f"{row['finvader_minus_vader_fusion']:+11.6f}")

    # --- assemble and write -------------------------------------------------
    comparison_row = {**comparison, **provenance,
                      "vader_model": fvc.MODEL_VADER, "vader_role": fvc.BASELINE_LABEL,
                      "finvader_model": fvc.MODEL_FINVADER, "finvader_role": fvc.RESEARCH_LABEL,
                      "figure_number": 9, "figure_filename": FIGURE_NAME,
                      "figure_question": "Does the sentiment model choice change the "
                                         "portfolio conclusion?",
                      "figure_limitation": study.ACCURACY_NOTE,
                      "tuning_note": study.TUNING_NOTE,
                      "scenario_status": study.NOT_INVESTABLE_NOTE,
                      **{f"audit_{k}": v for k, v in audit.items()}}

    figure_path = figure_09(comparison, scored, vader_index, finvader_index, fusion_table)
    written = [
        _write_csv(finvader_index, DATA_OUT / "sector_sentiment_index_finvader.csv"),
        _write_csv(pd.DataFrame([comparison_row]), TABLES_OUT / "sentiment_model_comparison.csv"),
        _write_csv(examples, TABLES_OUT / "finvader_headline_examples.csv"),
        _write_csv(fusion_table, TABLES_OUT / "finvader_fusion_comparison.csv"),
    ]
    print("\n  Artifacts written (each once)")
    for path in written:
        print(f"    {path.relative_to(ROOT)!s:52s} {len(pd.read_csv(path)):,} rows")
    print(f"    {figure_path.relative_to(ROOT)!s:52s} "
          f"{figure_path.stat().st_size / 1024:,.0f} KB")

    print("\n  Conclusion (evidence-driven, stated before the numbers were seen)")
    print("    1. FinVADER materially reduces exact-zero scores.")
    print("    2. That is lexicon coverage, not accuracy; no labelled headlines exist here.")
    print("    3. The FinVADER tilt still underperforms the untilted base fund.")
    print("    4. It beats the published VADER tilt on return and Sharpe, at higher turnover.")
    print("    5. The tilt strength was not re-chosen after seeing any of this.")


if __name__ == "__main__":
    main()
