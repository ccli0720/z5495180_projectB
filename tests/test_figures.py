"""Exhibit-layer checks: the fact-sheet tables, the manifest, and the rendered PNGs.

These tests reconstruct the published tables from `fund_weights.csv` and
`performance_metrics.csv` rather than comparing a file with itself, and they
open every PNG to confirm it is a real, non-uniform image at a sane size.

    python -m pytest -q tests/test_figures.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import build_figures as bf  # noqa: E402
from src import visuals as vz  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
DATA = RESULTS / "data"

REQUIRED_FIGURES = [
    "fig01_fund_risk_return_map.png",
    "fig02_growth_of_one_dollar.png",
    "fig03_drawdowns.png",
    "fig04_latest_fund_allocations.png",
    "fig05_combined_asset_class_exposure.png",
    "fig06_sector_sentiment_index.png",
    "fig07_fusion_base_vs_sentiment.png",
    "fig08_fusion_sensitivity.png",
    "fig10_sharpe_ratios.png",
]
EXPECTED_FUNDS = 13


def _read(path: pathlib.Path, **kwargs) -> pd.DataFrame:
    if not path.exists():                                        # pragma: no cover
        pytest.skip(f"{path.relative_to(ROOT)} not built - run scripts/build_figures.py")
    return pd.read_csv(path, **kwargs)


@pytest.fixture(scope="module")
def artifacts():
    return {
        "metrics": _read(TABLES / "performance_metrics.csv"),
        "weights": _read(DATA / "fund_weights.csv"),
        "returns": _read(DATA / "fund_returns.csv", parse_dates=["date"]),
        "fact_sheet": _read(TABLES / "fund_fact_sheet_summary.csv"),
        "holdings": _read(TABLES / "current_fund_holdings.csv"),
        "allocations": _read(TABLES / "latest_fund_allocations.csv"),
        "manifest": _read(TABLES / "figure_manifest.csv"),
        "comparison": _read(TABLES / "fusion_comparison.csv"),
        "sensitivity": _read(TABLES / "fusion_sensitivity.csv"),
    }


# ---------------------------------------------------------------------------
# Fact-sheet table
# ---------------------------------------------------------------------------

def test_fact_sheet_has_exactly_thirteen_unique_funds(artifacts):
    sheet = artifacts["fact_sheet"]
    assert len(sheet) == EXPECTED_FUNDS == sheet["fund_name"].nunique()
    assert set(sheet["fund_name"]) == set(artifacts["metrics"]["fund_name"])
    assert set(sheet["asset_family"]) == {"Combined", "Equity", "Crypto"}
    for column in [
        "fund_name", "asset_family", "method", "live_start_date", "live_end_date",
        "periods_per_year", "estimation_window_days", "n_live_observations", "n_rebalances",
        "annualised_return", "annualised_volatility", "sharpe_ratio", "max_drawdown",
        "final_growth_of_1", "average_turnover", "max_turnover", "latest_rebalance_date",
        "number_of_current_holdings", "maximum_current_weight", "top_five_holdings",
    ]:
        assert column in sheet.columns, column
    assert sheet.notna().all().all()


def test_every_fact_sheet_metric_matches_performance_metrics(artifacts):
    sheet = artifacts["fact_sheet"].set_index("fund_name")
    metrics = artifacts["metrics"].set_index("fund_name")
    numeric = ["annualised_return", "annualised_volatility", "sharpe_ratio", "max_drawdown",
               "final_growth_of_1", "average_turnover", "max_turnover", "periods_per_year",
               "estimation_window_days", "n_live_observations", "n_rebalances"]
    for fund in sheet.index:
        for column in numeric:
            assert sheet.loc[fund, column] == pytest.approx(
                metrics.loc[fund, column], abs=1e-12
            ), (fund, column)
        assert sheet.loc[fund, "live_start_date"] == metrics.loc[fund, "live_start_date"]
        assert sheet.loc[fund, "live_end_date"] == metrics.loc[fund, "live_end_date"]


def test_fact_sheet_holdings_columns_reconstruct_from_the_weights(artifacts):
    weights, sheet = artifacts["weights"], artifacts["fact_sheet"].set_index("fund_name")
    latest = weights[weights["is_latest_rebalance"]
                     & (weights["target_weight"] > bf.HOLDING_PRESENTATION_TOLERANCE)]

    for fund, group in latest.groupby("fund_name"):
        assert sheet.loc[fund, "number_of_current_holdings"] == group["ticker"].nunique()
        assert sheet.loc[fund, "maximum_current_weight"] == pytest.approx(
            group["target_weight"].max(), abs=1e-12
        )
        assert sheet.loc[fund, "latest_rebalance_date"] == group["rebalance_date"].iloc[0]
        top = group.nlargest(5, "target_weight")["ticker"].tolist()
        listed = [entry.split(" ")[0] for entry in sheet.loc[fund, "top_five_holdings"].split("; ")]
        assert len(listed) == min(5, len(group))
        assert set(listed) <= set(group["ticker"])
        assert listed[0] == top[0]


# ---------------------------------------------------------------------------
# Holdings and allocations
# ---------------------------------------------------------------------------

def test_current_holdings_reconstruct_from_fund_weights(artifacts):
    weights, holdings = artifacts["weights"], artifacts["holdings"]
    expected = weights[weights["is_latest_rebalance"]
                       & (weights["target_weight"] > bf.HOLDING_PRESENTATION_TOLERANCE)]

    assert len(holdings) == len(expected)
    assert holdings["fund_name"].nunique() == EXPECTED_FUNDS
    merged = holdings.merge(
        expected[["fund_name", "ticker", "target_weight"]],
        on=["fund_name", "ticker"], suffixes=("", "_source"),
    )
    assert len(merged) == len(holdings)
    assert np.allclose(merged["target_weight"], merged["target_weight_source"],
                       atol=1e-12, rtol=0.0)

    # Ranks are dense, start at 1, and follow descending weight.
    for _, group in holdings.groupby("fund_name"):
        ordered = group.sort_values("holding_rank")
        assert list(ordered["holding_rank"]) == list(range(1, len(group) + 1))
        assert ordered["target_weight"].is_monotonic_decreasing
    # Deterministic sort by fund then rank.
    pd.testing.assert_frame_equal(
        holdings, holdings.sort_values(["fund_name", "holding_rank", "ticker"])
        .reset_index(drop=True)
    )


def test_every_fund_allocation_sums_to_one_and_matches_the_holdings(artifacts):
    holdings, allocations = artifacts["holdings"], artifacts["allocations"]
    sums = allocations.groupby("fund_name")["target_weight"].sum()
    assert len(sums) == EXPECTED_FUNDS
    assert np.allclose(sums, 1.0,
                       atol=bf.MAX_EXCLUDED_HOLDING_MASS + 1e-9, rtol=0.0)

    rebuilt = (
        holdings.groupby(["fund_name", "sector_or_asset_class"])["target_weight"].sum()
        .rename("expected")
    )
    merged = allocations.set_index(["fund_name", "sector_or_asset_class"]).join(rebuilt)
    assert merged["expected"].notna().all()
    assert np.allclose(merged["target_weight"], merged["expected"], atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# The presentation threshold on current holdings
# ---------------------------------------------------------------------------

def test_no_published_holding_sits_at_or_below_the_presentation_tolerance(artifacts):
    holdings = artifacts["holdings"]
    assert bf.HOLDING_PRESENTATION_TOLERANCE == 1e-8
    assert (holdings["target_weight"] > bf.HOLDING_PRESENTATION_TOLERANCE).all()
    # The smallest published weight is orders of magnitude clear of the cut, so
    # the threshold sits in an empty band rather than slicing a real position.
    assert holdings["target_weight"].min() > 1e-4


def test_optimiser_dust_is_excluded_from_holdings_and_counts(artifacts):
    weights, holdings = artifacts["weights"], artifacts["holdings"]
    latest = weights[weights["is_latest_rebalance"]]
    dust = latest[(latest["target_weight"] > 0)
                  & (latest["target_weight"] <= bf.HOLDING_PRESENTATION_TOLERANCE)]

    assert len(dust) > 0, "expected some optimiser residue in the source weights"
    published = set(zip(holdings["fund_name"], holdings["ticker"], strict=True))
    assert not any((row.fund_name, row.ticker) in published for row in dust.itertuples())
    assert len(holdings) == len(latest[
        latest["target_weight"] > bf.HOLDING_PRESENTATION_TOLERANCE
    ])

    # Counts in the fact sheet follow the same rule.
    sheet = artifacts["fact_sheet"].set_index("fund_name")
    for fund, group in dust.groupby("fund_name"):
        naive = int((latest.loc[latest["fund_name"] == fund, "target_weight"] > 0).sum())
        assert sheet.loc[fund, "number_of_current_holdings"] == naive - len(group)


def test_excluded_dust_mass_is_negligible_for_every_fund(artifacts):
    weights = artifacts["weights"]
    latest = weights[weights["is_latest_rebalance"]]
    dust = latest[(latest["target_weight"] > 0)
                  & (latest["target_weight"] <= bf.HOLDING_PRESENTATION_TOLERANCE)]
    per_fund = dust.groupby("fund_name")["target_weight"].sum()

    assert (per_fund <= bf.MAX_EXCLUDED_HOLDING_MASS).all()
    # Maximum Sharpe leaves more optimiser residue than the other methods - its
    # solutions sit on cap-pinned vertices - so this bound is looser than the
    # 1e-15 that suited Minimum Variance alone. It is still five orders of
    # magnitude below the 1e-8 presentation threshold and cannot move a weight.
    assert per_fund.max() < 1e-11, f"excluded mass grew to {per_fund.max():.2e}"
    assert (dust["target_weight"] >= 0).all()


def test_a_material_small_holding_above_the_threshold_is_kept(artifacts):
    """A 0.5% position is a real allocation and must survive the filter."""
    weights = artifacts["weights"].copy()
    fund = "Equity Minimum Variance"
    mask = weights["is_latest_rebalance"] & (weights["fund_name"] == fund)
    dust_rows = weights[mask & (weights["target_weight"] > 0)
                        & (weights["target_weight"] <= bf.HOLDING_PRESENTATION_TOLERANCE)]
    assert len(dust_rows) > 0
    promoted = dust_rows.index[0]
    # Fund the new position out of the largest holding so the fund stays fully
    # invested; otherwise the allocation check would rightly reject the input.
    largest = weights.loc[mask & (weights["target_weight"] > 0.01), "target_weight"].idxmax()
    weights.loc[promoted, "target_weight"] = 0.005
    weights.loc[largest, "target_weight"] -= 0.005

    sentiment = pd.read_csv(DATA / "sector_sentiment_index.csv")
    sector_map = bf.build_sector_map(weights, sentiment)
    holdings, _, audit = bf.build_holdings_tables(weights, artifacts["metrics"], sector_map)

    kept = holdings[(holdings["fund_name"] == fund)
                    & (holdings["ticker"] == weights.loc[promoted, "ticker"])]
    assert len(kept) == 1
    assert kept["target_weight"].iloc[0] == pytest.approx(0.005)

    # Exactly one position moved from hidden dust to a published holding.
    baseline = bf.build_holdings_tables(
        artifacts["weights"], artifacts["metrics"], sector_map
    )[2]
    assert audit["dust_positions_excluded"] == baseline["dust_positions_excluded"] - 1
    assert audit["positions_shown"] == baseline["positions_shown"] + 1


def test_a_material_excluded_mass_fails_loudly(artifacts):
    """Raising real allocations just under the cut must not pass silently."""
    weights = artifacts["weights"].copy()
    mask = weights["is_latest_rebalance"] & (weights["fund_name"] == "Equity Minimum Variance")
    dust_rows = weights[mask & (weights["target_weight"] > 0)
                        & (weights["target_weight"] <= bf.HOLDING_PRESENTATION_TOLERANCE)]
    # Just below the display threshold, but summing to far more than the audit allows.
    weights.loc[dust_rows.index[:5], "target_weight"] = 9e-9

    sentiment = pd.read_csv(DATA / "sector_sentiment_index.csv")
    sector_map = bf.build_sector_map(weights, sentiment)
    with pytest.raises(ValueError, match="would hide a material allocation"):
        bf.build_holdings_tables(weights, artifacts["metrics"], sector_map)


def test_an_uncompensated_shortfall_in_the_allocations_is_rejected(artifacts):
    """A fund losing 5e-6 of its weight must fail the allocation check.

    This is the case numpy's default rtol would wave through: with rtol=1e-5 the
    declared atol of ~1.1e-8 is effectively ~1.0e-5, roughly a thousand times
    looser, so a 5e-6 shortfall would have been accepted as "sums to one".
    """
    weights = artifacts["weights"].copy()
    fund = "Equity Risk Parity"
    mask = weights["is_latest_rebalance"] & (weights["fund_name"] == fund)
    # Shave a retained, material holding without compensating anywhere else.
    victim = weights.loc[mask & (weights["target_weight"] > 0.01), "target_weight"].idxmax()
    shortfall = 5e-6
    weights.loc[victim, "target_weight"] -= shortfall

    sentiment = pd.read_csv(DATA / "sector_sentiment_index.csv")
    sector_map = bf.build_sector_map(weights, sentiment)

    allocation_tolerance = bf.MAX_EXCLUDED_HOLDING_MASS + 1e-9
    damaged_sum = 1.0 - shortfall
    # The old behaviour accepted this; the corrected one does not.
    assert np.allclose([damaged_sum], 1.0, atol=allocation_tolerance)
    assert not np.allclose([damaged_sum], 1.0, atol=allocation_tolerance, rtol=0.0)
    assert shortfall > allocation_tolerance

    with pytest.raises(ValueError, match="do not sum to 1 within"):
        bf.build_holdings_tables(weights, artifacts["metrics"], sector_map)

    # The genuine artifacts still pass the same strict check.
    holdings, allocations, _ = bf.build_holdings_tables(
        artifacts["weights"], artifacts["metrics"], sector_map
    )
    sums = allocations.groupby("fund_name")["target_weight"].sum()
    assert np.allclose(sums, 1.0, atol=allocation_tolerance, rtol=0.0)
    assert not holdings.empty


def test_build_holdings_tables_returns_three_documented_objects(artifacts):
    sentiment = pd.read_csv(DATA / "sector_sentiment_index.csv")
    sector_map = bf.build_sector_map(artifacts["weights"], sentiment)
    result = bf.build_holdings_tables(artifacts["weights"], artifacts["metrics"], sector_map)

    assert len(result) == 3
    holdings, allocations, audit = result
    assert isinstance(holdings, pd.DataFrame)
    assert isinstance(allocations, pd.DataFrame)
    assert isinstance(audit, dict)
    for key in ["presentation_tolerance", "positions_at_latest_rebalance", "positions_shown",
                "dust_positions_excluded", "funds_with_dust", "max_excluded_mass_any_fund",
                "largest_single_excluded_weight", "smallest_shown_weight",
                "max_allocation_sum_error"]:
        assert key in audit, key
        assert isinstance(audit[key], int | float)


def test_real_data_minimum_variance_holding_counts(artifacts):
    """The three concentrated funds publish their meaningful positions only."""
    sheet = artifacts["fact_sheet"].set_index("fund_name")
    expected = {
        "Combined Minimum Variance": 23,
        "Equity Minimum Variance": 22,
        "Crypto Minimum Variance": 8,
    }
    for fund, count in expected.items():
        assert sheet.loc[fund, "number_of_current_holdings"] == count, fund
        assert (artifacts["holdings"]["fund_name"] == fund).sum() == count, fund

    # The equal-weight and risk-parity funds are unaffected by the threshold.
    for fund, count in [("Combined Equal Weight", 60), ("Equity Equal Weight", 50),
                        ("Crypto Equal Weight", 10), ("Equity Risk Parity", 50),
                        ("Equity Risk Parity + Sentiment", 50)]:
        assert sheet.loc[fund, "number_of_current_holdings"] == count, fund


def test_allocations_remain_approximately_one_without_renormalisation(artifacts):
    allocations = artifacts["allocations"]
    sums = allocations.groupby("fund_name")["target_weight"].sum()
    tolerance = bf.MAX_EXCLUDED_HOLDING_MASS + 1e-9

    assert np.allclose(sums, 1.0, atol=tolerance, rtol=0.0)

    # The allocations are a pure re-aggregation of the published holdings, with
    # no rescaling applied: they match the per-fund holdings sum to within float
    # summation noise (the two group the same rows differently).
    holdings = artifacts["holdings"]
    raw = holdings.groupby("fund_name")["target_weight"].sum()
    assert np.allclose(sums.sort_index(), raw.sort_index(), atol=1e-12, rtol=0.0)

    # Had anything been renormalised, every fund would land on exactly 1.0.
    # Most carry their own float residue instead.
    assert (sums != 1.0).any()


def test_the_threshold_does_not_touch_the_model_weights(artifacts):
    """fund_weights.csv still carries every original position, dust included."""
    weights = artifacts["weights"]
    latest = weights[weights["is_latest_rebalance"]]
    assert len(latest) == 530                      # 13 funds x full universes
    assert (latest["target_weight"] > 0).sum() > len(artifacts["holdings"])
    sums = latest.groupby("fund_name")["target_weight"].sum()
    assert np.allclose(sums, 1.0, atol=1e-9, rtol=0.0)   # untouched, unrenormalised


def test_asset_classes_are_classified_correctly(artifacts):
    holdings = artifacts["holdings"]
    crypto = holdings[holdings["sector_or_asset_class"] == "Crypto"]
    equity = holdings[holdings["sector_or_asset_class"] != "Crypto"]

    assert crypto["ticker"].str.endswith("-USD").all()
    assert not equity["ticker"].str.endswith("-USD").any()
    assert set(equity["sector_or_asset_class"]) == set(bf.EQUITY_SECTORS)

    # Crypto-only funds are 100% crypto; equity-only funds hold none.
    by_family = holdings.groupby(["asset_family", "sector_or_asset_class"])["target_weight"].sum()
    assert "Crypto" not in by_family.loc["Equity"].index
    assert set(by_family.loc["Crypto"].index) == {"Crypto"}
    assert "Crypto" in by_family.loc["Combined"].index


# ---------------------------------------------------------------------------
# The plotting layer's own calculations
# ---------------------------------------------------------------------------

def test_growth_and_drawdown_reconstruct_independently(artifacts):
    returns = artifacts["returns"]
    for fund, group in returns.groupby("fund_name"):
        ordered = group.sort_values("date")
        series = ordered["daily_return"].to_numpy()
        growth = np.cumprod(1.0 + series)
        drawdown = growth / np.maximum(1.0, np.maximum.accumulate(growth)) - 1.0
        assert np.allclose(growth, ordered["growth_of_1"], atol=1e-10), fund
        assert np.allclose(drawdown, ordered["drawdown"], atol=1e-10), fund
        assert drawdown.max() <= 1e-12                    # never above the high-water mark


def test_validate_rejects_a_tampered_metric(artifacts, tmp_path):
    """The build's own validation must fail if an artifact stops agreeing."""
    loaded = {key: frame.copy() for key, frame in artifacts.items()
              if key in {"returns", "weights", "metrics", "sensitivity"}}
    loaded["sentiment"] = pd.read_csv(DATA / "sector_sentiment_index.csv", parse_dates=["date"])
    loaded["returns"]["date"] = pd.to_datetime(loaded["returns"]["date"])
    bf.validate(loaded)                                   # untouched artifacts pass

    tampered = {key: frame.copy() for key, frame in loaded.items()}
    tampered["metrics"] = tampered["metrics"].copy()
    tampered["metrics"].loc[0, "sharpe_ratio"] += 0.05
    with pytest.raises(ValueError, match="does not match the value reconstructed"):
        bf.validate(tampered)
    del tmp_path


def test_asset_class_helper_and_sector_map(artifacts):
    assert bf.asset_class_of("BTC-USD") == "Crypto"
    assert bf.asset_class_of("NVDA") == "Equity"

    sentiment = pd.read_csv(DATA / "sector_sentiment_index.csv")
    mapping = bf.build_sector_map(artifacts["weights"], sentiment)
    assert len(mapping) == 50
    assert set(mapping.unique()) == set(sentiment["sector"].unique())
    assert mapping["NVDA"] == "Tech"

    # A drifted universe must fail loudly rather than mislabel an exhibit.
    broken = artifacts["weights"].copy()
    broken.loc[broken["asset_family"] == "Equity", "ticker"] = "ZZZ"
    with pytest.raises(ValueError, match="no longer matches the equity universe"):
        bf.build_sector_map(broken, sentiment)


# ---------------------------------------------------------------------------
# Manifest and fusion labelling
# ---------------------------------------------------------------------------

def test_manifest_rows_are_complete_unique_and_match_the_files(artifacts):
    manifest = artifacts["manifest"]
    assert len(manifest) == len(REQUIRED_FIGURES)
    assert list(manifest["filename"]) == REQUIRED_FIGURES
    assert manifest["figure_number"].is_unique
    assert manifest["filename"].is_unique
    # Figure 9 is generated and tested by the separate FinVADER robustness
    # pipeline; this presentation-layer manifest therefore covers 1-8 and 10.
    assert list(manifest["figure_number"]) == [*range(1, 9), 10]
    for column in ["short_title", "analytical_question", "input_artifacts", "sample_period",
                   "units", "source", "important_limitation"]:
        assert manifest[column].notna().all()
        assert (manifest[column].astype(str).str.len() > 8).all(), column
    for name in manifest["filename"]:
        assert (FIGURES / name).exists()


def test_fusion_exhibits_name_the_correct_base_and_fused_funds(artifacts):
    comparison, metrics = artifacts["comparison"], artifacts["metrics"]
    assert bf.BASE_FUND == "Equity Risk Parity"
    assert bf.FUSED_FUND == "Equity Risk Parity + Sentiment"
    assert set(comparison["base_fund"]) == {bf.BASE_FUND}
    assert set(comparison["fused_fund"]) == {bf.FUSED_FUND}
    assert {bf.BASE_FUND, bf.FUSED_FUND} <= set(metrics["fund_name"])

    fused_row = metrics[metrics["fund_name"] == bf.FUSED_FUND].iloc[0]
    assert fused_row["method"] == "Risk Parity + Sentiment"
    assert vz.method_color("Risk Parity + Sentiment") != vz.method_color("Risk Parity")
    # The fusion figures declare their inputs in the manifest.
    fusion_rows = artifacts["manifest"][artifacts["manifest"]["figure_number"].isin([7, 8])]
    assert "fusion_comparison.csv" in fusion_rows.iloc[0]["input_artifacts"]
    assert "fusion_sensitivity.csv" in fusion_rows.iloc[1]["input_artifacts"]


def test_sensitivity_keeps_four_strengths_with_one_declared_specification(artifacts):
    table = artifacts["sensitivity"]
    assert sorted(round(float(s), 2) for s in table["tilt_strength"]) == [0.0, 0.10, 0.25, 0.50]
    assert table["is_declared_specification"].sum() == 1
    declared = table.loc[table["is_declared_specification"], "tilt_strength"].iloc[0]
    assert declared == pytest.approx(bf.DECLARED_STRENGTH)
    assert bf.DECLARED_STRENGTH == 0.25
    # Strength 0.00 reproduces the base fund, so it is not a separate fund.
    zero = table[table["tilt_strength"] == 0.0].iloc[0]
    assert zero["max_abs_return_diff_vs_base"] < 1e-12
    assert artifacts["metrics"]["fund_name"].nunique() == EXPECTED_FUNDS


# ---------------------------------------------------------------------------
# The rendered PNGs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filename", REQUIRED_FIGURES)
def test_every_figure_is_a_readable_non_blank_image(filename):
    from PIL import Image

    path = FIGURES / filename
    assert path.exists(), filename
    assert path.stat().st_size > 40_000, f"{filename} looks empty at {path.stat().st_size} bytes"

    with Image.open(path) as image:
        image.verify()                                    # readable PNG
    with Image.open(path) as image:
        assert image.format == "PNG"
        width, height = image.size
        # A4-ready at 300 DPI: wide enough to print, not absurdly large.
        assert 2000 <= width <= 4000, (filename, width)
        assert 800 <= height <= 4000, (filename, height)
        assert width / height > 0.8, f"{filename} is unexpectedly tall"
        dpi = image.info.get("dpi")
        assert dpi is not None and min(dpi) >= 299, (filename, dpi)

        pixels = np.asarray(image.convert("L").resize((300, 300)), dtype=float)

    # Not blank and not nearly uniform: real ink, in more than one place.
    assert pixels.std() > 8.0, f"{filename} is nearly uniform (std {pixels.std():.2f})"
    assert float(pixels.max() - pixels.min()) > 60.0, filename
    ink = float((pixels < 200).mean())
    assert 0.01 < ink < 0.85, f"{filename} ink coverage {ink:.3f} looks wrong"


MODEL_ARTIFACTS = [
    "data/fund_returns.csv", "data/fund_weights.csv", "data/sector_sentiment_index.csv",
    "tables/performance_metrics.csv", "tables/optimiser_diagnostics.csv",
    "tables/fusion_diagnostics.csv", "tables/fusion_comparison.csv",
    "tables/fusion_sensitivity.csv", "tables/sentiment_diagnostics.csv",
]


def test_the_exhibit_layer_never_writes_a_model_artifact(artifacts):
    """The build writes only its own tables and figures, and mutates no input."""
    import hashlib

    before = {
        name: hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
        for name in MODEL_ARTIFACTS
    }

    weights = artifacts["weights"].copy()
    frozen = weights.copy(deep=True)
    sentiment = pd.read_csv(DATA / "sector_sentiment_index.csv")
    sector_map = bf.build_sector_map(weights, sentiment)
    holdings, allocations, _ = bf.build_holdings_tables(weights, artifacts["metrics"], sector_map)
    bf.build_fact_sheet(artifacts["metrics"], holdings)

    # The source frame is untouched - no in-place filtering or renormalising.
    pd.testing.assert_frame_equal(weights, frozen)
    assert len(holdings) < len(weights[weights["is_latest_rebalance"]])
    assert not allocations.empty

    after = {
        name: hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
        for name in MODEL_ARTIFACTS
    }
    assert before == after


def test_no_two_figures_are_identical():
    import hashlib

    digests = {}
    for name in REQUIRED_FIGURES:
        digest = hashlib.md5((FIGURES / name).read_bytes()).hexdigest()
        assert digest not in digests, f"{name} is byte-identical to {digests.get(digest)}"
        digests[digest] = name
    assert len(digests) == len(REQUIRED_FIGURES)


# ---------------------------------------------------------------------------
# The visual system
# ---------------------------------------------------------------------------

def test_visual_system_is_consistent_and_export_enforces_300_dpi():
    import matplotlib.pyplot as plt

    assert vz.EXPORT_DPI >= 300
    assert len(set(vz.METHOD_COLORS.values())) == len(vz.METHOD_COLORS)
    assert set(vz.METHOD_COLORS) == set(vz.METHOD_ORDER)
    assert set(vz.METHOD_MARKERS) == set(vz.METHOD_ORDER)
    assert vz.FAMILY_ORDER == ["Combined", "Equity", "Crypto"]
    assert vz.rc_params()["figure.facecolor"] == vz.CANVAS

    figure = plt.figure()
    try:
        with pytest.raises(ValueError, match="300 DPI"):
            vz.export(figure, FIGURES / "_should_not_exist.png", dpi=150)
    finally:
        plt.close(figure)
    assert not (FIGURES / "_should_not_exist.png").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
