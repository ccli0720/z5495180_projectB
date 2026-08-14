"""Schema, reconciliation and determinism checks for the sentiment-link artifacts.

The builder derives seven files from artifacts `scripts/run_part_b.py` already
wrote. These tests read the written files, rebuild the frames in memory, and
check that the two agree - so a schema drift, a lost row or a non-deterministic
write fails here rather than in the app.

    python -m pytest -q tests/test_sentiment_link_artifacts.py
"""
import hashlib
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import sentiment_link as link
from src import sentiment_link_artifacts as build

ROOT = pathlib.Path(__file__).resolve().parent.parent

DATE_COLUMNS = {
    "sentiment_fund_links.csv": ["as_of_date"],
    "sentiment_fund_exposure_history.csv": ["rebalance_date"],
    "sentiment_latest_fund_exposure.csv": ["as_of_date"],
    "sentiment_market_mood_states.csv": ["date"],
    "sentiment_fund_mood_alignment.csv": ["date", "mood_source_date"],
    "sentiment_mood_period_summary.csv": ["first_date", "last_date"],
    "sentiment_mood_period_contrast.csv": [],
}
EXPECTED_COLUMNS = {
    "sentiment_fund_links.csv": link.LINK_COLUMNS,
    "sentiment_fund_exposure_history.csv": link.EXPOSURE_COLUMNS,
    "sentiment_latest_fund_exposure.csv": link.LATEST_EXPOSURE_COLUMNS,
    "sentiment_market_mood_states.csv": link.MOOD_COLUMNS,
    "sentiment_fund_mood_alignment.csv": link.ALIGNED_COLUMNS,
    "sentiment_mood_period_summary.csv": link.MOOD_SUMMARY_COLUMNS,
    "sentiment_mood_period_contrast.csv": link.FINAL_CONTRAST_COLUMNS,
}


def _digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def written() -> dict[str, pd.DataFrame]:
    """The seven artifacts as written to disk, read back."""
    frames = {}
    for path in build.EXPECTED_SHAPES:
        target = (build.DATA_DIR / path if (build.DATA_DIR / path).exists()
                  else build.TABLES_DIR / path)
        if not target.exists():                                 # pragma: no cover
            pytest.skip(f"{path} not built yet - run "
                        "scripts/build_sentiment_link_artifacts.py")
        frames[path] = pd.read_csv(target, parse_dates=DATE_COLUMNS[path])
    return frames


@pytest.fixture(scope="module")
def rebuilt() -> build.SentimentLinkArtifacts:
    """The same seven frames, rebuilt in memory from the saved inputs."""
    for path in build.REQUIRED_INPUTS:
        if not path.exists():                                   # pragma: no cover
            pytest.skip(f"{path.name} missing - run scripts/run_part_b.py")
    return build.build_artifacts(ROOT)


# ---------------------------------------------------------------------------
# Schemas, keys and ordering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(build.EXPECTED_SHAPES))
def test_every_artifact_has_its_declared_shape_and_columns(name, written):
    frame = written[name]
    assert frame.shape == build.EXPECTED_SHAPES[name]
    assert list(frame.columns) == EXPECTED_COLUMNS[name]


def test_the_declared_shapes_are_the_ones_the_phase_specified():
    assert build.EXPECTED_SHAPES == {
        "sentiment_fund_links.csv": (13, 15),
        "sentiment_fund_exposure_history.csv": (5_148, 8),
        "sentiment_latest_fund_exposure.csv": (143, 10),
        "sentiment_market_mood_states.csv": (1_005, 8),
        "sentiment_fund_mood_alignment.csv": (11_157, 11),
        "sentiment_mood_period_summary.csv": (39, 13),
        "sentiment_mood_period_contrast.csv": (13, 14),
    }


@pytest.mark.parametrize(("name", "keys"), [
    ("sentiment_fund_links.csv", ["fund_name"]),
    ("sentiment_fund_exposure_history.csv", ["fund_name", "rebalance_date", "category"]),
    ("sentiment_latest_fund_exposure.csv", ["fund_name", "as_of_date", "category"]),
    ("sentiment_market_mood_states.csv", ["date"]),
    ("sentiment_fund_mood_alignment.csv", ["fund_name", "date"]),
    ("sentiment_mood_period_summary.csv", ["fund_name", "mood_state"]),
    ("sentiment_mood_period_contrast.csv", ["fund_name"]),
])
def test_every_primary_key_is_unique(name, keys, written):
    assert not written[name].duplicated(keys).any()


def test_row_order_is_deterministic_and_sorted(written):
    links = written["sentiment_fund_links.csv"]
    assert list(links["fund_name"]) == sorted(links["fund_name"])
    contrast = written["sentiment_mood_period_contrast.csv"]
    assert list(contrast["fund_name"]) == sorted(contrast["fund_name"])
    summary = written["sentiment_mood_period_summary.csv"]
    assert list(summary["fund_name"]) == sorted(summary["fund_name"])
    for _, group in summary.groupby("fund_name", sort=False):
        assert list(group["mood_state"]) == list(link.MOOD_STATES)
    mood = written["sentiment_market_mood_states.csv"]
    assert mood["date"].is_monotonic_increasing
    history = written["sentiment_fund_exposure_history.csv"]
    assert history.sort_values(["fund_name", "rebalance_date"], kind="mergesort").index.equals(
        history.index)


def test_dates_are_written_as_iso_days(written):
    text = (build.TABLES_DIR / "sentiment_latest_fund_exposure.csv").read_text(
        encoding="utf-8")
    assert "2023-12-01" in text
    assert "00:00:00" not in text
    for name, columns in DATE_COLUMNS.items():
        for column in columns:
            values = written[name][column].dropna()
            assert (values == values.dt.normalize()).all(), f"{name}.{column}"


def test_all_thirteen_funds_appear_in_every_relevant_artifact(written):
    funds = set(written["sentiment_fund_links.csv"]["fund_name"])
    assert len(funds) == link.EXPECTED_FUNDS == 13
    for name in ("sentiment_fund_exposure_history.csv",
                 "sentiment_latest_fund_exposure.csv",
                 "sentiment_fund_mood_alignment.csv",
                 "sentiment_mood_period_summary.csv",
                 "sentiment_mood_period_contrast.csv"):
        assert set(written[name]["fund_name"]) == funds, name


# ---------------------------------------------------------------------------
# Content reconciliation
# ---------------------------------------------------------------------------

def test_exposure_reconciles_to_one_at_every_fund_rebalance(written):
    history = written["sentiment_fund_exposure_history.csv"]
    totals = history.groupby(["fund_name", "rebalance_date"])["weight"].sum()
    assert np.allclose(totals.to_numpy(), 1.0, atol=link.WEIGHT_SUM_TOLERANCE)
    assert (history.groupby("fund_name")["rebalance_date"].nunique() == 36).all()
    per_key = history.groupby(["fund_name", "rebalance_date"]).size()
    assert (per_key == link.EXPECTED_CATEGORIES).all()


def test_the_latest_exposure_is_thirteen_funds_by_eleven_categories(written):
    latest = written["sentiment_latest_fund_exposure.csv"]
    assert (latest.groupby("fund_name").size() == 11).all()
    assert latest["as_of_date"].nunique() == 1
    assert latest["as_of_date"].iloc[0] == pd.Timestamp("2023-12-01")
    crypto = latest[latest["category"] == link.CRYPTO_CATEGORY]
    assert len(crypto) == 13
    assert crypto["sector_signal"].isna().all()
    assert crypto["sector_rank"].isna().all()
    assert np.allclose(latest.groupby("fund_name")["weight"].sum().to_numpy(), 1.0,
                       atol=link.WEIGHT_SUM_TOLERANCE)


def test_the_mood_states_keep_the_warm_up_and_prior_only_thresholds(written):
    mood = written["sentiment_market_mood_states.csv"]
    scored = mood[mood["mood_20d"].notna()]
    assert int(scored["is_warmup"].sum()) == link.MOOD_WARMUP_OBSERVATIONS == 120
    assert scored["date"].min() == pd.Timestamp("2020-01-31")
    assert mood.loc[~mood["is_warmup"], "date"].min() == pd.Timestamp("2020-07-23")
    assert mood["date"].max() == pd.Timestamp("2023-12-29")
    # Rebuilds every threshold from mood_20d alone: hindsight would fail here.
    link.validate_mood_table(mood)


def test_the_alignment_preserves_every_saved_fund_return_row(written):
    aligned = written["sentiment_fund_mood_alignment.csv"]
    saved = pd.read_csv(build.FUND_RETURNS, parse_dates=["date"])
    assert len(aligned) == len(saved) == 11_157
    keys = ["fund_name", "date"]
    left = aligned.set_index(keys)["daily_return"].sort_index()
    right = saved.set_index(keys)["daily_return"].sort_index()
    assert left.index.equals(right.index)
    assert np.allclose(left.to_numpy(), right.to_numpy(), atol=0, rtol=0)


def test_no_fund_reads_a_future_mood_and_no_crypto_reads_its_own_date(written):
    aligned = written["sentiment_fund_mood_alignment.csv"]
    assert aligned["mood_source_date"].notna().all()
    assert (aligned["mood_source_date"] <= aligned["date"]).all()
    equity = aligned[aligned["asset_family"].isin(link.EQUITY_CALENDAR_FAMILIES)]
    crypto = aligned[aligned["asset_family"] == link.CRYPTO_FAMILY]
    assert (equity["mood_source_date"] == equity["date"]).all()
    assert (crypto["mood_source_date"] < crypto["date"]).all()
    assert not (crypto["mood_source_date"] == crypto["date"]).any()
    assert (equity["alignment_rule"] == link.ALIGNMENT_SAME_DATE).all()
    assert (crypto["alignment_rule"] == link.ALIGNMENT_PRIOR_DATE).all()


def test_the_summary_reconciles_to_the_aligned_rows(written):
    summary = written["sentiment_mood_period_summary.csv"]
    aligned = written["sentiment_fund_mood_alignment.csv"]
    counted = summary.groupby("fund_name")["n_days"].sum().sort_index()
    observed = aligned.groupby("fund_name").size().sort_index()
    assert counted.equals(observed)
    assert int(summary["n_days"].sum()) == 11_157
    for _, row in summary.iterrows():
        rows = aligned[(aligned["fund_name"] == row["fund_name"])
                       & (aligned["mood_state"] == row["mood_state"])]
        assert len(rows) == row["n_days"]
        assert row["mean_daily_return"] == pytest.approx(
            rows["daily_return"].mean(), abs=1e-12)


def test_the_contrast_reconciles_exactly_to_the_newey_west_table(written, rebuilt):
    contrast = written["sentiment_mood_period_contrast.csv"]
    source = link.newey_west_mood_contrasts(rebuilt.mood_alignment).set_index("fund_name")
    carried = contrast.set_index("fund_name")
    for field in ("high_minus_low_annualised", "newey_west_se", "newey_west_lag"):
        assert np.allclose(carried[field].to_numpy(),
                           source[field].reindex(carried.index).to_numpy(),
                           atol=1e-12, rtol=0), field


def test_the_bootstrap_endpoints_are_finite_and_ordered(written):
    contrast = written["sentiment_mood_period_contrast.csv"]
    endpoints = contrast[["bootstrap_ci_low", "bootstrap_ci_high"]].to_numpy(dtype=float)
    assert np.isfinite(endpoints).all()
    assert (contrast["bootstrap_ci_low"] <= contrast["bootstrap_ci_high"]).all()
    assert (contrast["bootstrap_replications"] == 10_000).all()
    assert (contrast["bootstrap_block_length"] == 51).all()
    assert (contrast["random_seed"] == 20260811).all()
    assert (contrast["warmup_mood_dates_excluded"] == 120).all()
    assert (contrast["live_dates_excluded"] == 0).all()
    assert (contrast["analysis_status"] == link.CONTRAST_ANALYSIS_STATUS).all()


def test_no_artifact_carries_a_ranking_or_a_significance_column(written):
    banned = ("p_value", "pvalue", "t_stat", "tstat", "significant", "stars", "rank_",
              "recommend", "predict", "forecast", "buy", "sell", "signal_strength")
    for name, frame in written.items():
        for column in frame.columns:
            lowered = column.lower()
            assert not any(token in lowered for token in banned), f"{name}: {column}"


# ---------------------------------------------------------------------------
# Determinism and failure behaviour
# ---------------------------------------------------------------------------

def test_the_written_files_match_a_fresh_in_memory_build(written, rebuilt, tmp_path):
    for path, frame in rebuilt.as_mapping().items():
        target = tmp_path / path.name
        frame.to_csv(target, index=False, date_format=build.ISO_DATE)
        source = (build.DATA_DIR if (build.DATA_DIR / path.name).exists()
                  else build.TABLES_DIR) / path.name
        assert _digest(target) == _digest(source), path.name


def test_a_second_build_produces_byte_identical_files(tmp_path):
    """Two independent builds, written side by side, must agree exactly."""
    first = build.build_artifacts(ROOT)
    second = build.build_artifacts(ROOT)
    for path, frame in first.as_mapping().items():
        left = tmp_path / f"first_{path.name}"
        right = tmp_path / f"second_{path.name}"
        frame.to_csv(left, index=False, date_format=build.ISO_DATE)
        second.as_mapping()[path].to_csv(right, index=False, date_format=build.ISO_DATE)
        assert _digest(left) == _digest(right), path.name


def test_a_missing_input_fails_before_anything_is_written(tmp_path):
    (tmp_path / "results" / "data").mkdir(parents=True)
    (tmp_path / "results" / "tables").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="saved Part B artifacts that are absent"):
        build.build_and_write(tmp_path)
    assert not list((tmp_path / "results" / "data").iterdir())
    assert not list((tmp_path / "results" / "tables").iterdir())


def test_a_malformed_input_fails_before_anything_is_written(tmp_path):
    """A truncated holdings file must abort the build, not half-write it."""
    for path in build.REQUIRED_INPUTS:
        target = tmp_path / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    holdings = tmp_path / build.CURRENT_HOLDINGS.relative_to(ROOT)
    frame = pd.read_csv(holdings)
    frame = frame[frame["fund_name"] != "Equity Equal Weight"]
    frame.to_csv(holdings, index=False)

    with pytest.raises(ValueError, match="Equity Equal Weight"):
        build.build_and_write(tmp_path)
    produced = {path.name for path in (tmp_path / "results").rglob("*.csv")}
    assert produced == {path.name for path in build.REQUIRED_INPUTS}


def test_a_failed_validation_leaves_existing_files_untouched(tmp_path, monkeypatch):
    for path in build.REQUIRED_INPUTS:
        target = tmp_path / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    marker = tmp_path / "results" / "tables" / "sentiment_fund_links.csv"
    marker.write_text("previous contents\n", encoding="utf-8")

    def refuse(*_args, **_kwargs):
        raise ValueError("forced validation failure")

    monkeypatch.setattr(build, "validate_artifacts", refuse)
    with pytest.raises(ValueError, match="forced validation failure"):
        build.build_and_write(tmp_path)
    assert marker.read_text(encoding="utf-8") == "previous contents\n"
    assert not list(marker.parent.glob(".*tmp"))


def test_the_universe_is_rebuilt_from_the_saved_holdings():
    holdings = pd.read_csv(build.CURRENT_HOLDINGS)
    sector_map, crypto = build.load_universe(holdings)
    assert len(sector_map) == 50
    assert sector_map.nunique() == link.EXPECTED_EQUITY_SECTORS == 10
    assert len(crypto) == 10
    assert not set(crypto) & set(sector_map.index)
    assert all(ticker.endswith("-USD") for ticker in crypto)


def test_the_universe_rejects_broken_holdings():
    holdings = pd.read_csv(build.CURRENT_HOLDINGS)
    with pytest.raises(ValueError, match="missing column"):
        build.load_universe(holdings.drop(columns=["sector_or_asset_class"]))
    with pytest.raises(ValueError, match="Equity Equal Weight"):
        build.load_universe(holdings[holdings["fund_name"] != "Equity Equal Weight"])
    without_crypto = holdings[holdings["sector_or_asset_class"] != link.CRYPTO_CATEGORY]
    with pytest.raises(ValueError, match=r"cannot be reconstructed"):
        build.load_universe(without_crypto)


def test_the_builder_never_rewrites_a_pipeline_artifact(rebuilt):
    """The seven targets are new files; none collides with an existing artifact."""
    targets = {path.name for path in rebuilt.as_mapping()}
    inputs = {path.name for path in build.REQUIRED_INPUTS}
    assert not targets & inputs
    for name in targets:
        assert name.startswith("sentiment_")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
