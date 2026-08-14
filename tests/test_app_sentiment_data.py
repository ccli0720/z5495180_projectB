"""The app's loader for the seven sentiment-link artifacts.

The app READS these files; it never rebuilds them. So every test here treats
`src.app_data` as a CSV reader and validator: the real artifacts are copied into
a temporary tree, one copy is broken in one specific way, and the loader must
refuse it with a clear `ArtifactError`. Nothing in this file imports the
build-time modules, and one test proves the app does not either.

    python -m pytest -q tests/test_app_sentiment_data.py
"""
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import app_data

ROOT = pathlib.Path(__file__).resolve().parent.parent
SENTIMENT_FRAMES = tuple(app_data.SENTIMENT_LINK_SHAPES)
SENTIMENT_FILES = {
    "sentiment_fund_links": "results/tables/sentiment_fund_links.csv",
    "sentiment_exposure_history": "results/data/sentiment_fund_exposure_history.csv",
    "sentiment_latest_exposure": "results/tables/sentiment_latest_fund_exposure.csv",
    "sentiment_mood_states": "results/data/sentiment_market_mood_states.csv",
    "sentiment_mood_alignment": "results/data/sentiment_fund_mood_alignment.csv",
    "sentiment_mood_summary": "results/tables/sentiment_mood_period_summary.csv",
    "sentiment_mood_contrast": "results/tables/sentiment_mood_period_contrast.csv",
}


@pytest.fixture(scope="module")
def artifacts():
    for relative in SENTIMENT_FILES.values():
        if not (ROOT / relative).exists():                      # pragma: no cover
            pytest.skip(f"{relative} not built - run "
                        "scripts/build_sentiment_link_artifacts.py")
    return app_data.read_artifacts()


@pytest.fixture
def sandbox(tmp_path) -> pathlib.Path:
    """A copy of the whole results tree that a test may safely damage."""
    shutil.copytree(ROOT / "results", tmp_path / "results")
    return tmp_path


def rewrite(root: pathlib.Path, name: str, transform) -> None:
    """Load one artifact from the sandbox, transform it, and write it back."""
    path = root / SENTIMENT_FILES[name]
    frame = pd.read_csv(path)
    transform(frame).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Loading, schemas and health
# ---------------------------------------------------------------------------

def test_all_seven_frames_load(artifacts):
    for name in SENTIMENT_FRAMES:
        frame = getattr(artifacts, name)
        assert isinstance(frame, pd.DataFrame)
        assert not frame.empty


@pytest.mark.parametrize("name", SENTIMENT_FRAMES)
def test_each_frame_has_its_declared_shape_and_column_order(artifacts, name):
    frame = getattr(artifacts, name)
    assert frame.shape == app_data.SENTIMENT_LINK_SHAPES[name]
    assert list(frame.columns) == list(app_data._SPEC[name][1])


def test_the_declared_shapes_are_the_ones_the_build_produces():
    assert app_data.SENTIMENT_LINK_SHAPES == {
        "sentiment_fund_links": (13, 15),
        "sentiment_exposure_history": (5_148, 8),
        "sentiment_latest_exposure": (143, 10),
        "sentiment_mood_states": (1_005, 8),
        "sentiment_mood_alignment": (11_157, 11),
        "sentiment_mood_summary": (39, 13),
        "sentiment_mood_contrast": (13, 14),
    }


@pytest.mark.parametrize(("name", "columns"), [
    ("sentiment_fund_links", ["as_of_date"]),
    ("sentiment_exposure_history", ["rebalance_date"]),
    ("sentiment_latest_exposure", ["as_of_date"]),
    ("sentiment_mood_states", ["date"]),
    ("sentiment_mood_alignment", ["date", "mood_source_date"]),
    ("sentiment_mood_summary", ["first_date", "last_date"]),
])
def test_date_columns_are_parsed_as_timestamps(artifacts, name, columns):
    frame = getattr(artifacts, name)
    for column in columns:
        assert pd.api.types.is_datetime64_any_dtype(frame[column]), f"{name}.{column}"


def test_the_contrast_table_declares_no_date_columns():
    assert app_data._SPEC["sentiment_mood_contrast"][2] == ()


@pytest.mark.parametrize(("name", "keys"), list(app_data.SENTIMENT_LINK_KEYS.items()))
def test_every_primary_key_is_unique(artifacts, name, keys):
    assert not getattr(artifacts, name).duplicated(list(keys)).any()


def test_the_health_summary_carries_the_sentiment_metadata(artifacts):
    health = artifacts.health
    assert health["sentiment_link_funds"] == 13
    assert health["sentiment_connection_counts"] == {"direct": 1, "exposure": 8, "none": 4}
    assert health["sentiment_exposure_as_of"] == pd.Timestamp("2023-12-01")
    assert health["sentiment_mood_dates"] == 1_005
    assert health["sentiment_classified_dates"] == 866
    assert health["sentiment_mood_state_counts"] == {"low": 158, "normal": 304, "high": 404}
    assert health["sentiment_mood_latest_date"] == pd.Timestamp("2023-12-29")
    assert health["sentiment_contrast_funds"] == 13
    assert sum(health["sentiment_mood_state_counts"].values()) == 866


def test_the_fund_universe_matches_the_fact_sheet(artifacts):
    funds = sorted(artifacts.fact_sheet["fund_name"].unique())
    assert len(funds) == 13
    for name in app_data.SENTIMENT_FUND_ARTIFACTS:
        assert sorted(getattr(artifacts, name)["fund_name"].unique()) == funds


def test_research_scenarios_stay_out_of_the_published_universe(artifacts):
    scenarios = artifacts.sentiment_fund_links["overlay_scenario_name"].fillna("")
    named = [value for value in scenarios if str(value).strip()]
    assert len(named) == 7
    published = set(artifacts.fact_sheet["fund_name"])
    assert not set(named) & published


# ---------------------------------------------------------------------------
# Rejection: one broken copy at a time
# ---------------------------------------------------------------------------

def test_a_missing_artifact_is_reported_by_name(sandbox):
    (sandbox / SENTIMENT_FILES["sentiment_mood_contrast"]).unlink()
    with pytest.raises(app_data.ArtifactError, match=r"sentiment_mood_period_contrast\.csv"):
        app_data.read_artifacts(sandbox)


def test_a_duplicate_primary_key_is_rejected(sandbox):
    rewrite(sandbox, "sentiment_fund_links",
            lambda frame: pd.concat([frame, frame.head(1)], ignore_index=True))
    with pytest.raises(app_data.ArtifactError, match=r"shape|duplicate"):
        app_data.read_artifacts(sandbox)


def test_a_duplicate_key_that_keeps_the_shape_is_still_rejected(sandbox):
    def duplicate_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[1], "fund_name"] = frame.loc[frame.index[0], "fund_name"]
        return frame

    rewrite(sandbox, "sentiment_mood_contrast", duplicate_one)
    with pytest.raises(app_data.ArtifactError, match=r"duplicate|different fund universe"):
        app_data.read_artifacts(sandbox)


def test_a_mismatched_fund_universe_is_rejected(sandbox):
    def rename_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "fund_name"] = "Ghost Fund"
        return frame

    rewrite(sandbox, "sentiment_mood_summary", rename_one)
    with pytest.raises(app_data.ArtifactError, match="different fund universe"):
        app_data.read_artifacts(sandbox)


def test_exposure_weights_that_do_not_sum_to_one_are_rejected(sandbox):
    def bend_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "weight"] = float(frame.loc[frame.index[0], "weight"]) + 0.05
        return frame

    rewrite(sandbox, "sentiment_exposure_history", bend_one)
    with pytest.raises(app_data.ArtifactError, match="does not sum to 1"):
        app_data.read_artifacts(sandbox)


def test_a_negative_exposure_weight_is_rejected(sandbox):
    def negate(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "weight"] = -0.5
        return frame

    rewrite(sandbox, "sentiment_exposure_history", negate)
    with pytest.raises(app_data.ArtifactError, match="negative weight"):
        app_data.read_artifacts(sandbox)


def test_an_invalid_connection_class_count_is_rejected(sandbox):
    def reclassify(frame):
        frame = frame.copy()
        crypto = frame["connection_class"] == "none"
        frame.loc[frame.index[crypto][0], "connection_class"] = "exposure"
        return frame

    rewrite(sandbox, "sentiment_fund_links", reclassify)
    with pytest.raises(app_data.ArtifactError, match="connection classes"):
        app_data.read_artifacts(sandbox)


def test_the_wrong_fund_setting_weights_is_rejected(sandbox):
    def move_the_flag(frame):
        frame = frame.copy()
        frame["sets_weights"] = False
        frame.loc[frame.index[0], "sets_weights"] = True
        return frame

    rewrite(sandbox, "sentiment_fund_links", move_the_flag)
    with pytest.raises(app_data.ArtifactError, match="only Equity Risk Parity \\+ Sentiment"):
        app_data.read_artifacts(sandbox)


def test_two_funds_setting_weights_is_rejected(sandbox):
    rewrite(sandbox, "sentiment_fund_links",
            lambda frame: frame.assign(sets_weights=True))
    with pytest.raises(app_data.ArtifactError, match="exactly one fund"):
        app_data.read_artifacts(sandbox)


def test_a_crypto_row_reading_its_own_date_is_rejected(sandbox):
    def same_date(frame):
        frame = frame.copy()
        crypto = frame.index[frame["asset_family"] == "Crypto"]
        frame.loc[crypto[0], "mood_source_date"] = frame.loc[crypto[0], "date"]
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", same_date)
    with pytest.raises(app_data.ArtifactError, match="same-date or later mood"):
        app_data.read_artifacts(sandbox)


def test_an_equity_row_reading_a_different_date_is_rejected(sandbox):
    def shift_one(frame):
        frame = frame.copy()
        equity = frame.index[frame["asset_family"] == "Equity"]
        row = equity[0]
        earlier = pd.Timestamp(frame.loc[row, "date"]) - pd.Timedelta(days=1)
        frame.loc[row, "mood_source_date"] = earlier.strftime("%Y-%m-%d")
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", shift_one)
    with pytest.raises(app_data.ArtifactError,
                       match="does not read the mood state of its own trading date"):
        app_data.read_artifacts(sandbox)


def test_a_future_mood_date_is_rejected(sandbox):
    def look_ahead(frame):
        frame = frame.copy()
        equity = frame.index[frame["asset_family"] == "Equity"]
        frame.loc[equity[0], "mood_source_date"] = "2030-01-01"
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", look_ahead)
    with pytest.raises(app_data.ArtifactError, match="after its own return date"):
        app_data.read_artifacts(sandbox)


def test_a_changed_daily_return_is_rejected(sandbox):
    def nudge(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "daily_return"] = (
            float(frame.loc[frame.index[0], "daily_return"]) + 0.01)
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", nudge)
    with pytest.raises(app_data.ArtifactError, match="altered a published daily return"):
        app_data.read_artifacts(sandbox)


def test_an_unknown_mood_state_is_rejected(sandbox):
    def relabel(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "mood_state"] = "euphoric"
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", relabel)
    with pytest.raises(app_data.ArtifactError, match="unknown mood state"):
        app_data.read_artifacts(sandbox)


def test_an_unknown_state_in_the_mood_table_is_rejected(sandbox):
    def relabel(frame):
        frame = frame.copy()
        classified = frame.index[frame["mood_state"].notna()]
        frame.loc[classified[0], "mood_state"] = "panic"
        return frame

    rewrite(sandbox, "sentiment_mood_states", relabel)
    with pytest.raises(app_data.ArtifactError, match="unknown mood state"):
        app_data.read_artifacts(sandbox)


def test_a_wrong_warm_up_count_is_rejected(sandbox):
    def unmark(frame):
        frame = frame.copy()
        warm = frame.index[frame["is_warmup"] & frame["mood_20d"].notna()]
        frame.loc[warm[0], "is_warmup"] = False
        return frame

    rewrite(sandbox, "sentiment_mood_states", unmark)
    with pytest.raises(app_data.ArtifactError, match=r"warm-up mood date|carries no state"):
        app_data.read_artifacts(sandbox)


def test_a_crypto_exposure_row_carrying_a_sector_signal_is_rejected(sandbox):
    def score_the_coins(frame):
        frame = frame.copy()
        crypto = frame.index[frame["category"] == "Crypto"]
        frame.loc[crypto[0], "sector_signal"] = 0.12
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", score_the_coins)
    with pytest.raises(app_data.ArtifactError, match="carries a sector signal or rank"):
        app_data.read_artifacts(sandbox)


def test_a_reversed_bootstrap_interval_is_rejected(sandbox):
    def swap(frame):
        frame = frame.copy()
        low = frame.loc[frame.index[0], "bootstrap_ci_low"]
        frame.loc[frame.index[0], "bootstrap_ci_low"] = frame.loc[
            frame.index[0], "bootstrap_ci_high"]
        frame.loc[frame.index[0], "bootstrap_ci_high"] = low
        return frame

    rewrite(sandbox, "sentiment_mood_contrast", swap)
    with pytest.raises(app_data.ArtifactError, match="interval is reversed"):
        app_data.read_artifacts(sandbox)


@pytest.mark.parametrize(("column", "value"), [
    ("bootstrap_replications", 500),
    ("bootstrap_block_length", 20),
    ("random_seed", 1),
    ("warmup_mood_dates_excluded", 60),
    ("live_dates_excluded", 3),
    ("analysis_status", "proven predictive"),
])
def test_incorrect_bootstrap_metadata_is_rejected(sandbox, column, value):
    rewrite(sandbox, "sentiment_mood_contrast", lambda frame: frame.assign(**{column: value}))
    with pytest.raises(app_data.ArtifactError, match=f"declared {column}"):
        app_data.read_artifacts(sandbox)


def test_a_non_finite_contrast_estimate_is_rejected(sandbox):
    def blank_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "newey_west_se"] = np.inf
        return frame

    rewrite(sandbox, "sentiment_mood_contrast", blank_one)
    with pytest.raises(app_data.ArtifactError, match="non-finite estimate"):
        app_data.read_artifacts(sandbox)


def test_a_summary_that_does_not_reconcile_is_rejected(sandbox):
    def miscount(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "n_days"] = int(frame.loc[frame.index[0], "n_days"]) + 1
        return frame

    rewrite(sandbox, "sentiment_mood_summary", miscount)
    with pytest.raises(app_data.ArtifactError, match="do not reconcile"):
        app_data.read_artifacts(sandbox)


def test_a_changed_column_order_is_rejected(sandbox):
    rewrite(sandbox, "sentiment_mood_contrast",
            lambda frame: frame[list(frame.columns[::-1])])
    with pytest.raises(app_data.ArtifactError, match="column order"):
        app_data.read_artifacts(sandbox)


def test_an_untouched_sandbox_still_loads(sandbox):
    loaded = app_data.read_artifacts(sandbox)
    assert loaded.health["sentiment_link_funds"] == 13
    assert len(loaded.sentiment_mood_contrast) == 13


# ---------------------------------------------------------------------------
# Latest-exposure weights, identity, categories and the snapshot date
# ---------------------------------------------------------------------------

def test_a_negative_latest_exposure_weight_is_rejected(sandbox):
    """Previously accepted: only the history's weights were checked."""
    def negate(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "weight"] = -0.3
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", negate)
    with pytest.raises(app_data.ArtifactError, match="negative weight"):
        app_data.read_artifacts(sandbox)


def test_latest_exposure_that_does_not_sum_to_one_is_rejected(sandbox):
    """Previously accepted: the per-fund total was never reconciled."""
    def bump(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "weight"] = float(frame.loc[frame.index[0], "weight"]) + 0.2
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", bump)
    with pytest.raises(app_data.ArtifactError, match=r"sums to .*not 1"):
        app_data.read_artifacts(sandbox)


def test_a_non_finite_latest_exposure_weight_is_rejected(sandbox):
    def blank(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "weight"] = np.nan
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", blank)
    with pytest.raises(app_data.ArtifactError, match="missing or non-finite weight"):
        app_data.read_artifacts(sandbox)


def test_a_missing_mood_source_date_is_rejected(sandbox):
    """Previously accepted: NaT made every date comparison silently False."""
    def drop_source(frame):
        frame = frame.copy()
        crypto = frame.index[frame["asset_family"] == "Crypto"]
        frame.loc[crypto[0], "mood_source_date"] = None
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", drop_source)
    with pytest.raises(app_data.ArtifactError,
                       match=r"sentiment_fund_mood_alignment\.csv has a missing "
                             r"mood_source_date"):
        app_data.read_artifacts(sandbox)


def test_an_unknown_alignment_asset_family_is_rejected(sandbox):
    """Previously accepted: an unknown family satisfied neither calendar rule."""
    def relabel(frame):
        frame = frame.copy()
        crypto = frame.index[frame["asset_family"] == "Crypto"]
        frame.loc[crypto[0], "asset_family"] = "Commodities"
        return frame

    rewrite(sandbox, "sentiment_mood_alignment", relabel)
    with pytest.raises(app_data.ArtifactError,
                       match="does not carry one stable asset_family"):
        app_data.read_artifacts(sandbox)


def test_a_wrong_method_in_the_link_table_is_rejected(sandbox):
    def relabel(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "method"] = "Something Else"
        return frame

    rewrite(sandbox, "sentiment_fund_links", relabel)
    with pytest.raises(app_data.ArtifactError, match="but the fact sheet says"):
        app_data.read_artifacts(sandbox)


def test_a_wrong_asset_family_in_the_exposure_history_is_rejected(sandbox):
    def relabel(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "asset_family"] = "Crypto"
        return frame

    rewrite(sandbox, "sentiment_exposure_history", relabel)
    with pytest.raises(app_data.ArtifactError,
                       match="does not carry one stable asset_family"):
        app_data.read_artifacts(sandbox)


def test_a_family_relabelled_consistently_is_still_rejected(sandbox):
    """Stable but wrong is still wrong: it must match the fact sheet."""
    def relabel(frame):
        frame = frame.copy()
        rows = frame["fund_name"] == "Combined Equal Weight"
        frame.loc[rows, "asset_family"] = "Equity"
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", relabel)
    with pytest.raises(app_data.ArtifactError, match="but the fact sheet says"):
        app_data.read_artifacts(sandbox)


def test_a_ghost_category_is_rejected(sandbox):
    """The row count is preserved, so only the category SET catches this."""
    def rename_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "category"] = "Ghost Category"
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", rename_one)
    with pytest.raises(app_data.ArtifactError, match="the published holdings do not"):
        app_data.read_artifacts(sandbox)


def test_a_ghost_category_in_the_history_is_rejected(sandbox):
    def rename_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "category"] = "Ghost Category"
        return frame

    rewrite(sandbox, "sentiment_exposure_history", rename_one)
    with pytest.raises(app_data.ArtifactError, match="the published holdings do not"):
        app_data.read_artifacts(sandbox)


def test_a_duplicated_category_within_a_fund_is_rejected(sandbox):
    """Eleven rows, but one category twice and another missing."""
    def duplicate_one(frame):
        frame = frame.copy()
        fund = frame.index[frame["fund_name"] == "Equity Equal Weight"]
        frame.loc[fund[1], "category"] = frame.loc[fund[0], "category"]
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", duplicate_one)
    with pytest.raises(app_data.ArtifactError, match=r"repeats a category|duplicate"):
        app_data.read_artifacts(sandbox)


def test_a_second_as_of_date_is_rejected(sandbox):
    """Shape and keys survive; only the snapshot-date rule catches this."""
    def shift_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "as_of_date"] = "2022-06-01"
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", shift_one)
    with pytest.raises(app_data.ArtifactError, match="as_of_date value"):
        app_data.read_artifacts(sandbox)


def test_a_missing_latest_exposure_as_of_date_is_rejected(sandbox):
    """Previously accepted: dropna() ran before the uniqueness count, so one
    undated row hid behind the 142 correctly dated ones."""
    def blank_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "as_of_date"] = None
        return frame

    rewrite(sandbox, "sentiment_latest_exposure", blank_one)
    with pytest.raises(app_data.ArtifactError,
                       match=r"sentiment_latest_fund_exposure\.csv' has a missing as_of_date"):
        app_data.read_artifacts(sandbox)


def test_a_missing_link_as_of_date_is_rejected(sandbox):
    def blank_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "as_of_date"] = None
        return frame

    rewrite(sandbox, "sentiment_fund_links", blank_one)
    with pytest.raises(app_data.ArtifactError,
                       match=r"sentiment_fund_links\.csv' has a missing as_of_date"):
        app_data.read_artifacts(sandbox)


def test_a_second_link_as_of_date_is_rejected(sandbox):
    def shift_one(frame):
        frame = frame.copy()
        frame.loc[frame.index[0], "as_of_date"] = "2022-06-01"
        return frame

    rewrite(sandbox, "sentiment_fund_links", shift_one)
    with pytest.raises(app_data.ArtifactError,
                       match=r"sentiment_fund_links\.csv' carries 2 as_of_date value"):
        app_data.read_artifacts(sandbox)


def test_link_as_of_dates_moved_together_are_still_rejected(sandbox):
    """Consistent but wrong: it must equal the fact sheet's latest rebalance."""
    rewrite(sandbox, "sentiment_fund_links", lambda frame: frame.assign(as_of_date="2022-06-01"))
    with pytest.raises(app_data.ArtifactError,
                       match=r"sentiment_fund_links\.csv' is as of 2022-06-01"):
        app_data.read_artifacts(sandbox)


def test_both_snapshot_tables_use_the_fact_sheet_rebalance_date(artifacts):
    declared = artifacts.fact_sheet["latest_rebalance_date"].max()
    for name in ("sentiment_latest_exposure", "sentiment_fund_links"):
        dates = getattr(artifacts, name)["as_of_date"]
        assert dates.notna().all(), name
        assert dates.nunique() == 1, name
        assert pd.Timestamp(dates.iloc[0]) == pd.Timestamp(declared), name
    assert pd.Timestamp(declared) == pd.Timestamp("2023-12-01")
    assert artifacts.health["sentiment_exposure_as_of"] == pd.Timestamp(declared)


def test_a_snapshot_dated_away_from_the_fact_sheet_is_rejected(sandbox):
    def shift_all(frame):
        return frame.assign(as_of_date="2022-06-01")

    rewrite(sandbox, "sentiment_latest_exposure", shift_all)
    with pytest.raises(app_data.ArtifactError, match="latest rebalance is"):
        app_data.read_artifacts(sandbox)


def test_the_expected_categories_come_from_the_published_holdings(artifacts):
    """One list in the codebase, not a second handwritten one."""
    published = set(artifacts.holdings["sector_or_asset_class"].unique())
    assert len(published) == app_data.SENTIMENT_CATEGORIES == 11
    assert set(artifacts.sentiment_latest_exposure["category"]) == published
    assert set(artifacts.sentiment_exposure_history["category"]) == published


def test_the_identity_reconciles_to_the_fact_sheet(artifacts):
    expected = (artifacts.fact_sheet[["fund_name", "asset_family", "method"]]
                .drop_duplicates().sort_values("fund_name").reset_index(drop=True))
    for name in app_data.SENTIMENT_IDENTITY_ARTIFACTS:
        observed = (getattr(artifacts, name)[["fund_name", "asset_family", "method"]]
                    .drop_duplicates().sort_values("fund_name").reset_index(drop=True))
        pd.testing.assert_frame_equal(observed, expected)


def test_the_latest_snapshot_matches_the_fact_sheet_rebalance(artifacts):
    as_of = artifacts.sentiment_latest_exposure["as_of_date"].unique()
    assert len(as_of) == 1
    assert pd.Timestamp(as_of[0]) == artifacts.fact_sheet["latest_rebalance_date"].max()


# ---------------------------------------------------------------------------
# Import isolation
# ---------------------------------------------------------------------------

def test_importing_app_data_pulls_in_no_build_time_module():
    """The deployed app reads CSVs; it must never import the estimation stack."""
    script = (
        "import sys; import src.app_data as _; "
        "leaked = [name for name in ('src.sentiment_link', 'src.sentiment_link_artifacts', "
        "'statsmodels') if name in sys.modules]; print(leaked)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "[]", result.stdout


def test_reading_the_artifacts_pulls_in_no_build_time_module():
    script = (
        "import sys; import src.app_data as data; data.read_artifacts(); "
        "leaked = [name for name in ('src.sentiment_link', 'src.sentiment_link_artifacts', "
        "'statsmodels') if name in sys.modules]; print(leaked)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "[]", result.stdout


def test_the_app_data_source_imports_no_build_time_module():
    """Naming the builder in a comment is fine; importing it is not."""
    source = (ROOT / "src" / "app_data.py").read_text(encoding="utf-8")
    imports = [line.strip() for line in source.splitlines()
               if line.strip().startswith(("import ", "from "))]
    for line in imports:
        for banned in ("statsmodels", "sentiment_link"):
            assert banned not in line, f"{line!r} imports {banned}"
    assert "scripts/build_sentiment_link_artifacts.py" in source  # documented, not imported


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
