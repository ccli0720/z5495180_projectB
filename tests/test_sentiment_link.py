"""Sentiment-link invariants: which funds the sentiment system touches, and how.

The synthetic tests build small shelves by hand so every validation and
reconciliation rule has an arithmetic expectation. The read-only tests replay the
saved artifacts - `fund_weights.csv`, `current_fund_holdings.csv` and the sector
index - and assert the shape of the real 13-fund shelf. Nothing here downloads,
scores, or writes anything.

    python -m pytest -q tests/test_sentiment_link.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import statsmodels.api as sm  # declared in requirements-dev.txt
from src import fusion, portfolios
from src import sentiment_link as link

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"

SECTORS = {
    "AAA": "Tech", "BBB": "Energy", "CCC": "Utilities",
}
SECTOR_MAP = pd.Series(SECTORS, name="sector").rename_axis("ticker")
MINI_SECTORS = len(set(SECTORS.values()))   # a toy shelf, not the real ten
COINS = ("XBT-USD", "XET-USD")

# A miniature shelf carrying one fund of each class plus the control, so the
# link invariants can be exercised without the full thirteen.
MINI_SHELF = [
    (link.DIRECT_FUND, "Equity", "Risk Parity + Sentiment", "equity"),
    (link.CONTROL_FUND, "Equity", "Risk Parity", "equity"),
    ("Combined Equal Weight", "Combined", "Equal Weight", "combined"),
    ("Crypto Equal Weight", "Crypto", "Equal Weight", "crypto"),
]


def weight_rows(fund, family, method, kind, dates):
    """Weights for one fund across `dates`, summing to one at each rebalance."""
    rows = []
    for position, date in enumerate(dates):
        if kind == "equity":
            holdings = {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2}
        elif kind == "combined":
            # The crypto sleeve moves over time, so min/mean/max differ.
            crypto = 0.10 + 0.05 * position
            holdings = {"AAA": (1 - crypto) / 2, "BBB": (1 - crypto) / 2, "CCC": 0.0,
                        COINS[0]: crypto / 2, COINS[1]: crypto / 2}
        else:
            holdings = {COINS[0]: 0.6, COINS[1]: 0.4}
        for ticker, weight in holdings.items():
            rows.append({
                "fund_name": fund, "asset_family": family, "method": method,
                "rebalance_date": date, "ticker": ticker, "target_weight": float(weight),
                "is_latest_rebalance": date == dates[-1],
            })
    return rows


def mini_weights(dates=("2023-10-01", "2023-11-01", "2023-12-01")) -> pd.DataFrame:
    stamps = [pd.Timestamp(d) for d in dates]
    rows = []
    for fund, family, method, kind in MINI_SHELF:
        rows.extend(weight_rows(fund, family, method, kind, stamps))
    return pd.DataFrame(rows)


def mini_link(**kwargs) -> pd.DataFrame:
    return link.sentiment_link_table(
        mini_weights(), SECTOR_MAP, crypto_tickers=COINS,
        expected_funds=len(MINI_SHELF), expected_sectors=MINI_SECTORS, **kwargs,
    )


# ---------------------------------------------------------------------------
# The sector map and the eleven categories
# ---------------------------------------------------------------------------

def test_categories_are_the_sectors_plus_crypto_last():
    cats = link.categories(SECTOR_MAP, expected_sectors=MINI_SECTORS)
    assert cats == ["Energy", "Tech", "Utilities", link.CRYPTO_CATEGORY]
    assert cats[-1] == link.CRYPTO_CATEGORY
    assert len(cats) == len(set(SECTORS.values())) + 1


def test_sector_map_validation_rejects_every_ambiguous_map():
    with pytest.raises(ValueError, match="empty"):
        link.validate_sector_map(pd.Series(dtype=object))
    duplicated = pd.Series(["Tech", "Energy"], index=["AAA", "AAA"])
    with pytest.raises(ValueError, match="more than one sector"):
        link.validate_sector_map(duplicated)
    gapped = pd.Series({"AAA": "Tech", "BBB": None})
    with pytest.raises(ValueError, match="no sector for"):
        link.validate_sector_map(gapped)
    with pytest.raises(ValueError, match="not an equity sector"):
        link.validate_sector_map(pd.Series({"AAA": "Tech", "XBT-USD": "Crypto"}))
    with pytest.raises(ValueError, match="covers 3 sector"):
        link.validate_sector_map(SECTOR_MAP, expected_sectors=10)


# ---------------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------------

def test_weight_validation_accepts_the_mini_shelf():
    frame = link.validate_fund_weights(mini_weights(), expected_funds=len(MINI_SHELF))
    assert len(frame) == len(mini_weights())
    assert link.as_of_date(mini_weights(), expected_funds=len(MINI_SHELF)) == (
        pd.Timestamp("2023-12-01")
    )


def test_weight_validation_rejects_a_missing_column():
    broken = mini_weights().drop(columns=["is_latest_rebalance"])
    with pytest.raises(ValueError, match="missing required column"):
        link.validate_fund_weights(broken, expected_funds=len(MINI_SHELF))


def test_weight_validation_rejects_duplicate_keys():
    broken = pd.concat([mini_weights(), mini_weights().head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        link.validate_fund_weights(broken, expected_funds=len(MINI_SHELF))


@pytest.mark.parametrize(("value", "message"), [
    (np.nan, "non-finite"), (-0.5, "negative"),
])
def test_weight_validation_rejects_invalid_weights(value, message):
    broken = mini_weights()
    broken.loc[0, "target_weight"] = value
    with pytest.raises(ValueError, match=message):
        link.validate_fund_weights(broken, expected_funds=len(MINI_SHELF))


def test_weight_validation_rejects_a_rebalance_that_does_not_sum_to_one():
    broken = mini_weights()
    broken.loc[0, "target_weight"] += 0.25
    with pytest.raises(ValueError, match="not 1"):
        link.validate_fund_weights(broken, expected_funds=len(MINI_SHELF))


def test_weight_validation_rejects_an_incomplete_shelf():
    with pytest.raises(ValueError, match="expected 13"):
        link.validate_fund_weights(mini_weights())


def test_weight_validation_rejects_bad_latest_rebalance_flags():
    none_flagged = mini_weights()
    none_flagged["is_latest_rebalance"] = False
    with pytest.raises(ValueError, match="no row is flagged"):
        link.validate_fund_weights(none_flagged, expected_funds=len(MINI_SHELF))

    two_dates = mini_weights()
    two_dates.loc[two_dates["rebalance_date"] == pd.Timestamp("2023-11-01"),
                  "is_latest_rebalance"] = True
    with pytest.raises(ValueError, match="more than one latest rebalance"):
        link.validate_fund_weights(two_dates, expected_funds=len(MINI_SHELF))

    unflagged_fund = mini_weights()
    unflagged_fund.loc[unflagged_fund["fund_name"] == link.CONTROL_FUND,
                       "is_latest_rebalance"] = False
    with pytest.raises(ValueError, match="no latest-rebalance flag"):
        link.validate_fund_weights(unflagged_fund, expected_funds=len(MINI_SHELF))

    wrong_date = mini_weights()
    wrong_date["is_latest_rebalance"] = wrong_date["rebalance_date"] == pd.Timestamp("2023-11-01")
    with pytest.raises(ValueError, match="does not mark the last rebalance"):
        link.validate_fund_weights(wrong_date, expected_funds=len(MINI_SHELF))


def test_weight_validation_rejects_funds_that_disagree_on_the_as_of_date():
    broken = mini_weights()
    is_control = broken["fund_name"] == link.CONTROL_FUND
    late = broken[is_control & (broken["rebalance_date"] == pd.Timestamp("2023-12-01"))].copy()
    late["rebalance_date"] = pd.Timestamp("2024-01-01")
    late["is_latest_rebalance"] = True
    broken.loc[is_control, "is_latest_rebalance"] = False
    broken = pd.concat([broken, late], ignore_index=True)
    with pytest.raises(ValueError, match="no common as_of_date"):
        link.validate_fund_weights(broken, expected_funds=len(MINI_SHELF))


# ---------------------------------------------------------------------------
# Exposure
# ---------------------------------------------------------------------------

def test_exposure_history_is_dense_and_keeps_zero_categories():
    history = link.fund_exposure_history(mini_weights(), SECTOR_MAP, crypto_tickers=COINS,
                               expected_funds=len(MINI_SHELF),
                               expected_sectors=MINI_SECTORS)
    categories = link.categories(SECTOR_MAP, expected_sectors=MINI_SECTORS)
    assert list(history.columns) == link.EXPOSURE_COLUMNS
    assert not history.duplicated(["fund_name", "rebalance_date", "category"]).any()
    per_key = history.groupby(["fund_name", "rebalance_date"]).size()
    assert (per_key == len(categories)).all()
    # Combined holds nothing in Utilities, and the row survives at zero.
    zero = history[(history["fund_name"] == "Combined Equal Weight")
                   & (history["category"] == "Utilities")]
    assert len(zero) == 3 and (zero["weight"] == 0.0).all()
    assert not zero["is_material"].any()


def test_exposure_never_marks_crypto_as_sentiment_mapped():
    history = link.fund_exposure_history(mini_weights(), SECTOR_MAP, crypto_tickers=COINS,
                               expected_funds=len(MINI_SHELF),
                               expected_sectors=MINI_SECTORS)
    crypto = history[history["category"] == link.CRYPTO_CATEGORY]
    assert not crypto["is_sentiment_mapped"].any()
    assert history.loc[history["category"] != link.CRYPTO_CATEGORY, "is_sentiment_mapped"].all()


def test_exposure_rejects_an_unmapped_or_double_declared_ticker():
    stray = mini_weights()
    stray.loc[stray["ticker"] == "CCC", "ticker"] = "ZZZ"
    with pytest.raises(ValueError, match="neither declared universe"):
        link.fund_exposure_history(stray, SECTOR_MAP, crypto_tickers=COINS,
                                   expected_funds=len(MINI_SHELF),
                                   expected_sectors=MINI_SECTORS)
    mislabelled = pd.concat([SECTOR_MAP, pd.Series({"XBT-USD": "Tech"})])
    with pytest.raises(ValueError, match="also carry an equity sector"):
        link.fund_exposure_history(mini_weights(), mislabelled, crypto_tickers=COINS,
                                   expected_funds=len(MINI_SHELF),
                                   expected_sectors=MINI_SECTORS)


def test_mapped_and_unmapped_shares_reconcile_to_one():
    history = link.fund_exposure_history(mini_weights(), SECTOR_MAP, crypto_tickers=COINS,
                               expected_funds=len(MINI_SHELF),
                               expected_sectors=MINI_SECTORS)
    shares = link.mapped_share_history(history)
    total = shares["mapped_weight_share"] + shares["unmapped_weight_share"]
    assert np.allclose(total.to_numpy(), 1.0, atol=link.SHARE_TOLERANCE)
    crypto_only = shares[shares["fund_name"] == "Crypto Equal Weight"]
    assert (crypto_only["mapped_weight_share"] == 0.0).all()
    equity_only = shares[shares["fund_name"] == link.CONTROL_FUND]
    assert np.allclose(equity_only["mapped_weight_share"].to_numpy(), 1.0,
                       atol=link.SHARE_TOLERANCE)


def test_latest_exposure_snapshot_is_dense_and_stamped():
    latest = link.latest_fund_exposure(mini_weights(), SECTOR_MAP, crypto_tickers=COINS,
                                       expected_funds=len(MINI_SHELF),
                                       expected_sectors=MINI_SECTORS)
    assert list(latest.columns) == link.LATEST_EXPOSURE_COLUMNS
    assert (latest["as_of_date"] == pd.Timestamp("2023-12-01")).all()
    assert len(latest) == len(MINI_SHELF) * (MINI_SECTORS + 1)
    assert latest[["sector_signal", "sector_rank"]].isna().all().all()


# ---------------------------------------------------------------------------
# Classification and the link table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("fund", "family", "expected"), [
    (link.DIRECT_FUND, "Equity", link.CONNECTION_DIRECT),
    (link.CONTROL_FUND, "Equity", link.CONNECTION_EXPOSURE),
    ("Combined Maximum Sharpe", "Combined", link.CONNECTION_EXPOSURE),
    ("Crypto Risk Parity", "Crypto", link.CONNECTION_NONE),
])
def test_funds_are_classified_into_one_class_each(fund, family, expected):
    assert link.classify_fund(fund, family) == expected


def test_only_exposure_funds_other_than_the_control_get_a_scenario_name():
    assert link.research_scenario_name(link.DIRECT_FUND, link.CONNECTION_DIRECT) == ""
    assert link.research_scenario_name(link.CONTROL_FUND, link.CONNECTION_EXPOSURE) == ""
    assert link.research_scenario_name("Crypto Risk Parity", link.CONNECTION_NONE) == ""
    name = link.research_scenario_name("Combined Risk Parity", link.CONNECTION_EXPOSURE)
    assert name == "[Research] Combined Risk Parity + Sentiment"
    assert name.startswith(link.RESEARCH_PREFIX) and name.endswith(link.RESEARCH_SUFFIX)


def test_the_mini_link_table_reconciles():
    table = mini_link()
    assert list(table.columns) == link.LINK_COLUMNS
    assert int(table["sets_weights"].sum()) == 1
    assert table.loc[table["sets_weights"], "fund_name"].iloc[0] == link.DIRECT_FUND
    assert table["connection_class"].value_counts().to_dict() == {
        link.CONNECTION_EXPOSURE: 2, link.CONNECTION_DIRECT: 1, link.CONNECTION_NONE: 1,
    }
    pairing = table.set_index("fund_name")["control_pairing"]
    assert pairing[link.DIRECT_FUND] == link.CONTROL_FUND
    assert pairing[link.CONTROL_FUND] == link.DIRECT_FUND
    assert (table.loc[table["connection_class"] == link.CONNECTION_NONE, "signal_name"] == "").all()


def test_the_mapped_share_range_is_computed_not_assumed():
    """The Combined crypto sleeve grows, so min, mean and max must differ."""
    table = mini_link().set_index("fund_name")
    row = table.loc["Combined Equal Weight"]
    assert row["mapped_weight_share_max"] == pytest.approx(0.90, abs=1e-12)
    assert row["mapped_weight_share_latest"] == pytest.approx(0.80, abs=1e-12)
    assert row["mapped_weight_share_min"] == pytest.approx(0.80, abs=1e-12)
    assert row["mapped_weight_share_mean"] == pytest.approx(0.85, abs=1e-12)
    assert row["unmapped_weight_share_latest"] == pytest.approx(0.20, abs=1e-12)
    assert row["mapped_weight_share_latest"] + row["unmapped_weight_share_latest"] == (
        pytest.approx(1.0, abs=link.SHARE_TOLERANCE)
    )


def test_a_second_direct_fund_is_refused():
    weights = mini_weights()
    impostor = weights[weights["fund_name"] == link.CONTROL_FUND].copy()
    impostor["fund_name"] = link.DIRECT_FUND
    with pytest.raises(ValueError, match="duplicate"):
        link.sentiment_link_table(
            pd.concat([weights, impostor], ignore_index=True), SECTOR_MAP,
            crypto_tickers=COINS, expected_funds=len(MINI_SHELF),
            expected_sectors=MINI_SECTORS,
        )


# ---------------------------------------------------------------------------
# Declared universes, declared identity, declared signal, declared flags
# ---------------------------------------------------------------------------

def test_the_crypto_universe_must_be_declared_not_inferred():
    """Omission is a TypeError; nothing is quietly classified as crypto."""
    with pytest.raises(TypeError, match="crypto_tickers"):
        link.fund_exposure_history(mini_weights(), SECTOR_MAP,
                                   expected_funds=len(MINI_SHELF),
                                   expected_sectors=MINI_SECTORS)
    with pytest.raises(ValueError, match="declared explicitly"):
        link.validate_crypto_universe(None, SECTOR_MAP)
    with pytest.raises(ValueError, match="repeats"):
        link.validate_crypto_universe([COINS[0], COINS[0]], SECTOR_MAP)
    with pytest.raises(ValueError, match="missing ticker"):
        link.validate_crypto_universe([COINS[0], None], SECTOR_MAP)
    with pytest.raises(ValueError, match="also carry an equity sector"):
        link.validate_crypto_universe(["AAA"], SECTOR_MAP)
    # An equity-only shelf declares an empty crypto universe, and that is legal.
    assert list(link.validate_crypto_universe([], SECTOR_MAP)) == []


def test_a_misspelled_ticker_is_rejected_rather_than_treated_as_crypto():
    """The regression: TYPO is not in the sector map and is not declared crypto."""
    typo = mini_weights()
    typo.loc[typo["ticker"] == "CCC", "ticker"] = "TYPO"
    with pytest.raises(ValueError, match=r"neither declared universe.*TYPO"):
        link.fund_exposure_history(typo, SECTOR_MAP, crypto_tickers=COINS,
                                   expected_funds=len(MINI_SHELF),
                                   expected_sectors=MINI_SECTORS)
    # And it is still rejected when the caller declares only the real coins.
    with pytest.raises(ValueError, match="TYPO"):
        link.sentiment_link_table(typo, SECTOR_MAP, crypto_tickers=COINS,
                                  expected_funds=len(MINI_SHELF),
                                  expected_sectors=MINI_SECTORS)


def test_fund_identity_must_be_constant_across_rows():
    drifting = mini_weights()
    mask = ((drifting["fund_name"] == link.CONTROL_FUND)
            & (drifting["rebalance_date"] == pd.Timestamp("2023-12-01")))
    drifting.loc[mask, "asset_family"] = "Combined"
    with pytest.raises(ValueError, match="does not carry one asset_family and method"):
        link.validate_fund_weights(drifting, expected_funds=len(MINI_SHELF))


def test_a_relabelled_crypto_fund_is_refused_an_exposure_class():
    """The regression: relabelling a crypto-only fund must not buy it an overlay."""
    relabelled = mini_weights()
    relabelled.loc[relabelled["fund_name"] == "Crypto Equal Weight",
                   "asset_family"] = "Combined"
    with pytest.raises(ValueError, match="never holds material equity exposure"):
        link.sentiment_link_table(relabelled, SECTOR_MAP, crypto_tickers=COINS,
                                  expected_funds=len(MINI_SHELF),
                                  expected_sectors=MINI_SECTORS)


def test_family_labels_are_checked_against_the_weights_that_back_them():
    equity_with_coins = mini_weights()
    control = equity_with_coins["fund_name"] == link.CONTROL_FUND
    equity_with_coins.loc[control & (equity_with_coins["ticker"] == "CCC"), "ticker"] = COINS[0]
    with pytest.raises(ValueError, match="declared Equity but holds material cryptocurrency"):
        link.fund_exposure_history(equity_with_coins, SECTOR_MAP, crypto_tickers=COINS,
                                   expected_funds=len(MINI_SHELF),
                                   expected_sectors=MINI_SECTORS).pipe(
            link.validate_family_exposure)

    combined_without_coins = mini_weights()
    combined = combined_without_coins["fund_name"] == "Combined Equal Weight"
    combined_without_coins = combined_without_coins[~(combined & combined_without_coins[
        "ticker"].isin(COINS))].copy()
    equity_rows = combined & ~combined_without_coins["ticker"].isin(COINS)
    combined_without_coins.loc[
        combined_without_coins["fund_name"] == "Combined Equal Weight", "target_weight"
    ] = 1 / 3
    del equity_rows
    with pytest.raises(ValueError, match="never holds material cryptocurrency"):
        link.validate_family_exposure(
            link.fund_exposure_history(combined_without_coins, SECTOR_MAP,
                                       crypto_tickers=COINS,
                                       expected_funds=len(MINI_SHELF),
                                       expected_sectors=MINI_SECTORS)
        )


def test_the_signal_universe_must_match_the_declared_sectors_exactly(shelf):
    """The regression: a FakeSector column is rejected before any ranking."""
    padded = shelf["signal"].copy()
    padded["FakeSector"] = 0.05
    with pytest.raises(ValueError, match="unexpected \\['FakeSector'\\]"):
        link.latest_fund_exposure(shelf["weights"], shelf["sector_map"],
                                  crypto_tickers=shelf["crypto"], signal_wide=padded)
    short = shelf["signal"].drop(columns=["Tech"])
    with pytest.raises(ValueError, match=r"missing \['Tech'\]"):
        link.latest_fund_exposure(shelf["weights"], shelf["sector_map"],
                                  crypto_tickers=shelf["crypto"], signal_wide=short)


def test_a_partially_flagged_latest_rebalance_is_rejected():
    """The regression: one ticker unflagged on the latest date, the rest flagged."""
    partial = mini_weights()
    latest = partial["rebalance_date"] == pd.Timestamp("2023-12-01")
    target = partial[latest & (partial["fund_name"] == link.CONTROL_FUND)].index[0]
    partial.loc[target, "is_latest_rebalance"] = False
    with pytest.raises(ValueError, match="partially flagged latest rebalance"):
        link.validate_fund_weights(partial, expected_funds=len(MINI_SHELF))


def test_a_flag_before_the_last_rebalance_is_rejected():
    """Flagging an earlier row is caught either as two flagged dates or as a leak."""
    leaked = mini_weights()
    early = leaked["rebalance_date"] == pd.Timestamp("2023-10-01")
    leaked.loc[leaked[early].index[0], "is_latest_rebalance"] = True
    with pytest.raises(ValueError, match="more than one latest rebalance"):
        link.validate_fund_weights(leaked, expected_funds=len(MINI_SHELF))

    # And when the fund flags ONLY an early date, the flag does not mark its last
    # rebalance - a different message, the same refusal.
    misplaced = mini_weights()
    fund = misplaced["fund_name"] == link.CONTROL_FUND
    misplaced.loc[fund, "is_latest_rebalance"] = (
        misplaced.loc[fund, "rebalance_date"] == pd.Timestamp("2023-10-01")
    )
    with pytest.raises(ValueError, match="does not mark the last rebalance"):
        link.validate_fund_weights(misplaced, expected_funds=len(MINI_SHELF))


def test_the_latest_flag_must_be_boolean():
    stringly = mini_weights()
    stringly["is_latest_rebalance"] = stringly["is_latest_rebalance"].astype(str)
    with pytest.raises(ValueError, match="must be boolean"):
        link.validate_fund_weights(stringly, expected_funds=len(MINI_SHELF))


def test_expected_class_counts_are_enforced_when_supplied():
    with pytest.raises(ValueError, match="connection classes are"):
        mini_link(expected_class_counts={link.CONNECTION_DIRECT: 1,
                                         link.CONNECTION_EXPOSURE: 3,
                                         link.CONNECTION_NONE: 0})
    table = mini_link(expected_class_counts={link.CONNECTION_DIRECT: 1,
                                             link.CONNECTION_EXPOSURE: 2,
                                             link.CONNECTION_NONE: 1})
    assert len(table) == len(MINI_SHELF)


# ---------------------------------------------------------------------------
# The saved 13-fund shelf, read-only
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def shelf():
    """The real weights, sector map, crypto list and sector index. Read-only."""
    paths = {
        "weights": RESULTS / "data" / "fund_weights.csv",
        "holdings": RESULTS / "tables" / "current_fund_holdings.csv",
        "index": RESULTS / "data" / "sector_sentiment_index.csv",
        "metrics": RESULTS / "tables" / "performance_metrics.csv",
    }
    for name, path in paths.items():                            # pragma: no cover
        if not path.exists():
            pytest.skip(f"{path.name} not built yet - run scripts/run_part_b.py")
    holdings = pd.read_csv(paths["holdings"])
    equity = holdings[holdings["fund_name"] == "Equity Equal Weight"]
    return {
        "weights": pd.read_csv(paths["weights"], parse_dates=["rebalance_date"]),
        "sector_map": equity.set_index("ticker")["sector_or_asset_class"],
        "crypto": tuple(sorted(
            holdings.loc[holdings["sector_or_asset_class"] == link.CRYPTO_CATEGORY, "ticker"]
            .unique()
        )),
        "signal": fusion.prepare_signal_frame(
            pd.read_csv(paths["index"], parse_dates=["date"])
        ),
        "metrics": pd.read_csv(paths["metrics"]),
    }


@pytest.fixture(scope="module")
def real_link(shelf):
    return link.sentiment_link_table(
        shelf["weights"], shelf["sector_map"], crypto_tickers=shelf["crypto"]
    )


@pytest.fixture(scope="module")
def real_latest(shelf):
    return link.latest_fund_exposure(
        shelf["weights"], shelf["sector_map"], crypto_tickers=shelf["crypto"],
        signal_wide=shelf["signal"],
    )


def test_the_real_sector_map_holds_ten_sectors_and_eleven_categories(shelf):
    link.validate_sector_map(shelf["sector_map"], expected_sectors=link.EXPECTED_EQUITY_SECTORS)
    assert len(link.categories(shelf["sector_map"])) == link.EXPECTED_CATEGORIES
    assert len(shelf["crypto"]) == 10


def test_the_real_link_table_covers_thirteen_funds_once_each(real_link):
    assert len(real_link) == link.EXPECTED_FUNDS
    assert real_link["fund_name"].is_unique
    assert list(real_link.columns) == link.LINK_COLUMNS


def test_the_real_classes_partition_one_eight_and_four(real_link):
    counts = real_link["connection_class"].value_counts().to_dict()
    assert counts == {link.CONNECTION_EXPOSURE: 8, link.CONNECTION_NONE: 4,
                      link.CONNECTION_DIRECT: 1}
    assert sum(counts.values()) == link.EXPECTED_FUNDS
    exposure = real_link[real_link["connection_class"] == link.CONNECTION_EXPOSURE]
    assert set(exposure["asset_family"]) == {"Equity", "Combined"}
    assert len(exposure[exposure["asset_family"] == "Equity"]) == 4
    assert len(exposure[exposure["asset_family"] == "Combined"]) == 4
    assert set(real_link.loc[real_link["connection_class"] == link.CONNECTION_NONE,
                             "asset_family"]) == {"Crypto"}


def test_exactly_one_real_fund_sets_weights_from_sentiment(real_link):
    assert int(real_link["sets_weights"].sum()) == 1
    direct = real_link[real_link["sets_weights"]].iloc[0]
    assert direct["fund_name"] == link.DIRECT_FUND
    assert direct["connection_class"] == link.CONNECTION_DIRECT
    assert direct["control_pairing"] == link.CONTROL_FUND
    control = real_link.set_index("fund_name").loc[link.CONTROL_FUND]
    assert control["control_pairing"] == link.DIRECT_FUND
    assert control["overlay_scenario_name"] == ""


def test_seven_real_funds_carry_a_research_scenario_name(real_link):
    scenarios = real_link.loc[real_link["overlay_scenario_name"] != "", "overlay_scenario_name"]
    assert len(scenarios) == 7
    assert scenarios.is_unique
    for name in scenarios:
        assert name.startswith(link.RESEARCH_PREFIX)
        assert name.endswith(link.RESEARCH_SUFFIX)
    named = set(real_link.loc[real_link["overlay_scenario_name"] != "", "fund_name"])
    assert link.CONTROL_FUND not in named
    assert link.DIRECT_FUND not in named


def test_no_research_scenario_is_a_published_fund(real_link, shelf):
    published = set(shelf["metrics"]["fund_name"]) | set(real_link["fund_name"])
    assert len(published) == link.EXPECTED_FUNDS
    for name in real_link["overlay_scenario_name"]:
        if name:
            assert name not in published


def test_the_real_latest_exposure_is_one_hundred_and_forty_three_dense_rows(real_latest):
    assert len(real_latest) == link.EXPECTED_LATEST_EXPOSURE_ROWS == 143
    assert not real_latest.duplicated(["fund_name", "as_of_date", "category"]).any()
    per_fund = real_latest.groupby("fund_name").size()
    assert len(per_fund) == link.EXPECTED_FUNDS
    assert (per_fund == link.EXPECTED_CATEGORIES).all()


def test_the_real_as_of_date_is_the_december_2023_rebalance(real_latest, shelf):
    assert real_latest["as_of_date"].nunique() == 1
    assert real_latest["as_of_date"].iloc[0] == pd.Timestamp("2023-12-01")
    assert link.as_of_date(shelf["weights"]) == pd.Timestamp("2023-12-01")


def test_ninety_two_real_latest_rows_carry_a_material_weight(real_latest):
    """92 material cells, matching the holdings table's 92 fund-sector groups.

    Five further cells are non-zero only as optimiser dust (<= 2.5e-14 in the
    Maximum Sharpe funds), which is why materiality is judged against the
    project's own holding threshold rather than against exact zero.
    """
    assert int(real_latest["is_material"].sum()) == 92
    dust = real_latest[(real_latest["weight"] > 0) & (~real_latest["is_material"])]
    assert len(dust) == 5
    assert dust["weight"].max() < link.MATERIAL_WEIGHT_THRESHOLD


def test_every_real_fund_exposure_sums_to_one(real_latest):
    totals = real_latest.groupby("fund_name")["weight"].sum()
    assert np.allclose(totals.to_numpy(), 1.0, atol=portfolios.WEIGHT_SUM_TOLERANCE)


def test_real_crypto_rows_carry_no_sector_signal_or_rank(real_latest):
    crypto = real_latest[real_latest["category"] == link.CRYPTO_CATEGORY]
    assert len(crypto) == link.EXPECTED_FUNDS
    assert crypto["sector_signal"].isna().all()
    assert crypto["sector_rank"].isna().all()
    assert not crypto["is_sentiment_mapped"].any()


def test_real_equity_sector_rows_carry_a_lagged_signal_and_a_centred_rank(real_latest, shelf):
    scored = real_latest[real_latest["category"] != link.CRYPTO_CATEGORY]
    assert len(scored) == link.EXPECTED_FUNDS * link.EXPECTED_EQUITY_SECTORS
    assert scored["sector_signal"].notna().all()
    assert scored["sector_rank"].notna().all()
    assert scored["sector_rank"].between(-1.0, 1.0).all()

    stamp = pd.Timestamp("2023-12-01")
    signal, meta = fusion.sector_signal_at(shelf["signal"], stamp, window=fusion.SIGNAL_WINDOW)
    ranks = fusion.centred_rank_scores(signal)
    # Only lagged information: the newest raw headline date precedes the snapshot.
    assert meta["same_day_raw_sentiment_used"] is False
    assert meta["latest_raw_sentiment_date"] < stamp
    assert meta["signal_observations"] == fusion.SIGNAL_WINDOW
    assert meta["signal_window_end"] <= stamp
    for sector in signal.index:
        rows = scored[scored["category"] == sector]
        assert np.allclose(rows["sector_signal"].to_numpy(), float(signal[sector]), atol=1e-12)
        assert np.allclose(rows["sector_rank"].to_numpy(), float(ranks[sector]), atol=1e-12)


def test_real_mapped_shares_split_correctly_by_family(real_link):
    indexed = real_link.set_index("fund_name")
    for fund, row in indexed.iterrows():
        latest = row["mapped_weight_share_latest"]
        assert latest + row["unmapped_weight_share_latest"] == pytest.approx(
            1.0, abs=link.SHARE_TOLERANCE
        )
        assert row["mapped_weight_share_min"] <= row["mapped_weight_share_mean"]
        assert row["mapped_weight_share_mean"] <= row["mapped_weight_share_max"]
        if row["asset_family"] == "Crypto":
            assert latest == 0.0
            assert row["mapped_weight_share_max"] == 0.0
        elif row["asset_family"] == "Equity":
            assert latest == pytest.approx(1.0, abs=link.SHARE_TOLERANCE)
            assert row["unmapped_weight_share_latest"] == pytest.approx(
                0.0, abs=link.SHARE_TOLERANCE
            )
        else:
            assert 0.0 < latest < 1.0, fund
            assert row["unmapped_weight_share_latest"] > 0.0


def test_real_mapped_share_statistics_come_from_the_full_history(shelf, real_link):
    """Recomputed independently from the saved weights, not read back."""
    weights = shelf["weights"]
    crypto = set(shelf["crypto"])
    weights = weights.assign(is_crypto=weights["ticker"].isin(crypto))
    per_rebalance = (weights[~weights["is_crypto"]]
                     .groupby(["fund_name", "rebalance_date"])["target_weight"].sum())
    expected = per_rebalance.groupby("fund_name").agg(["min", "mean", "max"])
    indexed = real_link.set_index("fund_name")
    for fund in expected.index:
        assert indexed.loc[fund, "mapped_weight_share_min"] == pytest.approx(
            expected.loc[fund, "min"], abs=1e-12)
        assert indexed.loc[fund, "mapped_weight_share_mean"] == pytest.approx(
            expected.loc[fund, "mean"], abs=1e-12)
        assert indexed.loc[fund, "mapped_weight_share_max"] == pytest.approx(
            expected.loc[fund, "max"], abs=1e-12)
    # Crypto funds hold nothing in a scored sector at any rebalance.
    for fund in expected.index[expected["max"] == 0.0]:
        assert indexed.loc[fund, "connection_class"] == link.CONNECTION_NONE


def test_the_real_exposure_history_is_dense_across_every_rebalance(shelf):
    history = link.fund_exposure_history(
        shelf["weights"], shelf["sector_map"], crypto_tickers=shelf["crypto"]
    )
    keys = history[["fund_name", "rebalance_date"]].drop_duplicates()
    assert len(keys) == link.EXPECTED_FUNDS * 36
    assert len(history) == len(keys) * link.EXPECTED_CATEGORIES
    assert not history.duplicated(["fund_name", "rebalance_date", "category"]).any()
    totals = history.groupby(["fund_name", "rebalance_date"])["weight"].sum()
    assert np.allclose(totals.to_numpy(), 1.0, atol=portfolios.WEIGHT_SUM_TOLERANCE)


# ---------------------------------------------------------------------------
# Historical market-mood states
# ---------------------------------------------------------------------------

MOOD_SECTORS = tuple(sorted(set(SECTORS.values())))


def mood_index_frame(values, sectors=MOOD_SECTORS, start="2020-01-01") -> pd.DataFrame:
    """A sector index whose cross-sector mean follows `values` exactly.

    Every sector carries the same value on a date, so the equal-weighted mean is
    that value and the arithmetic in the tests is checkable by hand. The lagged
    column holds the previous date's raw value, as the real artifact does.
    """
    dates = pd.bdate_range(start, periods=len(values) + 1)
    rows = []
    for position, date in enumerate(dates):
        raw = float(values[position]) if position < len(values) else float(values[-1])
        previous = np.nan if position == 0 else float(values[position - 1])
        for sector in sectors:
            rows.append({
                "date": date, "sector": sector,
                "raw_sentiment_index": raw, "lagged_sentiment_index": previous,
                "headline_count": 5, "tickers_with_news": 2,
                "total_tickers": 2, "coverage_rate": 1.0,
            })
    return pd.DataFrame(rows)


def ramp_mood(n=400, period=9.0):
    """A deterministic oscillating series that visits all three mood states.

    A pure random walk trends, so its expanding terciles chase it and almost
    every classified date reads `high`. An oscillation around a fixed level
    produces genuine lows, highs and middles to classify.
    """
    return 0.10 + 0.03 * np.sin(np.arange(n) / period)


def synthetic_mood(values=None, **kwargs):
    values = ramp_mood() if values is None else values
    return link.market_mood_states(
        mood_index_frame(values), expected_sectors=len(MOOD_SECTORS), **kwargs
    )


def test_mood_uses_only_the_lagged_index_and_a_full_window():
    values = ramp_mood(60)
    table = synthetic_mood(values, warmup=5)
    assert list(table.columns) == link.MOOD_COLUMNS
    # The first 19 dates have no complete 20-observation window at all.
    assert table["mood_20d"].isna().sum() == link.MOOD_WINDOW - 1
    first = table[table["mood_20d"].notna()].iloc[0]
    assert first["mood_20d"] == pytest.approx(float(np.mean(values[:link.MOOD_WINDOW])), abs=1e-12)
    # Built from the lagged column: the raw value on a date never enters its own mood.
    assert first["cross_sector_mean"] == pytest.approx(float(values[19]), abs=1e-12)


def test_exactly_the_warmup_count_of_mood_dates_are_excluded():
    table = synthetic_mood()
    scored = table[table["mood_20d"].notna()]
    assert int(scored["is_warmup"].sum()) == link.MOOD_WARMUP_OBSERVATIONS
    assert scored.loc[scored["is_warmup"], "mood_state"].isna().all()
    assert scored.loc[~scored["is_warmup"], "mood_state"].notna().all()


def test_the_first_classified_date_uses_exactly_the_warmup_observations():
    table = synthetic_mood()
    classified = table[~table["is_warmup"]]
    assert int(classified.iloc[0]["prior_mood_observations"]) == link.MOOD_WARMUP_OBSERVATIONS
    warm = table[table["mood_20d"].notna() & table["is_warmup"]]
    assert int(warm.iloc[-1]["prior_mood_observations"]) == link.MOOD_WARMUP_OBSERVATIONS - 1


def test_a_dates_own_mood_does_not_enter_its_own_thresholds():
    """Move the mood at t while leaving every earlier mood untouched.

    Perturbing the newest raw value moves `mood_20d` on the final dates only, so
    the expanding window that sets the last date's thresholds sees exactly the
    same history as before. If date t leaked into its own thresholds, they would
    move with it.
    """
    values = ramp_mood()
    base = synthetic_mood(values)
    moved = values.copy()
    moved[-1] += 5.0
    shifted = synthetic_mood(moved)

    target, row = base.iloc[-1], shifted.iloc[-1]
    assert target["date"] == row["date"]
    assert not target["is_warmup"]
    # The premise: mood changed at t, and at no earlier date.
    assert row["mood_20d"] != pytest.approx(target["mood_20d"], abs=1e-9)
    earlier = base["mood_20d"].iloc[:-1]
    pd.testing.assert_series_equal(earlier, shifted["mood_20d"].iloc[:-1])
    # The consequence: t's own thresholds are unmoved.
    assert row["lower_threshold"] == pytest.approx(target["lower_threshold"], abs=1e-12)
    assert row["upper_threshold"] == pytest.approx(target["upper_threshold"], abs=1e-12)
    assert int(row["prior_mood_observations"]) == int(target["prior_mood_observations"])


def test_future_observations_cannot_change_an_earlier_state():
    values = ramp_mood()
    base = synthetic_mood(values)
    cut = int(len(values) * 0.75)
    tampered = values.copy()
    tampered[cut:] += 10.0
    after = synthetic_mood(tampered)

    early = base[base["date"] < base["date"].iloc[cut]]
    early_after = after[after["date"] < after["date"].iloc[cut]]
    pd.testing.assert_series_equal(early["mood_state"], early_after["mood_state"])
    pd.testing.assert_series_equal(early["lower_threshold"], early_after["lower_threshold"])
    pd.testing.assert_series_equal(early["upper_threshold"], early_after["upper_threshold"])


def test_the_low_and_high_rules_are_strict_on_both_sides():
    classified = synthetic_mood().query("~is_warmup")
    low = classified[classified["mood_state"] == link.STATE_LOW]
    high = classified[classified["mood_state"] == link.STATE_HIGH]
    assert len(low) and len(high)
    assert (low["mood_20d"] < low["lower_threshold"]).all()
    assert (high["mood_20d"] > high["upper_threshold"]).all()


def test_equality_with_either_threshold_reads_as_normal():
    """A constant mood series puts every classified row exactly on both terciles.

    A wandering series never lands on a threshold, so testing the boundary needs
    a construction that guarantees equality rather than hoping for it.
    """
    constant = np.full(300, 0.12)
    table = synthetic_mood(constant)
    classified = table[~table["is_warmup"]]
    assert len(classified) > 0

    on_lower = classified["mood_20d"] == classified["lower_threshold"]
    on_upper = classified["mood_20d"] == classified["upper_threshold"]
    # The assertions the old test never reached: the equality sets are non-empty.
    assert int(on_lower.sum()) > 0, "no row sits exactly on the lower threshold"
    assert int(on_upper.sum()) > 0, "no row sits exactly on the upper threshold"
    assert (classified.loc[on_lower, "mood_state"] == link.STATE_NORMAL).all()
    assert (classified.loc[on_upper, "mood_state"] == link.STATE_NORMAL).all()
    assert set(classified["mood_state"]) == {link.STATE_NORMAL}


def test_a_value_just_off_a_threshold_leaves_the_normal_band():
    """One step either side of the boundary must classify, not stay normal."""
    values = np.full(300, 0.12)
    values[-1] = 0.12 + 0.5          # the last 20-day mean lifts above the tercile
    lifted = synthetic_mood(values)
    assert lifted.iloc[-1]["mood_20d"] > lifted.iloc[-1]["upper_threshold"]
    assert lifted.iloc[-1]["mood_state"] == link.STATE_HIGH

    values[-1] = 0.12 - 0.5
    dropped = synthetic_mood(values)
    assert dropped.iloc[-1]["mood_20d"] < dropped.iloc[-1]["lower_threshold"]
    assert dropped.iloc[-1]["mood_state"] == link.STATE_LOW


def test_only_the_three_declared_state_labels_are_used():
    table = synthetic_mood()
    assert set(table["mood_state"].dropna()) <= set(link.MOOD_STATES)
    assert set(link.MOOD_STATES) == {"low", "normal", "high"}


def test_mood_rejects_a_bad_sector_panel():
    frame = mood_index_frame(ramp_mood(40))
    duplicated = pd.concat([frame, frame.tail(len(MOOD_SECTORS))], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        link.market_mood_states(duplicated, expected_sectors=len(MOOD_SECTORS))

    gapped = frame.copy()
    middle = sorted(gapped["date"].unique())[5]
    gapped.loc[(gapped["date"] == middle) & (gapped["sector"] == MOOD_SECTORS[0]),
               "lagged_sentiment_index"] = np.nan
    with pytest.raises(ValueError, match="missing lagged sentiment"):
        link.market_mood_states(gapped, expected_sectors=len(MOOD_SECTORS))

    with pytest.raises(ValueError, match="covers 3 sector"):
        link.market_mood_states(frame, expected_sectors=10)


# ---------------------------------------------------------------------------
# The mood table is validated by reconstruction, not by trust
# ---------------------------------------------------------------------------

def tampered(mood: pd.DataFrame, **assignments) -> pd.DataFrame:
    """A copy of `mood` with a single cell (or column) replaced."""
    copy = mood.copy()
    for column, (position, value) in assignments.items():
        copy.loc[copy.index[position], column] = value
    return copy


def test_full_sample_thresholds_are_rejected():
    """The defect this validator exists for: hindsight thresholds look honest."""
    table = synthetic_mood()
    forged = table.copy()
    lower, upper = table["mood_20d"].quantile([link.MOOD_LOWER_QUANTILE,
                                               link.MOOD_UPPER_QUANTILE])
    live = ~forged["is_warmup"]
    forged.loc[live, "lower_threshold"] = lower
    forged.loc[live, "upper_threshold"] = upper
    with pytest.raises(ValueError, match="lower_threshold does not match"):
        link.validate_mood_table(forged)


def test_a_threshold_copied_from_a_future_date_is_rejected():
    table = synthetic_mood()
    live = table.index[~table["is_warmup"]]
    forged = table.copy()
    forged.loc[live[5], "upper_threshold"] = table.loc[live[-1], "upper_threshold"]
    with pytest.raises(ValueError, match="upper_threshold does not match"):
        link.validate_mood_table(forged)


def test_a_relabelled_state_is_rejected():
    table = synthetic_mood()
    for wrong, right in ((link.STATE_NORMAL, link.STATE_LOW),
                         (link.STATE_LOW, link.STATE_HIGH)):
        rows = table.index[table["mood_state"] == right]
        if not len(rows):                                       # pragma: no cover
            continue
        forged = tampered(table, mood_state=(int(rows[0]), wrong))
        with pytest.raises(ValueError, match="mood_state does not match"):
            link.validate_mood_table(forged)


def test_non_finite_values_are_rejected():
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    with pytest.raises(ValueError, match="cross_sector_mean is not finite"):
        link.validate_mood_table(tampered(table, cross_sector_mean=(live, np.inf)))
    with pytest.raises(ValueError, match="mood_20d is not finite"):
        link.validate_mood_table(tampered(table, mood_20d=(live, np.inf)))


def test_an_internal_mood_gap_is_rejected():
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    with pytest.raises(ValueError, match="internal gap"):
        link.validate_mood_table(tampered(table, mood_20d=(live, np.nan)))


def test_an_inconsistent_prior_observation_count_is_rejected():
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    with pytest.raises(ValueError, match="prior_mood_observations does not match"):
        link.validate_mood_table(tampered(table, prior_mood_observations=(live, 999)))


def counted_as(table: pd.DataFrame, position: int, value) -> pd.DataFrame:
    """Replace one prior-observation count, keeping the column able to hold it."""
    copy = table.copy()
    copy["prior_mood_observations"] = copy["prior_mood_observations"].astype(object)
    copy.loc[copy.index[position], "prior_mood_observations"] = value
    return copy


def test_an_exact_or_integer_valued_prior_count_is_accepted():
    """125 and 125.0 are the same count; only the fractional part is a problem."""
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    expected = int(table.loc[table.index[live], "prior_mood_observations"])
    for value in (expected, float(expected), np.float64(expected)):
        link.validate_mood_table(counted_as(table, live, value))


@pytest.mark.parametrize(("value", "message"), [
    (125.5, "not a whole number"),
    (0.5, "not a whole number"),
    (-1, "negative"),
    (np.nan, "not a number"),
    (np.inf, "not finite"),
    (-np.inf, "not finite"),
    ("many", "not a number"),
])
def test_a_prior_count_that_is_not_a_whole_non_negative_number_is_rejected(value, message):
    """Truncating to int first would let 125.5 pass as 125."""
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    if value == 125.5:
        # Line the fraction up with the real count so only the .5 is wrong.
        value = float(table.loc[table.index[live], "prior_mood_observations"]) + 0.5
    with pytest.raises(ValueError, match=f"prior_mood_observations is {message}"):
        link.validate_mood_table(counted_as(table, live, value))


def test_incorrect_or_non_boolean_warmup_flags_are_rejected():
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    with pytest.raises(ValueError, match="is_warmup does not match"):
        link.validate_mood_table(tampered(table, is_warmup=(live, True)))
    stringly = table.copy()
    stringly["is_warmup"] = stringly["is_warmup"].astype(str)
    with pytest.raises(ValueError, match="is_warmup must be boolean"):
        link.validate_mood_table(stringly)


def test_inverted_thresholds_are_rejected():
    table = synthetic_mood()
    live = int(table.index[~table["is_warmup"]][5])
    swapped = table.copy()
    swapped.loc[table.index[live], ["lower_threshold", "upper_threshold"]] = [
        table.loc[table.index[live], "upper_threshold"],
        table.loc[table.index[live], "lower_threshold"],
    ]
    with pytest.raises(ValueError, match="threshold does not match"):
        link.validate_mood_table(swapped)


def test_a_table_this_module_built_validates_unchanged():
    table = synthetic_mood()
    pd.testing.assert_frame_equal(link.validate_mood_table(table), table)


def test_alignment_runs_the_strengthened_validator_first():
    """Tampering is caught before any return is joined."""
    mood = synthetic_mood()
    returns = synthetic_returns(mood)
    forged = mood.copy()
    live = ~forged["is_warmup"]
    forged.loc[live, "lower_threshold"] = forged.loc[live, "mood_20d"].min()
    with pytest.raises(ValueError, match="lower_threshold does not match"):
        link.align_returns_to_mood(returns, forged)


# ---------------------------------------------------------------------------
# Aligning fund returns to mood
# ---------------------------------------------------------------------------

def synthetic_returns(mood: pd.DataFrame) -> pd.DataFrame:
    """One fund per family: two on the equity calendar, one on a 7-day calendar."""
    classified = mood[~mood["is_warmup"]]
    equity_dates = list(classified["date"])[:20]
    crypto_dates = pd.date_range(equity_dates[0], equity_dates[-1], freq="D")
    rows = []
    for fund, family, method, dates in (
        ("Equity Risk Parity", "Equity", "Risk Parity", equity_dates),
        ("Combined Equal Weight", "Combined", "Equal Weight", equity_dates),
        ("Crypto Equal Weight", "Crypto", "Equal Weight", crypto_dates),
    ):
        for position, date in enumerate(dates):
            rows.append({"fund_name": fund, "asset_family": family, "method": method,
                         "date": date, "daily_return": 0.001 * (position + 1)})
    return pd.DataFrame(rows)


def test_equity_and_combined_funds_read_their_own_trading_date():
    mood = synthetic_mood()
    aligned = link.align_returns_to_mood(synthetic_returns(mood), mood)
    equity = aligned[aligned["asset_family"].isin(link.EQUITY_CALENDAR_FAMILIES)]
    assert (equity["mood_source_date"] == equity["date"]).all()
    assert (equity["alignment_rule"] == link.ALIGNMENT_SAME_DATE).all()
    assert equity["mood_state"].notna().all()


def test_crypto_funds_read_the_most_recent_strictly_earlier_mood_date():
    mood = synthetic_mood()
    classified = list(mood.loc[~mood["is_warmup"], "date"])
    aligned = link.align_returns_to_mood(synthetic_returns(mood), mood)
    crypto = aligned[aligned["asset_family"] == "Crypto"]
    assert (crypto["alignment_rule"] == link.ALIGNMENT_PRIOR_DATE).all()
    matched = crypto.dropna(subset=["mood_source_date"])
    assert (matched["mood_source_date"] < matched["date"]).all()
    for _, row in matched.iterrows():
        earlier = [d for d in classified if d < row["date"]]
        assert row["mood_source_date"] == earlier[-1]
    # The fixture starts on the first classified date, which has nothing before
    # it: the aligner leaves that row unmatched rather than inventing a mood.
    unmatched = crypto[crypto["mood_source_date"].isna()]
    assert len(unmatched) == 1
    assert unmatched["date"].iloc[0] == classified[0]
    assert unmatched["mood_state"].isna().all()


def test_a_crypto_return_on_an_equity_trading_date_still_looks_back():
    mood = synthetic_mood()
    returns = synthetic_returns(mood)
    crypto = returns[returns["asset_family"] == "Crypto"]
    shared = set(crypto["date"]) & set(mood.loc[~mood["is_warmup"], "date"])
    assert shared, "the fixture must contain a crypto return on an equity trading date"
    aligned = link.align_returns_to_mood(returns, mood)
    overlap = aligned[(aligned["asset_family"] == "Crypto") & (aligned["date"].isin(shared))]
    assert len(overlap) == len(shared)
    matched = overlap.dropna(subset=["mood_source_date"])
    assert len(matched) == len(overlap) - 1        # the first classified date has no predecessor
    assert (matched["mood_source_date"] < matched["date"]).all()
    # Same-date is never used, even though the mood table holds that exact date.
    assert not (overlap["mood_source_date"] == overlap["date"]).any()


def test_alignment_preserves_every_row_and_every_return():
    mood = synthetic_mood()
    returns = synthetic_returns(mood)
    aligned = link.align_returns_to_mood(returns, mood)
    assert len(aligned) == len(returns)
    left = aligned.set_index(["fund_name", "date"])["daily_return"].sort_index()
    right = returns.set_index(["fund_name", "date"])["daily_return"].sort_index()
    assert (left.to_numpy() == right.to_numpy()).all()


def test_alignment_rejects_bad_return_frames():
    mood = synthetic_mood()
    returns = synthetic_returns(mood)
    with pytest.raises(ValueError, match="missing required column"):
        link.align_returns_to_mood(returns.drop(columns=["daily_return"]), mood)
    with pytest.raises(ValueError, match="duplicate"):
        link.align_returns_to_mood(
            pd.concat([returns, returns.head(1)], ignore_index=True), mood)
    broken = returns.copy()
    broken.loc[0, "daily_return"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        link.align_returns_to_mood(broken, mood)
    relabelled = returns.copy()
    relabelled.loc[relabelled["asset_family"] == "Crypto", "asset_family"] = "Commodities"
    with pytest.raises(ValueError, match="unknown asset family"):
        link.align_returns_to_mood(relabelled, mood)
    orphan = returns.copy()
    first_equity = orphan.index[orphan["fund_name"] == "Equity Risk Parity"][0]
    orphan.loc[first_equity, "date"] = pd.Timestamp("2035-01-02")
    with pytest.raises(ValueError, match="no mood observation"):
        link.align_returns_to_mood(orphan, mood)


def test_alignment_rejects_a_bad_mood_table():
    mood = synthetic_mood()
    returns = synthetic_returns(mood)
    with pytest.raises(ValueError, match="missing required column"):
        link.align_returns_to_mood(returns, mood.drop(columns=["mood_state"]))
    with pytest.raises(ValueError, match="repeats date"):
        link.align_returns_to_mood(returns, pd.concat([mood, mood.tail(1)], ignore_index=True))
    mislabelled = mood.copy()
    mislabelled.loc[~mislabelled["is_warmup"], "mood_state"] = "euphoric"
    with pytest.raises(ValueError, match="unknown state label"):
        link.align_returns_to_mood(returns, mislabelled)


# ---------------------------------------------------------------------------
# The saved mood series and alignment, read-only
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_mood(shelf):
    index_path = RESULTS / "data" / "sector_sentiment_index.csv"
    return link.market_mood_states(pd.read_csv(index_path, parse_dates=["date"]))


@pytest.fixture(scope="module")
def real_returns():
    path = RESULTS / "data" / "fund_returns.csv"
    if not path.exists():                                       # pragma: no cover
        pytest.skip("fund_returns.csv not built yet - run scripts/run_part_b.py")
    return pd.read_csv(path, parse_dates=["date"])


@pytest.fixture(scope="module")
def real_aligned(real_returns, real_mood):
    return link.align_returns_to_mood(real_returns, real_mood)


def test_the_real_mood_series_spans_the_expected_dates(real_mood):
    scored = real_mood[real_mood["mood_20d"].notna()]
    assert scored["date"].min() == pd.Timestamp("2020-01-31")
    assert real_mood["date"].max() == pd.Timestamp("2023-12-29")
    assert scored["date"].max() == pd.Timestamp("2023-12-29")


def test_the_real_warmup_is_one_hundred_and_twenty_mood_dates(real_mood):
    scored = real_mood[real_mood["mood_20d"].notna()]
    assert int(scored["is_warmup"].sum()) == link.MOOD_WARMUP_OBSERVATIONS == 120
    classified = real_mood[~real_mood["is_warmup"]]
    assert classified["date"].min() == pd.Timestamp("2020-07-23")
    assert int(classified.iloc[0]["prior_mood_observations"]) == 120


def test_all_three_real_states_occur(real_mood):
    observed = real_mood["mood_state"].dropna()
    assert set(observed) == set(link.MOOD_STATES)
    assert (observed.value_counts() > 0).all()


def test_the_real_alignment_preserves_every_saved_return_row(real_aligned, real_returns):
    assert len(real_aligned) == len(real_returns) == 11157
    assert real_aligned["fund_name"].nunique() == link.EXPECTED_FUNDS
    left = real_aligned.set_index(["fund_name", "date"])["daily_return"].sort_index()
    right = real_returns.set_index(["fund_name", "date"])["daily_return"].sort_index()
    assert left.index.equals(right.index)
    assert (left.to_numpy() == right.to_numpy()).all()


def test_no_live_real_return_row_falls_inside_the_warmup(real_aligned):
    assert int(real_aligned["mood_state"].isna().sum()) == 0
    assert set(real_aligned["mood_state"]) == set(link.MOOD_STATES)


def test_real_equity_and_combined_rows_use_the_same_date(real_aligned):
    equity = real_aligned[real_aligned["asset_family"].isin(link.EQUITY_CALENDAR_FAMILIES)]
    assert len(equity) == 6777
    assert (equity["mood_source_date"] == equity["date"]).all()
    assert (equity["alignment_rule"] == link.ALIGNMENT_SAME_DATE).all()


def test_real_crypto_rows_use_a_strictly_earlier_date(real_aligned):
    crypto = real_aligned[real_aligned["asset_family"] == link.CRYPTO_FAMILY]
    assert len(crypto) == 4380
    assert (crypto["mood_source_date"] < crypto["date"]).all()
    assert (crypto["alignment_rule"] == link.ALIGNMENT_PRIOR_DATE).all()
    gap = (crypto["date"] - crypto["mood_source_date"]).dt.days
    assert gap.min() >= 1


# ---------------------------------------------------------------------------
# Descriptive summaries by mood period
# ---------------------------------------------------------------------------

def summary_frame(states, returns, *, fund="Equity Risk Parity", family="Equity",
                  method="Risk Parity", dates=None) -> pd.DataFrame:
    """A hand-built aligned frame: one row per date, with the state given."""
    dates = pd.bdate_range("2021-01-04", periods=len(states)) if dates is None else dates
    return pd.DataFrame({
        "fund_name": fund, "asset_family": family, "method": method,
        "date": pd.DatetimeIndex(dates), "daily_return": [float(r) for r in returns],
        "mood_state": list(states),
    })


def all_states(n_each=4, **kwargs) -> pd.DataFrame:
    states = [link.STATE_LOW] * n_each + [link.STATE_NORMAL] * n_each + [link.STATE_HIGH] * n_each
    returns = [0.01, -0.02, 0.03, 0.00] * 3
    return summary_frame(states, returns[:len(states)], **kwargs)


def test_the_summary_reproduces_hand_computed_statistics():
    returns = [0.01, -0.02, 0.03, 0.00,      # low
               0.02, 0.02, -0.01, 0.01,      # normal
               0.00, 0.00, 0.05, -0.05]      # high
    frame = all_states()
    frame["daily_return"] = returns
    full = link.summarise_mood_periods(frame)
    assert list(full.columns) == link.MOOD_SUMMARY_COLUMNS
    summary = full.set_index("mood_state")

    low = np.array(returns[:4])
    row = summary.loc[link.STATE_LOW]
    assert row["n_days"] == 4
    assert row["median_daily_return"] == pytest.approx(float(np.median(low)), abs=1e-15)
    assert row["mean_daily_return"] == pytest.approx(float(low.mean()), abs=1e-15)
    assert row["annualised_mean_return"] == pytest.approx(float(low.mean()) * 252, abs=1e-15)
    assert row["volatility"] == pytest.approx(float(low.std(ddof=1)) * np.sqrt(252), abs=1e-15)
    assert row["share_positive_days"] == pytest.approx(2 / 4, abs=1e-15)
    assert row["periods_per_year"] == 252
    assert row["first_date"] == frame["date"].iloc[0]
    assert row["last_date"] == frame["date"].iloc[3]


def test_the_median_stays_daily_and_is_never_annualised():
    frame = all_states()
    frame["daily_return"] = [0.10, 0.10, 0.10, 0.10] + [0.01] * 8
    summary = link.summarise_mood_periods(frame).set_index("mood_state")
    assert summary.loc[link.STATE_LOW, "median_daily_return"] == pytest.approx(0.10, abs=1e-15)
    # Not the annualised figure, which is 25.2 on the same rows.
    assert summary.loc[link.STATE_LOW, "annualised_mean_return"] == pytest.approx(25.2, abs=1e-12)


def test_sample_volatility_uses_ddof_one_and_the_family_calendar():
    values = [0.01, -0.02, 0.03, 0.00]
    equity = all_states()
    equity["daily_return"] = values * 3
    crypto = all_states(fund="Crypto Equal Weight", family="Crypto", method="Equal Weight")
    crypto["daily_return"] = values * 3

    equity_row = link.summarise_mood_periods(equity).iloc[0]
    crypto_row = link.summarise_mood_periods(crypto).iloc[0]
    sample = float(np.std(values, ddof=1))
    assert equity_row["volatility"] == pytest.approx(sample * np.sqrt(252), abs=1e-15)
    assert crypto_row["volatility"] == pytest.approx(sample * np.sqrt(365), abs=1e-15)
    assert equity_row["periods_per_year"] == 252
    assert crypto_row["periods_per_year"] == 365
    # A population standard deviation would be a different, smaller number.
    assert equity_row["volatility"] != pytest.approx(
        float(np.std(values, ddof=0)) * np.sqrt(252), abs=1e-9)


def test_the_positive_share_counts_strictly_positive_days():
    frame = all_states()
    frame["daily_return"] = [0.01, 0.0, -0.01, 0.0] + [0.01] * 8
    summary = link.summarise_mood_periods(frame).set_index("mood_state")
    # One strictly positive day out of four: zeros do not count.
    assert summary.loc[link.STATE_LOW, "share_positive_days"] == pytest.approx(0.25, abs=1e-15)
    assert summary.loc[link.STATE_HIGH, "share_positive_days"] == pytest.approx(1.0, abs=1e-15)


def test_episodes_count_runs_not_days():
    states = ([link.STATE_LOW] * 3 + [link.STATE_HIGH] * 2 + [link.STATE_LOW] * 2
              + [link.STATE_NORMAL] * 2 + [link.STATE_HIGH] * 3)
    frame = summary_frame(states, [0.01] * len(states))
    summary = link.summarise_mood_periods(frame).set_index("mood_state")
    assert summary.loc[link.STATE_LOW, "n_episodes"] == 2
    assert summary.loc[link.STATE_HIGH, "n_episodes"] == 2
    assert summary.loc[link.STATE_NORMAL, "n_episodes"] == 1
    assert summary.loc[link.STATE_LOW, "n_days"] == 5
    assert summary["n_episodes"].sum() == 5


def test_a_weekend_gap_inside_one_state_is_not_a_new_episode():
    """Business days already skip weekends; the run must survive the gap."""
    dates = pd.to_datetime(["2021-01-07", "2021-01-08", "2021-01-11", "2021-01-12",
                            "2021-01-13", "2021-01-14", "2021-01-15", "2021-01-18"])
    states = [link.STATE_HIGH] * 4 + [link.STATE_LOW] * 2 + [link.STATE_NORMAL] * 2
    frame = summary_frame(states, [0.01] * len(states), dates=dates)
    summary = link.summarise_mood_periods(frame).set_index("mood_state")
    assert (frame["date"].diff().dt.days > 1).any(), "the fixture must contain a weekend gap"
    assert summary.loc[link.STATE_HIGH, "n_episodes"] == 1
    assert summary.loc[link.STATE_HIGH, "n_days"] == 4


def test_year_composition_is_deterministic_sorted_json_that_sums_to_n_days():
    dates = pd.to_datetime([
        "2021-12-30", "2021-12-31", "2022-01-03", "2022-01-04", "2022-01-05", "2023-01-03",
        "2023-01-04", "2023-01-05", "2023-01-06", "2023-01-09", "2023-01-10", "2023-01-11",
    ])
    states = [link.STATE_LOW] * 6 + [link.STATE_NORMAL] * 3 + [link.STATE_HIGH] * 3
    frame = summary_frame(states, [0.01] * 12, dates=dates)
    summary = link.summarise_mood_periods(frame).set_index("mood_state")
    composition = summary.loc[link.STATE_LOW, "year_composition"]
    assert composition == '{"2021":2,"2022":3,"2023":1}'
    assert list(json.loads(composition)) == sorted(json.loads(composition))
    assert sum(json.loads(composition).values()) == summary.loc[link.STATE_LOW, "n_days"]
    # Deterministic: the same input yields a byte-identical frame.
    pd.testing.assert_frame_equal(
        link.summarise_mood_periods(frame), link.summarise_mood_periods(frame.copy()))


def test_the_summary_does_not_depend_on_input_row_order():
    frame = all_states()
    frame["daily_return"] = [0.01, -0.02, 0.03, 0.00] * 3
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        link.summarise_mood_periods(frame), link.summarise_mood_periods(shuffled))


def test_the_summary_never_mutates_its_input():
    frame = all_states()
    before = frame.copy(deep=True)
    link.summarise_mood_periods(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_the_summary_rejects_a_broken_aligned_frame():
    frame = all_states()
    with pytest.raises(ValueError, match="missing required column"):
        link.summarise_mood_periods(frame.drop(columns=["mood_state"]))
    with pytest.raises(ValueError, match="duplicate"):
        link.summarise_mood_periods(pd.concat([frame, frame.head(1)], ignore_index=True))

    missing_return = frame.copy()
    missing_return.loc[0, "daily_return"] = np.nan
    with pytest.raises(ValueError, match="missing or not finite"):
        link.summarise_mood_periods(missing_return)
    infinite = frame.copy()
    infinite.loc[0, "daily_return"] = np.inf
    with pytest.raises(ValueError, match="missing or not finite"):
        link.summarise_mood_periods(infinite)

    unstated = frame.copy()
    unstated.loc[0, "mood_state"] = None
    with pytest.raises(ValueError, match="mood_state is missing"):
        link.summarise_mood_periods(unstated)
    unknown = frame.copy()
    unknown.loc[0, "mood_state"] = "euphoric"
    with pytest.raises(ValueError, match="unknown mood state"):
        link.summarise_mood_periods(unknown)

    family = frame.copy()
    family["asset_family"] = "Commodities"
    with pytest.raises(ValueError, match="unknown asset family"):
        link.summarise_mood_periods(family)
    drifting = frame.copy()
    drifting.loc[0, "method"] = "Something Else"
    with pytest.raises(ValueError, match="one asset_family and method"):
        link.summarise_mood_periods(drifting)


def test_a_fund_missing_a_state_is_rejected():
    frame = all_states()
    without_high = frame[frame["mood_state"] != link.STATE_HIGH]
    with pytest.raises(ValueError, match="rather than all 3 mood states"):
        link.summarise_mood_periods(without_high)


def test_a_state_with_one_observation_cannot_be_summarised():
    states = [link.STATE_LOW] * 4 + [link.STATE_NORMAL] * 4 + [link.STATE_HIGH]
    frame = summary_frame(states, [0.01] * len(states))
    with pytest.raises(ValueError, match="at least 2 are needed"):
        link.summarise_mood_periods(frame)


def object_column(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Widen one column so a test can place a non-string or unparseable value."""
    copy = frame.copy()
    copy[column] = copy[column].astype(object)
    return copy


def test_the_summary_rejects_an_empty_frame():
    with pytest.raises(ValueError, match="empty; there is nothing to summarise"):
        link.summarise_mood_periods(all_states().iloc[0:0])


@pytest.mark.parametrize("column", list(link.SUMMARY_IDENTITY_COLUMNS))
def test_a_missing_identity_label_is_named_not_grouped_on(column):
    """A blank label used to surface as a group-size error or a KeyError."""
    one_missing = object_column(all_states(), column)
    one_missing.loc[0, column] = None
    with pytest.raises(ValueError, match=f"{column} is missing at row 0"):
        link.summarise_mood_periods(one_missing)

    all_missing = object_column(all_states(), column)
    all_missing[column] = None
    with pytest.raises(ValueError, match=f"{column} is missing at row 0"):
        link.summarise_mood_periods(all_missing)


@pytest.mark.parametrize("column", list(link.SUMMARY_IDENTITY_COLUMNS))
@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_a_blank_identity_label_is_rejected(column, blank):
    frame = object_column(all_states(), column)
    frame.loc[0, column] = blank
    with pytest.raises(ValueError, match=f"{column} is empty or whitespace-only at row 0"):
        link.summarise_mood_periods(frame)


@pytest.mark.parametrize("column", list(link.SUMMARY_IDENTITY_COLUMNS))
def test_a_non_string_identity_label_is_rejected(column):
    frame = object_column(all_states(), column)
    frame.loc[0, column] = 7
    with pytest.raises(ValueError, match=f"{column} must be a string"):
        link.summarise_mood_periods(frame)


def test_a_missing_or_unparseable_date_is_named():
    """Both used to escape validation: one as an AssertionError, one as a TypeError."""
    missing = object_column(all_states(), "date")
    missing.loc[0, "date"] = pd.NaT
    with pytest.raises(ValueError, match="date is missing or cannot be parsed at row 0"):
        link.summarise_mood_periods(missing)

    unparseable = object_column(all_states(), "date")
    unparseable.loc[0, "date"] = "not-a-date"
    with pytest.raises(ValueError, match="date is missing or cannot be parsed at row 0"):
        link.summarise_mood_periods(unparseable)


def test_valid_timestamps_and_valid_date_strings_both_pass():
    frame = all_states()
    stamped = link.summarise_mood_periods(frame)
    as_strings = object_column(frame, "date")
    as_strings["date"] = [str(pd.Timestamp(d).date()) for d in frame["date"]]
    pd.testing.assert_frame_equal(link.summarise_mood_periods(as_strings), stamped)


def test_no_malformed_input_leaks_a_non_value_error():
    """Every documented failure is a ValueError, never an internal error type."""
    cases = []
    for column in link.SUMMARY_IDENTITY_COLUMNS:
        blank = object_column(all_states(), column)
        blank[column] = None
        cases.append(blank)
    bad_date = object_column(all_states(), "date")
    bad_date.loc[0, "date"] = "not-a-date"
    cases.extend([bad_date, all_states().iloc[0:0]])
    for case in cases:
        with pytest.raises(ValueError):
            link.summarise_mood_periods(case)


# --- the real 13-fund summary, read-only ------------------------------------

@pytest.fixture(scope="module")
def real_summary(real_aligned):
    return link.summarise_mood_periods(real_aligned)


def test_the_real_summary_is_thirteen_funds_by_three_states(real_summary):
    assert len(real_summary) == 39
    assert real_summary["fund_name"].nunique() == link.EXPECTED_FUNDS == 13
    assert not real_summary.duplicated(["fund_name", "mood_state"]).any()
    assert set(real_summary["mood_state"]) == set(link.MOOD_STATES)
    assert list(real_summary.columns) == link.MOOD_SUMMARY_COLUMNS


def test_the_real_summary_reconciles_to_the_aligned_rows(real_summary, real_aligned):
    per_fund = real_summary.groupby("fund_name")["n_days"].sum().sort_index()
    observed = real_aligned.groupby("fund_name").size().sort_index()
    assert per_fund.equals(observed)
    assert int(real_summary["n_days"].sum()) == len(real_aligned) == 11157
    for _, row in real_summary.iterrows():
        assert sum(json.loads(row["year_composition"]).values()) == row["n_days"]


def test_the_real_summary_annualises_on_each_family_calendar(real_summary, real_aligned):
    families = real_aligned[["fund_name", "asset_family"]].drop_duplicates()
    merged = real_summary.merge(families, on="fund_name")
    equity_calendar = merged["asset_family"].isin(link.EQUITY_CALENDAR_FAMILIES)
    assert (merged.loc[equity_calendar, "periods_per_year"] == 252).all()
    assert (merged.loc[~equity_calendar, "periods_per_year"] == 365).all()
    scaled = merged["mean_daily_return"] * merged["periods_per_year"]
    assert np.allclose(scaled.to_numpy(), merged["annualised_mean_return"].to_numpy(), atol=1e-15)


def test_the_real_summary_is_ordered_and_finite(real_summary):
    for _, group in real_summary.groupby("fund_name", sort=False):
        assert list(group["mood_state"]) == list(link.MOOD_STATES)
    assert list(real_summary["fund_name"]) == sorted(real_summary["fund_name"])
    numeric = ["median_daily_return", "mean_daily_return", "annualised_mean_return",
               "volatility", "share_positive_days"]
    assert np.isfinite(real_summary[numeric].to_numpy(dtype=float)).all()
    assert (real_summary["n_days"] > 0).all()
    assert (real_summary["n_episodes"] > 0).all()
    assert (real_summary["first_date"] <= real_summary["last_date"]).all()


def test_the_real_summary_leaves_the_aligned_returns_untouched(real_aligned):
    before = real_aligned.copy(deep=True)
    link.summarise_mood_periods(real_aligned)
    pd.testing.assert_frame_equal(real_aligned, before)


# ---------------------------------------------------------------------------
# Newey-West HAC contrast between high and low mood periods
# ---------------------------------------------------------------------------

def contrast_frame(seed=3, n_each=40, **kwargs) -> pd.DataFrame:
    """A deterministic aligned frame with all three states in runs."""
    rng = np.random.default_rng(seed)
    states = ([link.STATE_LOW] * n_each + [link.STATE_NORMAL] * n_each
              + [link.STATE_HIGH] * n_each) * 2
    returns = rng.normal(0.0004, 0.01, len(states))
    return summary_frame(states, returns, **kwargs)


def test_the_contrast_reproduces_a_hand_computed_mean_difference():
    states = [link.STATE_LOW] * 3 + [link.STATE_NORMAL] * 3 + [link.STATE_HIGH] * 3
    returns = [0.01, 0.02, 0.03, 0.00, 0.01, -0.01, 0.05, 0.04, 0.06]
    frame = summary_frame(states, returns)
    row = link.newey_west_mood_contrasts(frame).iloc[0]
    expected = np.mean(returns[6:]) - np.mean(returns[:3])
    assert row["high_minus_low_daily"] == pytest.approx(expected, abs=1e-15)
    assert row["high_minus_low_daily"] == pytest.approx(0.05 - 0.02, abs=1e-15)
    assert row["n_low"] == 3 and row["n_normal"] == 3 and row["n_high"] == 3
    assert row["n_days"] == 9


def test_the_regression_contrast_equals_the_difference_in_state_means():
    frame = contrast_frame()
    contrast = link.newey_west_mood_contrasts(frame).iloc[0]
    summary = link.summarise_mood_periods(frame).set_index("mood_state")
    difference = (summary.loc[link.STATE_HIGH, "mean_daily_return"]
                  - summary.loc[link.STATE_LOW, "mean_daily_return"])
    assert contrast["high_minus_low_daily"] == pytest.approx(difference, abs=1e-15)


def test_normal_is_the_omitted_reference_state():
    """Each coefficient is a gap from `normal`, so the constant is its mean."""
    frame = contrast_frame()
    returns = frame["daily_return"].to_numpy(dtype=float)
    state = frame["mood_state"].to_numpy()
    design = np.column_stack([np.ones(len(returns)),
                              (state == link.STATE_HIGH).astype(float),
                              (state == link.STATE_LOW).astype(float)])
    params = sm.OLS(returns, design).fit().params
    assert link.REFERENCE_STATE == link.STATE_NORMAL
    assert params[0] == pytest.approx(returns[state == link.STATE_NORMAL].mean(), abs=1e-15)
    assert params[1] == pytest.approx(
        returns[state == link.STATE_HIGH].mean() - params[0], abs=1e-15)
    assert params[2] == pytest.approx(
        returns[state == link.STATE_LOW].mean() - params[0], abs=1e-15)
    assert tuple(link.CONTRAST_VECTOR) == (0.0, 1.0, -1.0)


def test_the_hac_standard_error_matches_an_independent_statsmodels_fit():
    frame = contrast_frame()
    row = link.newey_west_mood_contrasts(frame).iloc[0]

    ordered = frame.sort_values("date")
    returns = ordered["daily_return"].to_numpy(dtype=float)
    state = ordered["mood_state"].to_numpy()
    design = np.column_stack([np.ones(len(returns)),
                              (state == link.STATE_HIGH).astype(float),
                              (state == link.STATE_LOW).astype(float)])
    lag = link.newey_west_lag(len(returns))
    fitted = sm.OLS(returns, design).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lag, "kernel": "bartlett", "use_correction": True},
    )
    contrast = np.array([0.0, 1.0, -1.0])
    expected_se = float(np.sqrt(contrast @ np.asarray(fitted.cov_params()) @ contrast))
    assert row["newey_west_se_daily"] == pytest.approx(expected_se, abs=1e-15)
    assert row["newey_west_lag"] == lag


def test_the_small_sample_correction_is_enabled():
    """`use_correction=True` gives a different, larger variance than without."""
    frame = contrast_frame()
    ordered = frame.sort_values("date")
    returns = ordered["daily_return"].to_numpy(dtype=float)
    state = ordered["mood_state"].to_numpy()
    design = np.column_stack([np.ones(len(returns)),
                              (state == link.STATE_HIGH).astype(float),
                              (state == link.STATE_LOW).astype(float)])
    lag = link.newey_west_lag(len(returns))
    contrast = np.array([0.0, 1.0, -1.0])

    def contrast_se(use_correction):
        fitted = sm.OLS(returns, design).fit(
            cov_type="HAC", cov_kwds={"maxlags": lag, "kernel": "bartlett",
                                      "use_correction": use_correction})
        return float(np.sqrt(contrast @ np.asarray(fitted.cov_params()) @ contrast))

    assert link.HAC_USE_CORRECTION is True
    row = link.newey_west_mood_contrasts(frame).iloc[0]
    assert row["newey_west_se_daily"] == pytest.approx(contrast_se(True), abs=1e-15)
    assert contrast_se(True) > contrast_se(False)


@pytest.mark.parametrize(("n", "expected"), [
    (2, 1), (10, 2), (100, 4), (250, 4), (753, 6), (1095, 6), (5000, 9),
])
def test_the_declared_lag_rule_is_deterministic(n, expected):
    assert link.newey_west_lag(n) == expected
    assert link.newey_west_lag(n) == min(int(np.floor(4 * (n / 100) ** (2 / 9))), n - 1)
    assert "floor(4 * (n / 100) ** (2 / 9))" in link.HAC_LAG_RULE


def test_the_lag_never_reaches_past_the_sample():
    """The `n - 1` bound is defensive: the formula stays under it at every size."""
    for n in range(2, 40):
        lag = link.newey_west_lag(n)
        assert 0 <= lag <= n - 1
    assert link.newey_west_lag(2) == 1
    with pytest.raises(ValueError, match="at least 2 observations"):
        link.newey_west_lag(1)


@pytest.mark.parametrize(("family", "periods"), [
    ("Equity", 252), ("Combined", 252), ("Crypto", 365),
])
def test_the_contrast_annualises_on_the_family_calendar(family, periods):
    fund = f"{family} Equal Weight"
    frame = contrast_frame(fund=fund, family=family, method="Equal Weight")
    row = link.newey_west_mood_contrasts(frame).iloc[0]
    assert row["periods_per_year"] == periods
    assert row["high_minus_low_annualised"] == pytest.approx(
        row["high_minus_low_daily"] * periods, abs=1e-15)
    assert row["newey_west_se"] == pytest.approx(
        row["newey_west_se_daily"] * periods, abs=1e-15)


def test_the_contrast_is_row_order_independent_and_does_not_mutate():
    frame = contrast_frame()
    before = frame.copy(deep=True)
    ordered = link.newey_west_mood_contrasts(frame)
    shuffled = link.newey_west_mood_contrasts(
        frame.sample(frac=1.0, random_state=17).reset_index(drop=True))
    pd.testing.assert_frame_equal(ordered, shuffled)
    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(ordered, link.newey_west_mood_contrasts(frame))


def test_a_rank_deficient_design_is_rejected():
    """Two identical indicator columns cannot identify separate coefficients."""
    returns = np.linspace(-0.01, 0.01, 30)
    indicator = np.repeat([0.0, 1.0], 15)
    design = np.column_stack([np.ones(30), indicator, indicator])
    with pytest.raises(ValueError, match="rank deficient"):
        link._hac_contrast(returns, design, lag=2)


def test_a_non_finite_covariance_is_rejected(monkeypatch):
    frame = contrast_frame()

    class _Fitted:
        params = np.array([0.0, 0.001, -0.001])

        def cov_params(self):
            return np.full((3, 3), np.inf)

    class _Model:
        def __init__(self, *_args, **_kwargs):
            pass

        def fit(self, *_args, **_kwargs):
            return _Fitted()

    module = link._load_statsmodels()
    monkeypatch.setattr(module, "OLS", _Model)
    with pytest.raises(ValueError, match="covariance matrix is not finite"):
        link.newey_west_mood_contrasts(frame)


def test_a_negative_contrast_variance_is_rejected(monkeypatch):
    frame = contrast_frame()

    class _Fitted:
        params = np.array([0.0, 0.001, -0.001])

        def cov_params(self):
            return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 9.0], [0.0, 9.0, 1.0]])

    class _Model:
        def __init__(self, *_args, **_kwargs):
            pass

        def fit(self, *_args, **_kwargs):
            return _Fitted()

    module = link._load_statsmodels()
    monkeypatch.setattr(module, "OLS", _Model)
    with pytest.raises(ValueError, match="contrast variance"):
        link.newey_west_mood_contrasts(frame)


def test_a_fund_missing_a_state_never_reaches_the_regression():
    frame = contrast_frame()
    without_low = frame[frame["mood_state"] != link.STATE_LOW]
    with pytest.raises(ValueError, match="rather than all 3 mood states"):
        link.newey_west_mood_contrasts(without_low)


def test_the_contrast_table_carries_no_significance_or_bootstrap_fields():
    frame = contrast_frame()
    contrasts = link.newey_west_mood_contrasts(frame)
    assert list(contrasts.columns) == link.CONTRAST_COLUMNS
    banned = ("p_value", "pvalue", "t_stat", "tstat", "significant", "stars",
              "bootstrap", "ci_low", "ci_high", "confidence", "rank")
    for column in contrasts.columns:
        assert not any(token in column.lower() for token in banned), column
    assert (contrasts["analysis_status"] == link.CONTRAST_ANALYSIS_STATUS).all()
    assert contrasts["analysis_status"].iloc[0] == (
        "exploratory description, not a test of predictive power")


def one_per_state_frame() -> pd.DataFrame:
    return summary_frame([link.STATE_LOW, link.STATE_NORMAL, link.STATE_HIGH],
                         [0.01, 0.02, 0.03])


def thin_state_frame(thin_state: str) -> pd.DataFrame:
    """All three states present, but `thin_state` holds a single observation."""
    states = ([link.STATE_LOW] * 4 + [link.STATE_NORMAL] * 4 + [link.STATE_HIGH] * 4)
    keep = [i for i, state in enumerate(states)
            if state != thin_state or i == states.index(thin_state)]
    return summary_frame(states, [0.01, -0.02, 0.03, 0.0] * 3).iloc[keep].reset_index(drop=True)


def test_one_observation_in_each_state_is_rejected_before_the_estimator():
    """Three rows and three regressors used to divide by zero inside statsmodels."""
    with pytest.raises(ValueError, match=r"1 observation\(s\) in the 'low' state"):
        link.newey_west_mood_contrasts(one_per_state_frame())


@pytest.mark.parametrize("state", [link.STATE_LOW, link.STATE_NORMAL, link.STATE_HIGH])
def test_a_single_observation_in_any_state_names_that_state(state):
    frame = thin_state_frame(state)
    assert int((frame["mood_state"] == state).sum()) == 1
    with pytest.raises(ValueError, match=(
        rf"1 observation\(s\) in the '{state}' state; at least "
        rf"{link.MINIMUM_OBSERVATIONS_PER_STATE} are required in each")):
        link.newey_west_mood_contrasts(frame)


def test_two_observations_per_state_are_enough():
    states = [link.STATE_LOW] * 2 + [link.STATE_NORMAL] * 2 + [link.STATE_HIGH] * 2
    frame = summary_frame(states, [0.01, 0.02, 0.00, -0.01, 0.03, 0.04])
    row = link.newey_west_mood_contrasts(frame).iloc[0]
    assert row["n_low"] == row["n_normal"] == row["n_high"] == 2
    assert row["high_minus_low_daily"] == pytest.approx(0.035 - 0.015, abs=1e-15)
    assert np.isfinite(row["newey_west_se_daily"]) and row["newey_west_se_daily"] > 0


def test_the_contrast_helper_rejects_degenerate_shapes():
    with pytest.raises(ValueError, match="needs more observations than regressors"):
        link._hac_contrast(np.zeros(3), np.eye(3), lag=1)
    with pytest.raises(ValueError, match="disagree on length"):
        link._hac_contrast(np.zeros(5), np.ones((4, 3)), lag=1)
    with pytest.raises(ValueError, match="must be 2-dimensional"):
        link._hac_contrast(np.zeros(4), np.ones(4), lag=1)
    assert link.N_MOOD_REGRESSORS == 3


def test_a_zero_contrast_variance_is_rejected(monkeypatch):
    """A zero variance is unusable, not a standard error of zero."""
    frame = contrast_frame()

    class _Fitted:
        params = np.array([0.0, 0.001, -0.001])

        def cov_params(self):
            return np.zeros((3, 3))

    class _Model:
        def __init__(self, *_args, **_kwargs):
            pass

        def fit(self, *_args, **_kwargs):
            return _Fitted()

    monkeypatch.setattr(link._load_statsmodels(), "OLS", _Model)
    with pytest.raises(ValueError, match="strictly positive"):
        link.newey_west_mood_contrasts(frame)


def test_no_small_sample_case_leaks_an_internal_exception():
    cases = [one_per_state_frame(),
             thin_state_frame(link.STATE_LOW),
             thin_state_frame(link.STATE_NORMAL),
             thin_state_frame(link.STATE_HIGH)]
    for case in cases:
        with pytest.raises(ValueError):
            link.newey_west_mood_contrasts(case)
        # Explicitly not the internal failures these used to produce.
        for leaked in (ZeroDivisionError, KeyError, TypeError, AssertionError):
            try:
                link.newey_west_mood_contrasts(case)
            except ValueError:
                pass
            except leaked as error:                             # pragma: no cover
                pytest.fail(f"leaked {type(error).__name__}: {error}")


def test_statsmodels_is_a_declared_development_dependency():
    """The HAC study needs it at build time; the deployed app must not."""
    root = RESULTS.parent
    development = (root / "requirements-dev.txt").read_text(encoding="utf-8")
    deployment = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "statsmodels>=0.14,<0.15" in development
    assert "statsmodels" not in deployment
    assert sm.OLS is not None          # imported at module scope, never skipped


# --- the real 13-fund contrast table, read-only -----------------------------

@pytest.fixture(scope="module")
def real_contrasts(real_aligned):
    return link.newey_west_mood_contrasts(real_aligned)


def test_the_real_contrast_table_is_one_row_per_fund(real_contrasts):
    assert len(real_contrasts) == link.EXPECTED_FUNDS == 13
    assert real_contrasts["fund_name"].is_unique
    assert list(real_contrasts["fund_name"]) == sorted(real_contrasts["fund_name"])
    assert list(real_contrasts.columns) == link.CONTRAST_COLUMNS


def test_every_real_fund_uses_the_same_declared_lag(real_contrasts):
    assert set(real_contrasts["newey_west_lag"]) == {6}
    for _, row in real_contrasts.iterrows():
        assert row["newey_west_lag"] == link.newey_west_lag(int(row["n_days"]))


def test_the_real_contrast_counts_reconcile_to_the_summary(real_contrasts, real_summary,
                                                           real_aligned):
    counted = real_contrasts.set_index("fund_name")
    observed = real_aligned.groupby("fund_name").size()
    for fund, row in counted.iterrows():
        assert row["n_days"] == observed[fund]
        assert row["n_low"] + row["n_normal"] + row["n_high"] == row["n_days"]
        for state, column in ((link.STATE_LOW, "n_low"), (link.STATE_NORMAL, "n_normal"),
                              (link.STATE_HIGH, "n_high")):
            days = real_summary[(real_summary["fund_name"] == fund)
                                & (real_summary["mood_state"] == state)]["n_days"].iloc[0]
            assert row[column] == days


def test_the_real_contrast_matches_the_summary_state_means(real_contrasts, real_summary):
    summary = real_summary.set_index(["fund_name", "mood_state"])
    for _, row in real_contrasts.iterrows():
        fund = row["fund_name"]
        difference = (summary.loc[(fund, link.STATE_HIGH), "mean_daily_return"]
                      - summary.loc[(fund, link.STATE_LOW), "mean_daily_return"])
        assert row["high_minus_low_daily"] == pytest.approx(difference, abs=1e-15)
        assert row["high_minus_low_annualised"] == pytest.approx(
            difference * row["periods_per_year"], abs=1e-12)


def test_the_real_contrast_estimates_are_finite_and_positively_dispersed(real_contrasts):
    numeric = ["high_minus_low_daily", "high_minus_low_annualised",
               "newey_west_se_daily", "newey_west_se"]
    assert np.isfinite(real_contrasts[numeric].to_numpy(dtype=float)).all()
    assert (real_contrasts["newey_west_se_daily"] > 0).all()
    assert (real_contrasts["newey_west_se"] > 0).all()
    families = real_contrasts.set_index("fund_name")["asset_family"]
    for fund, family in families.items():
        row = real_contrasts[real_contrasts["fund_name"] == fund].iloc[0]
        expected = 365 if family == link.CRYPTO_FAMILY else 252
        assert row["periods_per_year"] == expected


def test_the_real_contrast_run_is_repeatable(real_aligned, real_contrasts):
    pd.testing.assert_frame_equal(
        link.newey_west_mood_contrasts(real_aligned), real_contrasts)


# ---------------------------------------------------------------------------
# The stationary-bootstrap engine
# ---------------------------------------------------------------------------

BOOT_N = 300


def boot_states(n_each=100) -> np.ndarray:
    return np.array([link.STATE_LOW] * n_each + [link.STATE_NORMAL] * n_each
                    + [link.STATE_HIGH] * n_each, dtype=object)


def boot_returns(seed=0, n=BOOT_N) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.001, 0.01, n)


def test_the_bootstrap_is_deterministic_for_a_given_seed():
    returns, states = boot_returns(), boot_states()
    first, rejected_first = link.stationary_bootstrap_high_low(
        returns, states, replications=500)
    second, rejected_second = link.stationary_bootstrap_high_low(
        returns, states, replications=500)
    assert np.array_equal(first, second)
    assert first.tobytes() == second.tobytes()
    assert rejected_first == rejected_second


def test_a_different_seed_changes_the_distribution():
    returns, states = boot_returns(), boot_states()
    first, _ = link.stationary_bootstrap_high_low(returns, states, replications=500)
    other, _ = link.stationary_bootstrap_high_low(
        returns, states, replications=500, random_seed=link.BOOTSTRAP_RANDOM_SEED + 1)
    assert not np.array_equal(first, other)
    assert len(first) == len(other) == 500


@pytest.mark.parametrize("replications", [1, 7, 256, 257, 1000])
def test_the_distribution_has_exactly_the_requested_length_and_is_finite(replications):
    distribution, rejected = link.stationary_bootstrap_high_low(
        boot_returns(), boot_states(), replications=replications)
    assert distribution.ndim == 1
    assert len(distribution) == replications
    assert np.isfinite(distribution).all()
    assert isinstance(rejected, int) and rejected >= 0


def test_constant_state_returns_give_the_exact_difference_every_time():
    """Every high day is 0.05 and every low day 0.01, so the contrast is 0.04."""
    states = boot_states()
    returns = np.where(states == link.STATE_HIGH, 0.05,
                       np.where(states == link.STATE_LOW, 0.01, 0.0))
    distribution, rejected = link.stationary_bootstrap_high_low(
        returns, states, replications=400)
    assert np.allclose(distribution, 0.04, atol=1e-15)
    assert rejected >= 0


def test_returns_and_states_are_resampled_as_paired_rows():
    """A unique return per state makes an unpaired draw impossible to hide."""
    states = boot_states(20)
    returns = np.where(states == link.STATE_HIGH, 1.0,
                       np.where(states == link.STATE_LOW, -1.0, 0.0))
    distribution, _ = link.stationary_bootstrap_high_low(
        returns, states, replications=300)
    # Paired: high mean is always 1.0 and low mean always -1.0, so every
    # contrast is exactly 2.0. Independent resampling would blur both means.
    assert np.allclose(distribution, 2.0, atol=1e-15)


def test_every_generated_index_stays_inside_the_sample():
    generator = np.random.default_rng(5)
    indices, _ = link._bootstrap_batch_indices(50, 32, generator, 1 / 51)
    assert indices.shape == (32, 50)
    assert indices.min() >= 0 and indices.max() <= 49


def test_non_restart_positions_continue_by_one_with_wraparound():
    generator = np.random.default_rng(5)
    n = 50
    indices, restart = link._bootstrap_batch_indices(n, 32, generator, 1 / 51)
    continued = ~restart[:, 1:]
    expected = (indices[:, :-1] + 1) % n
    assert (indices[:, 1:][continued] == expected[continued]).all()
    # And the wrap actually happens somewhere in a batch this size.
    wrapped = (indices[:, :-1] == n - 1) & continued
    assert wrapped.any()
    assert (indices[:, 1:][wrapped] == 0).all()


def test_the_first_position_of_every_replicate_restarts():
    generator = np.random.default_rng(11)
    _, restart = link._bootstrap_batch_indices(40, 64, generator, 1 / 51)
    assert restart[:, 0].all()


def test_the_observed_restart_rate_matches_the_declared_probability():
    generator = np.random.default_rng(7)
    _, restart = link._bootstrap_batch_indices(200, 256, generator, 1 / 51)
    observed = float(restart[:, 1:].mean())
    assert observed == pytest.approx(1 / 51, abs=0.004)
    assert pytest.approx(
        1 / link.BOOTSTRAP_EXPECTED_BLOCK_LENGTH, abs=1e-15) == link.BOOTSTRAP_RESTART_PROBABILITY


def test_an_expected_block_length_of_one_restarts_everywhere():
    generator = np.random.default_rng(7)
    indices, restart = link._bootstrap_batch_indices(20, 8, generator, 1.0)
    assert restart.all()
    distribution, _ = link.stationary_bootstrap_high_low(
        boot_returns(), boot_states(), replications=100, expected_block_length=1)
    assert len(distribution) == 100
    assert indices.shape == (8, 20)


def test_no_batch_exceeds_the_batch_size(monkeypatch):
    """Memory is bounded: the engine never asks for a full replications x n block."""
    seen = []
    original = link._bootstrap_batch_indices

    def recording(n_observations, rows, generator, restart_probability):
        seen.append(rows)
        return original(n_observations, rows, generator, restart_probability)

    monkeypatch.setattr(link, "_bootstrap_batch_indices", recording)
    link.stationary_bootstrap_high_low(
        boot_returns(), boot_states(), replications=1000, batch_size=64)
    assert seen, "the engine drew no batches"
    assert max(seen) <= 64
    assert sum(seen) >= 1000


def test_the_bootstrap_does_not_mutate_its_inputs_or_the_global_random_state():
    returns, states = boot_returns(), boot_states()
    returns_before, states_before = returns.copy(), states.copy()
    np.random.seed(12345)
    global_before = np.random.get_state()
    link.stationary_bootstrap_high_low(returns, states, replications=200)
    global_after = np.random.get_state()
    assert np.array_equal(returns, returns_before)
    assert np.array_equal(states, states_before)
    assert global_before[0] == global_after[0]
    assert np.array_equal(global_before[1], global_after[1])
    assert global_before[2:] == global_after[2:]


def test_the_bootstrap_rejects_malformed_inputs():
    returns, states = boot_returns(), boot_states()
    with pytest.raises(ValueError, match="1-dimensional"):
        link.stationary_bootstrap_high_low(returns.reshape(-1, 1), states)
    with pytest.raises(ValueError, match="disagree on length"):
        link.stationary_bootstrap_high_low(returns[:-1], states)
    with pytest.raises(ValueError, match="input is empty"):
        link.stationary_bootstrap_high_low(np.array([]), np.array([], dtype=object))

    broken = returns.copy()
    broken[3] = np.nan
    # NaN is reported as missing, which is the more precise reading of it.
    with pytest.raises(ValueError, match="returns are missing at position 3"):
        link.stationary_bootstrap_high_low(broken, states)
    infinite = returns.copy()
    infinite[3] = np.inf
    with pytest.raises(ValueError, match="returns are not finite at position 3"):
        link.stationary_bootstrap_high_low(infinite, states)

    missing = states.copy()
    missing[2] = None
    with pytest.raises(ValueError, match="missing at position 2"):
        link.stationary_bootstrap_high_low(returns, missing)
    non_string = states.copy()
    non_string[2] = 7
    with pytest.raises(ValueError, match="must hold strings"):
        link.stationary_bootstrap_high_low(returns, non_string)
    blank = states.copy()
    blank[2] = "  "
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        link.stationary_bootstrap_high_low(returns, blank)
    unknown = states.copy()
    unknown[2] = "euphoric"
    with pytest.raises(ValueError, match="unknown label"):
        link.stationary_bootstrap_high_low(returns, unknown)


def test_the_bootstrap_requires_two_observations_in_every_state():
    states = np.array([link.STATE_LOW] + [link.STATE_NORMAL] * 5 + [link.STATE_HIGH] * 5,
                      dtype=object)
    returns = np.linspace(-0.01, 0.01, len(states))
    with pytest.raises(ValueError, match=r"'low' state holds 1 observation"):
        link.stationary_bootstrap_high_low(returns, states)


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"replications": 0}, "must be positive"),
    ({"replications": -5}, "must be positive"),
    ({"replications": 2.5}, "must be an integer"),
    ({"expected_block_length": 0.5}, "at least 1"),
    ({"expected_block_length": float("inf")}, "finite"),
    ({"random_seed": "seed"}, "must be an integer"),
    ({"batch_size": 0}, "must be positive"),
    ({"batch_size": 1.5}, "must be an integer"),
])
def test_the_bootstrap_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        link.stationary_bootstrap_high_low(boot_returns(), boot_states(), **kwargs)


def force_invalid(monkeypatch, recorder=None):
    """Point every draw at the normal-state block, so no draw is ever valid."""
    original = link._bootstrap_batch_indices

    def only_normal(n_observations, rows, generator, restart_probability):
        if recorder is not None:
            recorder.append(rows)
        indices, restart = original(n_observations, rows, generator, restart_probability)
        return np.full_like(indices, 100), restart

    monkeypatch.setattr(link, "_bootstrap_batch_indices", only_normal)


def test_an_impossible_sample_hits_the_attempt_limit_instead_of_looping(monkeypatch):
    force_invalid(monkeypatch)
    with pytest.raises(ValueError, match="could not collect 50 valid replication"):
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=50, batch_size=16)


def test_the_engine_never_draws_past_its_declared_ceiling(monkeypatch):
    """The final batch used to overshoot: 528 draws against a declared 516."""
    drawn = []
    force_invalid(monkeypatch, drawn)
    ceiling = 50 * link.BOOTSTRAP_MAX_ATTEMPT_FACTOR + 16
    assert ceiling == 516
    with pytest.raises(ValueError) as raised:
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=50, batch_size=16)

    assert sum(drawn) == ceiling
    assert max(drawn) <= 16
    assert drawn[-1] == ceiling - 16 * (len(drawn) - 1)     # the trimmed final batch
    message = str(raised.value)
    assert f"maximum of {ceiling} draw(s)" in message
    assert f"{ceiling} attempted" in message
    assert "0 collected" in message
    assert f"{ceiling} rejected" in message
    assert "528" not in message


def test_the_reported_counts_reconcile_with_the_draws_made(monkeypatch):
    drawn = []
    force_invalid(monkeypatch, drawn)
    with pytest.raises(ValueError) as raised:
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=20, batch_size=7)
    attempted = sum(drawn)
    ceiling = 20 * link.BOOTSTRAP_MAX_ATTEMPT_FACTOR + 7
    assert attempted <= ceiling
    # collected + rejected == attempted, with nothing collected here.
    assert f"{attempted} attempted, 0 collected, {attempted} rejected" in str(raised.value)


def test_no_batch_ever_exceeds_the_remaining_attempt_budget(monkeypatch):
    drawn = []
    force_invalid(monkeypatch, drawn)
    with pytest.raises(ValueError):
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=30, batch_size=64)
    ceiling = 30 * link.BOOTSTRAP_MAX_ATTEMPT_FACTOR + 64
    running = 0
    for rows in drawn:
        assert rows <= ceiling - running
        running += rows
    assert running == ceiling


@pytest.mark.parametrize(("value", "message"), [
    (pd.NA, "missing at position 5"),
    (None, "missing at position 5"),
    (np.nan, "missing at position 5"),
    ("not-a-number", "not a finite number"),
    (np.inf, "not finite at position 5"),
    (-np.inf, "not finite at position 5"),
])
def test_an_unusable_return_value_names_its_position(value, message):
    """pandas.NA used to leak a bare TypeError from numpy."""
    returns = np.array(list(boot_returns()), dtype=object)
    returns[5] = value
    with pytest.raises(ValueError, match=message):
        link.stationary_bootstrap_high_low(returns, boot_states(), replications=10)


def test_pandas_na_in_the_states_is_reported_as_missing():
    states = boot_states()
    states[3] = pd.NA
    with pytest.raises(ValueError, match="mood_states is missing at position 3"):
        link.stationary_bootstrap_high_low(boot_returns(), states, replications=10)


@pytest.mark.parametrize("value", ["51", None, pd.NA, True, False])
def test_a_non_numeric_block_length_is_rejected(value):
    with pytest.raises(ValueError, match="must be a real number"):
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=10, expected_block_length=value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 0.5, 0])
def test_a_non_finite_or_too_small_block_length_is_rejected(value):
    with pytest.raises(ValueError, match="finite and at least 1"):
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=10, expected_block_length=value)


@pytest.mark.parametrize("value", [1, 51, 12.5, np.int64(20), np.float64(7.5)])
def test_valid_block_lengths_still_pass(value):
    distribution, _ = link.stationary_bootstrap_high_low(
        boot_returns(), boot_states(), replications=25, expected_block_length=value)
    assert len(distribution) == 25


def test_a_negative_seed_is_rejected_before_numpy_sees_it():
    with pytest.raises(ValueError, match="random_seed must be non-negative"):
        link.stationary_bootstrap_high_low(
            boot_returns(), boot_states(), replications=10, random_seed=-1)
    distribution, _ = link.stationary_bootstrap_high_low(
        boot_returns(), boot_states(), replications=10, random_seed=0)
    assert len(distribution) == 10


def test_no_malformed_bootstrap_input_leaks_an_internal_exception():
    """Every documented failure is a ValueError, never a numpy or pandas error."""
    returns, states = boot_returns(), boot_states()
    na_returns = np.array(list(returns), dtype=object)
    na_returns[5] = pd.NA
    text_returns = np.array(["x", *list(returns[1:])], dtype=object)
    na_states = states.copy()
    na_states[3] = pd.NA
    cases = [
        lambda: link.stationary_bootstrap_high_low(na_returns, states, replications=10),
        lambda: link.stationary_bootstrap_high_low(text_returns, states, replications=10),
        lambda: link.stationary_bootstrap_high_low(returns, na_states, replications=10),
        lambda: link.stationary_bootstrap_high_low(returns, states, replications=10,
                                                   expected_block_length="51"),
        lambda: link.stationary_bootstrap_high_low(returns, states, replications=10,
                                                   expected_block_length=pd.NA),
        lambda: link.stationary_bootstrap_high_low(returns, states, replications=10,
                                                   random_seed=-1),
    ]
    for case in cases:
        with pytest.raises(ValueError):
            case()
        try:
            case()
        except ValueError:
            pass
        except (TypeError, OverflowError, KeyError) as error:    # pragma: no cover
            pytest.fail(f"leaked {type(error).__name__}: {error}")


def test_the_declared_bootstrap_constants_are_the_study_design():
    assert link.BOOTSTRAP_REPLICATIONS == 10_000
    assert link.BOOTSTRAP_EXPECTED_BLOCK_LENGTH == 51
    assert link.BOOTSTRAP_RESTART_PROBABILITY == 1 / 51
    assert link.BOOTSTRAP_RANDOM_SEED == 20260811
    assert link.BOOTSTRAP_BATCH_SIZE == 256
    assert "not a test of predictive power" in link.BOOTSTRAP_METHOD_NOTE


def test_the_bootstrap_leaves_the_published_tables_untouched(real_aligned, real_summary,
                                                             real_contrasts):
    """The engine is standalone: it changes neither existing table."""
    fund = real_aligned[real_aligned["fund_name"] == "Equity Risk Parity"]
    link.stationary_bootstrap_high_low(
        fund["daily_return"].to_numpy(dtype=float),
        fund["mood_state"].to_numpy(dtype=object),
        replications=200,
    )
    pd.testing.assert_frame_equal(link.summarise_mood_periods(real_aligned), real_summary)
    pd.testing.assert_frame_equal(link.newey_west_mood_contrasts(real_aligned), real_contrasts)


# ---------------------------------------------------------------------------
# The final mood-period contrast table
# ---------------------------------------------------------------------------

def final_frame(fund="Equity Risk Parity", family="Equity", method="Risk Parity",
                rule=None, n_each=40) -> pd.DataFrame:
    """An aligned frame carrying the alignment_rule column the final table needs."""
    frame = contrast_frame(fund=fund, family=family, method=method, n_each=n_each)
    frame["alignment_rule"] = rule or link.ALIGNMENT_SAME_DATE
    return frame


def fixed_bootstrap(monkeypatch, distribution, rejected=0, recorder=None):
    """Replace the engine with a known distribution so quantiles are checkable."""
    def stub(returns, mood_states, **kwargs):
        if recorder is not None:
            recorder.append({"returns": np.asarray(returns).copy(),
                             "states": np.asarray(mood_states, dtype=object).copy(),
                             "kwargs": dict(kwargs)})
        return np.asarray(distribution, dtype=float), rejected

    monkeypatch.setattr(link, "stationary_bootstrap_high_low", stub)


def test_the_interval_is_the_exact_linear_percentile_of_the_distribution(monkeypatch):
    distribution = np.linspace(-0.01, 0.01, 1001)
    fixed_bootstrap(monkeypatch, distribution)
    table = link.mood_period_contrast_table(final_frame(), bootstrap_replications=1001)
    expected = np.quantile(distribution, [0.025, 0.975], method="linear")
    row = table.iloc[0]
    assert row["bootstrap_ci_low"] == pytest.approx(expected[0] * 252, abs=1e-15)
    assert row["bootstrap_ci_high"] == pytest.approx(expected[1] * 252, abs=1e-15)
    assert link.BOOTSTRAP_CI_LOWER_QUANTILE == 0.025
    assert link.BOOTSTRAP_CI_UPPER_QUANTILE == 0.975
    assert link.BOOTSTRAP_QUANTILE_METHOD == "linear"


@pytest.mark.parametrize(("family", "periods"), [
    ("Equity", 252), ("Combined", 252), ("Crypto", 365),
])
def test_the_interval_annualises_on_the_family_calendar(monkeypatch, family, periods):
    distribution = np.linspace(-0.02, 0.02, 501)
    fixed_bootstrap(monkeypatch, distribution)
    rule = (link.ALIGNMENT_PRIOR_DATE if family == "Crypto" else link.ALIGNMENT_SAME_DATE)
    table = link.mood_period_contrast_table(
        final_frame(fund=f"{family} Equal Weight", family=family, method="Equal Weight",
                    rule=rule),
        bootstrap_replications=501,
    )
    expected = np.quantile(distribution, [0.025, 0.975], method="linear") * periods
    assert table.iloc[0]["bootstrap_ci_low"] == pytest.approx(expected[0], abs=1e-15)
    assert table.iloc[0]["bootstrap_ci_high"] == pytest.approx(expected[1], abs=1e-15)


def test_the_newey_west_fields_are_copied_not_recomputed():
    frame = final_frame()
    table = link.mood_period_contrast_table(frame, bootstrap_replications=200)
    source = link.newey_west_mood_contrasts(frame).set_index("fund_name")
    row = table.iloc[0]
    fund = row["fund_name"]
    assert row["high_minus_low_annualised"] == source.loc[fund, "high_minus_low_annualised"]
    assert row["newey_west_se"] == source.loc[fund, "newey_west_se"]
    assert row["newey_west_lag"] == source.loc[fund, "newey_west_lag"]


def test_the_engine_receives_paired_date_sorted_arrays(monkeypatch):
    seen = []
    fixed_bootstrap(monkeypatch, np.linspace(-0.01, 0.01, 101), recorder=seen)
    frame = final_frame()
    shuffled = frame.sample(frac=1.0, random_state=5).reset_index(drop=True)
    link.mood_period_contrast_table(shuffled, bootstrap_replications=101)

    ordered = frame.sort_values("date")
    assert len(seen) == 1
    assert np.array_equal(seen[0]["returns"], ordered["daily_return"].to_numpy(dtype=float))
    assert np.array_equal(seen[0]["states"], ordered["mood_state"].to_numpy(dtype=object))


def test_every_fund_is_resampled_from_the_same_declared_seed(monkeypatch):
    seen = []
    fixed_bootstrap(monkeypatch, np.linspace(-0.01, 0.01, 101), recorder=seen)
    frames = [final_frame(),
              final_frame(fund="Crypto Equal Weight", family="Crypto",
                          method="Equal Weight", rule=link.ALIGNMENT_PRIOR_DATE),
              final_frame(fund="Combined Risk Parity", family="Combined",
                          method="Risk Parity")]
    link.mood_period_contrast_table(pd.concat(frames, ignore_index=True),
                                    bootstrap_replications=101)
    seeds = {call["kwargs"]["random_seed"] for call in seen}
    assert seeds == {link.BOOTSTRAP_RANDOM_SEED}
    assert len(seen) == 3
    for call in seen:
        assert call["kwargs"]["expected_block_length"] == link.BOOTSTRAP_EXPECTED_BLOCK_LENGTH
        assert call["kwargs"]["batch_size"] == link.BOOTSTRAP_BATCH_SIZE


def test_fund_order_and_row_order_do_not_change_the_table():
    frames = [final_frame(),
              final_frame(fund="Crypto Equal Weight", family="Crypto",
                          method="Equal Weight", rule=link.ALIGNMENT_PRIOR_DATE)]
    forward = pd.concat(frames, ignore_index=True)
    backward = pd.concat(frames[::-1], ignore_index=True)
    shuffled = forward.sample(frac=1.0, random_state=9).reset_index(drop=True)
    first = link.mood_period_contrast_table(forward, bootstrap_replications=300)
    second = link.mood_period_contrast_table(backward, bootstrap_replications=300)
    third = link.mood_period_contrast_table(shuffled, bootstrap_replications=300)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, third)


def test_the_final_table_does_not_mutate_its_input():
    frame = final_frame()
    before = frame.copy(deep=True)
    link.mood_period_contrast_table(frame, bootstrap_replications=200)
    pd.testing.assert_frame_equal(frame, before)


def test_a_missing_alignment_rule_column_is_rejected():
    frame = final_frame().drop(columns=["alignment_rule"])
    with pytest.raises(ValueError, match="missing the required 'alignment_rule' column"):
        link.mood_period_contrast_table(frame, bootstrap_replications=100)


@pytest.mark.parametrize(("value", "message"), [
    (None, "alignment_rule is missing"),
    ("", "empty or whitespace-only"),
    ("   ", "empty or whitespace-only"),
    (7, "must be a string"),
])
def test_a_broken_alignment_rule_is_rejected(value, message):
    frame = final_frame()
    frame["alignment_rule"] = frame["alignment_rule"].astype(object)
    frame.loc[0, "alignment_rule"] = value
    with pytest.raises(ValueError, match=message):
        link.mood_period_contrast_table(frame, bootstrap_replications=100)


def test_a_drifting_alignment_rule_is_rejected():
    frame = final_frame()
    frame.loc[0, "alignment_rule"] = link.ALIGNMENT_PRIOR_DATE
    with pytest.raises(ValueError, match="different alignment rules"):
        link.mood_period_contrast_table(frame, bootstrap_replications=100)


@pytest.mark.parametrize("distribution", [
    [np.nan] * 101,
    [np.inf] * 101,
])
def test_a_non_finite_interval_is_rejected(monkeypatch, distribution):
    """An endpoint that is NaN or infinite is unusable, not merely unusual."""
    fixed_bootstrap(monkeypatch, distribution)
    with pytest.raises(ValueError, match=r"endpoint is not finite"):
        link.mood_period_contrast_table(final_frame(), bootstrap_replications=101)


def test_a_reversed_interval_is_rejected(monkeypatch):
    """A stub that returns endpoints out of order must not reach the caller."""
    original = np.quantile

    def reversed_quantile(values, quantiles, **kwargs):
        result = original(values, quantiles, **kwargs)
        return result[::-1]

    fixed_bootstrap(monkeypatch, np.linspace(-0.01, 0.01, 101))
    monkeypatch.setattr(link.np, "quantile", reversed_quantile)
    with pytest.raises(ValueError, match="interval is reversed"):
        link.mood_period_contrast_table(final_frame(), bootstrap_replications=101)


@pytest.mark.parametrize("rejected", [-1, 2.5, "many"])
def test_an_invalid_rejected_draw_count_is_rejected(monkeypatch, rejected):
    fixed_bootstrap(monkeypatch, np.linspace(-0.01, 0.01, 101), rejected=rejected)
    with pytest.raises(ValueError, match="rejected-draw count"):
        link.mood_period_contrast_table(final_frame(), bootstrap_replications=101)


def test_a_short_bootstrap_distribution_is_rejected(monkeypatch):
    """Attempted draws must never be substituted for valid replications."""
    fixed_bootstrap(monkeypatch, np.linspace(-0.01, 0.01, 50))
    with pytest.raises(ValueError, match="not the 101 valid replication"):
        link.mood_period_contrast_table(final_frame(), bootstrap_replications=101)


def test_the_final_table_carries_no_significance_or_recommendation_columns():
    table = link.mood_period_contrast_table(final_frame(), bootstrap_replications=200)
    assert list(table.columns) == link.FINAL_CONTRAST_COLUMNS
    banned = ("p_value", "pvalue", "t_stat", "tstat", "significant", "stars",
              "recommend", "rank", "score", "predict", "forecast", "signal")
    for column in table.columns:
        assert not any(token in column.lower() for token in banned), column
    assert (table["analysis_status"] == link.CONTRAST_ANALYSIS_STATUS).all()
    assert table["threshold_rule"].iloc[0] == (
        "expanding prior-only 1/3 and 2/3 quantiles after 120 prior mood observations; "
        "current date excluded")


# --- the real 13-fund final table, read-only --------------------------------

@pytest.fixture(scope="module")
def real_final(real_aligned):
    return link.mood_period_contrast_table(real_aligned)


def test_the_real_final_table_is_thirteen_unique_funds(real_final):
    assert len(real_final) == link.EXPECTED_FUNDS == 13
    assert real_final["fund_name"].is_unique
    assert list(real_final["fund_name"]) == sorted(real_final["fund_name"])
    assert list(real_final.columns) == link.FINAL_CONTRAST_COLUMNS


def test_every_real_interval_is_finite_and_ordered(real_final):
    endpoints = real_final[["bootstrap_ci_low", "bootstrap_ci_high"]].to_numpy(dtype=float)
    assert np.isfinite(endpoints).all()
    assert (real_final["bootstrap_ci_low"] <= real_final["bootstrap_ci_high"]).all()


def test_every_real_row_uses_the_declared_bootstrap_design(real_final):
    assert (real_final["bootstrap_replications"] == 10_000).all()
    assert (real_final["bootstrap_block_length"] == 51).all()
    assert (real_final["random_seed"] == 20260811).all()
    assert (real_final["warmup_mood_dates_excluded"] == 120).all()
    assert (real_final["live_dates_excluded"] == 0).all()


def test_the_real_alignment_rules_match_each_family(real_final, real_aligned):
    families = real_aligned[["fund_name", "asset_family"]].drop_duplicates()
    merged = real_final.merge(families, on="fund_name")
    crypto = merged["asset_family"] == link.CRYPTO_FAMILY
    assert (merged.loc[crypto, "alignment_rule"] == link.ALIGNMENT_PRIOR_DATE).all()
    assert (merged.loc[~crypto, "alignment_rule"] == link.ALIGNMENT_SAME_DATE).all()
    assert (merged.loc[crypto, "bootstrap_ci_low"] != 0).all()


def test_the_real_final_table_reconciles_to_the_newey_west_table(real_final, real_contrasts):
    source = real_contrasts.set_index("fund_name")
    carried = real_final.set_index("fund_name")
    for field in ("high_minus_low_annualised", "newey_west_se", "newey_west_lag"):
        assert (carried[field].to_numpy() == source[field].reindex(carried.index).to_numpy()).all()


def test_the_real_final_table_is_repeatable(real_aligned, real_final):
    pd.testing.assert_frame_equal(link.mood_period_contrast_table(real_aligned), real_final)


def test_the_final_table_leaves_the_earlier_tables_untouched(real_aligned, real_summary,
                                                             real_contrasts, real_final):
    assert len(real_final) == 13
    pd.testing.assert_frame_equal(link.summarise_mood_periods(real_aligned), real_summary)
    pd.testing.assert_frame_equal(link.newey_west_mood_contrasts(real_aligned), real_contrasts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
