"""Station 1 invariants. The hosted loaders are monkeypatched (see
tests/conftest.py), so these tests never touch the network.

    python -m pytest -q tests/test_etl.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import etl

# ---------------------------------------------------------------------------
# Analysis window
# ---------------------------------------------------------------------------

def test_sample_window_is_2020_through_2023():
    assert etl.SAMPLE_START.date().isoformat() == "2020-01-01"
    assert etl.SAMPLE_END.date().isoformat() == "2023-12-31"


def test_window_drops_rows_outside_the_sample_in_every_dataset(patched_loaders):
    eq, eq_report = etl.load_clean_equities()
    cr, cr_report = etl.load_clean_crypto()
    news, news_report = etl.load_clean_headlines()

    assert eq_report["rows_removed_outside_window"] == 2   # 2019-12-31 and 2024-01-01
    assert cr_report["rows_removed_outside_window"] == 1   # the stray 2024-01-01 row
    assert news_report["rows_removed_outside_window"] == 2

    for df in (eq, cr, news):
        assert df["date"].min() >= etl.SAMPLE_START
        assert df["date"].max() <= etl.SAMPLE_END


def test_restrict_sample_refuses_tz_aware_dates():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-06-01"]).tz_localize("UTC")})
    with pytest.raises(ValueError):
        etl.restrict_sample(df)


# ---------------------------------------------------------------------------
# Prices: unique by ticker-date, extremes kept
# ---------------------------------------------------------------------------

def test_price_duplicates_are_removed_on_ticker_and_date(patched_loaders):
    eq, report = etl.load_clean_equities()
    assert report["duplicate_rows_in_groups"] == 2
    assert report["duplicate_rows_removed"] == 1
    assert not eq.duplicated(subset=["ticker", "date"]).any()


def test_extreme_returns_are_flagged_and_kept(patched_loaders):
    eq, report = etl.load_clean_equities()
    assert report["extreme_return_threshold"] == 0.50
    assert report["extreme_returns_flagged"] == 1      # AAA +98% on 2020-01-06
    assert report["extreme_returns_removed"] == 0
    assert report["extreme_returns_retained"] is True

    kept = eq.loc[
        (eq["ticker"] == "AAA") & (eq["date"] == pd.Timestamp("2020-01-06")), "daily_return"
    ].iloc[0]
    assert np.isclose(kept, 200.0 / 101.0 - 1.0)


def test_equity_sector_labels_survive_cleaning(patched_loaders):
    eq, report = etl.load_clean_equities()
    assert report["sectors"] == 2
    mapping = etl.sector_map(eq)
    assert mapping.to_dict() == {"AAA": "Tech", "BBB": "Energy"}


def test_crypto_keeps_its_full_seven_day_calendar(patched_loaders):
    cr, report = etl.load_clean_crypto()
    # 2020-01-01 .. 2020-01-07 inclusive, weekend included.
    assert report["observed_dates"] == 7
    assert pd.Timestamp("2020-01-04") in set(cr["date"])   # Saturday
    assert pd.Timestamp("2020-01-05") in set(cr["date"])   # Sunday


# ---------------------------------------------------------------------------
# Missing-date audit (report only - never fill, never delete)
# ---------------------------------------------------------------------------

def test_missing_equity_ticker_date_detected_against_observed_calendar(
    patched_loaders_with_gaps,
):
    eq, report = etl.load_clean_equities()

    # Observed equity calendar: 01-02, 01-03, 01-07. BBB has no 01-03 row.
    assert report["expected_calendar_basis"] == "observed"
    assert report["expected_calendar_dates"] == 3
    assert report["genuine_missing_ticker_date_obs"] == 1
    assert report["tickers_with_genuine_gaps"] == {"BBB": 1}

    # The absent row is still absent - nothing was inserted to close the gap.
    assert len(eq) == 5
    assert eq[(eq["ticker"] == "BBB") & (eq["date"] == pd.Timestamp("2020-01-03"))].empty
    assert eq["adjClose"].notna().all()


def test_equity_market_wide_closure_is_not_counted_as_a_ticker_gap(
    patched_loaders_with_gaps,
):
    _, report = etl.load_clean_equities()

    # 2020-01-06 is a Monday absent for every ticker: a common non-observed
    # weekday, reported separately from the ticker-level gap above.
    assert report["common_non_observed_weekdays"] == 1
    assert report["common_non_observed_weekdays_sample"] == ["2020-01-06"]
    assert "not" in report["common_non_observed_weekdays_label"]
    assert "verified against an official exchange calendar" in (
        report["common_non_observed_weekdays_label"]
    )
    assert "holiday" not in report["common_non_observed_weekdays_label"].lower()


def test_missing_crypto_calendar_date_detected_against_complete_daily_calendar(
    patched_loaders_with_gaps,
):
    cr, report = etl.load_clean_crypto()

    # 2020-01-01 .. 2020-01-07 is 7 calendar days; the Sunday is missing.
    assert report["expected_calendar_basis"] == "calendar_day"
    assert report["expected_calendar_dates"] == 7
    assert report["observed_dates"] == 6
    assert report["genuine_missing_ticker_date_obs"] == 1
    assert report["tickers_with_genuine_gaps"] == {"BTC-USD": 1}
    assert pd.Timestamp("2020-01-05") not in set(cr["date"])


def test_missing_dates_are_neither_filled_nor_deleted(patched_loaders_with_gaps):
    cr, cr_report = etl.load_clean_crypto()
    assert cr_report["missing_dates_action"] == (
        "audited and reported only; no observation filled, interpolated, or deleted"
    )

    # No placeholder row, no interpolated price, and the surrounding
    # observations survive untouched.
    assert len(cr) == 6
    assert cr["adjClose"].notna().all()
    assert cr["date"].is_monotonic_increasing

    # The return after the gap measures Saturday -> Monday, the actual observed
    # move, rather than being blanked out or synthesised.
    prices = cr.set_index("date")["adjClose"]
    monday = cr.loc[cr["date"] == pd.Timestamp("2020-01-06"), "daily_return"].iloc[0]
    expected = prices[pd.Timestamp("2020-01-06")] / prices[pd.Timestamp("2020-01-04")] - 1
    assert np.isclose(monday, expected)


def test_complete_panels_report_no_missing_ticker_dates(patched_loaders):
    _, eq_report = etl.load_clean_equities()
    _, cr_report = etl.load_clean_crypto()

    assert eq_report["genuine_missing_ticker_date_obs"] == 0
    assert eq_report["tickers_with_genuine_gaps"] == {}
    assert eq_report["common_non_observed_weekdays"] == 0
    assert cr_report["genuine_missing_ticker_date_obs"] == 0
    assert cr_report["tickers_with_genuine_gaps"] == {}
    # Crypto's 7 calendar days are all observed.
    assert cr_report["expected_calendar_dates"] == cr_report["observed_dates"] == 7


# ---------------------------------------------------------------------------
# News: dedup keys, timezone, raw text
# ---------------------------------------------------------------------------

def test_exact_duplicate_headlines_removed_on_ticker_date_and_title(patched_loaders):
    news, report = etl.load_clean_headlines()
    assert report["duplicate_check_keys"] == ["ticker", "date", "title"]
    assert report["rows_in_duplicate_groups"] == 2
    assert report["duplicate_rows_removed"] == 1
    assert not news.duplicated(subset=["ticker", "date", "title"]).any()


def test_different_headlines_on_the_same_ticker_date_are_kept(patched_loaders, raw_title):
    news, _ = etl.load_clean_headlines()
    same_day = news[(news["ticker"] == "AAA") & (news["date"] == pd.Timestamp("2020-01-02"))]
    # Two distinct titles survive; only the exact repeat was dropped.
    assert len(same_day) == 2
    assert set(same_day["title"]) == {raw_title, "A different headline, same day"}


def test_headline_dates_are_normalised_to_tz_naive_calendar_days(patched_loaders):
    news, report = etl.load_clean_headlines()
    assert report["raw_date_timezone"] == "UTC"
    assert news["date"].dt.tz is None
    assert (news["date"].dt.normalize() == news["date"]).all()
    assert report["rows_with_intraday_timestamp"] == 1

    # The intraday headline keeps its trading-day date and its original stamp.
    intraday = news[news["title"] == "Intraday on a trading day"].iloc[0]
    assert intraday["date"] == pd.Timestamp("2020-01-02")
    assert intraday["date_published_utc"] == pd.Timestamp("2020-01-02 14:37:00", tz="UTC")


def test_raw_headline_text_is_never_rewritten(patched_loaders, raw_title):
    news, _ = etl.load_clean_headlines()
    assert raw_title in set(news["title"])


def test_publisher_missingness_is_measured_not_imputed(patched_loaders):
    news, report = etl.load_clean_headlines()
    # Measured on the cleaned panel: one blank string and one None survive,
    # and neither row is dropped for it.
    assert report["publisher_missing_rows"] == 2
    assert news["publisher"].isna().sum() == 1
    assert len(news) == report["rows_final"]


def test_to_tz_naive_converts_through_utc():
    dates = pd.to_datetime(["2020-01-02 20:00:00"]).tz_localize("America/New_York")
    out = etl.to_tz_naive(pd.Series(dates))
    assert out.dt.tz is None
    assert out.iloc[0] == pd.Timestamp("2020-01-03 01:00:00")  # 20:00 EST -> 01:00 UTC


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
