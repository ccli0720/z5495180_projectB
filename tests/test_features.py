"""Station 2 invariants. Synthetic inputs only - no network, no hosted data.

    python -m pytest -q tests/test_features.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import features

# ---------------------------------------------------------------------------
# Returns are computed within ticker, before any calendar merge
# ---------------------------------------------------------------------------

def test_returns_are_computed_independently_within_ticker():
    prices = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "BBB", "BBB"],
        "date": pd.to_datetime(
            ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-02", "2020-01-03"]
        ),
        "adjClose": [100.0, 110.0, 121.0, 50.0, 45.0],
    })
    out = features.daily_returns(prices)

    aaa = out[out["ticker"] == "AAA"].sort_values("date")
    bbb = out[out["ticker"] == "BBB"]
    assert np.allclose(aaa["return"], [0.10, 0.10])
    assert np.isclose(bbb["return"].iloc[0], -0.10)
    # 3 prices - 1 + 2 prices - 1
    assert len(out) == 3


def test_first_return_per_ticker_is_dropped_not_taken_from_previous_ticker():
    # BBB's first price (50) follows AAA's last price (121) in row order. A
    # groupby-free pct_change would report 50/121 - 1 = -0.587 for BBB's first
    # row, silently splicing two different assets together.
    prices = pd.DataFrame({
        "ticker": ["AAA", "AAA", "BBB", "BBB"],
        "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02", "2020-01-03"]),
        "adjClose": [110.0, 121.0, 50.0, 45.0],
    })
    out = features.daily_returns(prices)

    first_dates = out.groupby("ticker")["date"].min()
    assert first_dates["AAA"] == pd.Timestamp("2020-01-03")
    assert first_dates["BBB"] == pd.Timestamp("2020-01-03")
    assert not np.isclose(out["return"], 50.0 / 121.0 - 1.0).any()

    # The NaN is present before the dropna, exactly at each ticker's first row.
    raw = features.within_ticker_returns(prices.sort_values(["ticker", "date"]))
    assert raw.isna().sum() == 2


def test_crypto_returns_are_computed_on_the_seven_day_calendar_before_alignment():
    # Sat 01-04 and Sun 01-05 are present in the crypto price panel, so the
    # Monday return must be measured against SUNDAY's close, not Friday's.
    crypto = pd.DataFrame({
        "ticker": ["BTC-USD"] * 4,
        "date": pd.to_datetime(["2020-01-03", "2020-01-04", "2020-01-05", "2020-01-06"]),
        "adjClose": [100.0, 110.0, 120.0, 132.0],
    })
    cr_ret = features.daily_returns(crypto)
    assert len(cr_ret) == 3
    monday = cr_ret.loc[cr_ret["date"] == pd.Timestamp("2020-01-06"), "return"].iloc[0]
    assert np.isclose(monday, 132.0 / 120.0 - 1.0)

    equity = pd.DataFrame({
        "ticker": ["AAA"] * 3,
        "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]),
        "adjClose": [10.0, 10.5, 10.0],
    })
    combined = features.build_combined_panel(features.daily_returns(equity), cr_ret)

    # The pre-computed Sunday-to-Monday return survives the alignment
    # unchanged. Had prices been merged first and differenced after, Monday
    # would read 132/100 - 1 = 0.32 (the whole weekend lumped into one day).
    assert np.isclose(combined.loc[pd.Timestamp("2020-01-06"), "BTC-USD"], 132.0 / 120.0 - 1.0)
    assert not np.isclose(combined.loc[pd.Timestamp("2020-01-06"), "BTC-USD"], 0.32)


def test_build_combined_panel_does_not_difference_its_inputs():
    eq_returns = pd.DataFrame({
        "ticker": ["AAA", "AAA"],
        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
        "return": [0.01, -0.02],
    })
    cr_returns = pd.DataFrame({
        "ticker": ["BTC-USD"],
        "date": pd.to_datetime(["2020-01-02"]),
        "return": [0.05],
    })
    combined = features.build_combined_panel(eq_returns, cr_returns)
    assert np.isclose(combined.loc[pd.Timestamp("2020-01-02"), "AAA"], 0.01)
    assert np.isclose(combined.loc[pd.Timestamp("2020-01-02"), "BTC-USD"], 0.05)


# ---------------------------------------------------------------------------
# The combined panel lives on the equity calendar
# ---------------------------------------------------------------------------

def test_combined_panel_uses_the_equity_trading_calendar():
    eq_returns = pd.DataFrame({
        "ticker": ["AAA"] * 3,
        "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]),  # Thu, Fri, Mon
        "return": [0.01, 0.02, 0.03],
    })
    cr_returns = pd.DataFrame({
        "ticker": ["BTC-USD"] * 5,
        "date": pd.to_datetime([
            "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05", "2020-01-06",
        ]),
        "return": [0.10, 0.11, 0.99, 0.98, 0.12],
    })
    combined = features.build_combined_panel(eq_returns, cr_returns)

    assert list(combined.index) == list(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))
    # Weekend-only crypto rows never become rows in the combined panel.
    assert pd.Timestamp("2020-01-04") not in combined.index
    assert pd.Timestamp("2020-01-05") not in combined.index
    # ...and the crypto-only panel keeps all 5 of its dates.
    assert len(features.to_wide(cr_returns)) == 5


def test_combined_panel_marks_missing_crypto_dates_as_nan():
    eq_returns = pd.DataFrame({
        "ticker": ["AAA", "AAA"],
        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
        "return": [0.01, 0.02],
    })
    cr_returns = pd.DataFrame({
        "ticker": ["BTC-USD"],
        "date": pd.to_datetime(["2020-01-02"]),
        "return": [0.10],
    })
    combined = features.build_combined_panel(eq_returns, cr_returns)
    assert pd.isna(combined.loc[pd.Timestamp("2020-01-03"), "BTC-USD"])


def test_annualisation_factors_stay_calendar_specific():
    assert features.EQUITY_ANN_FACTOR == 252
    assert features.CRYPTO_ANN_FACTOR == 365


# ---------------------------------------------------------------------------
# Headline alignment
# ---------------------------------------------------------------------------

TRADING_DATES = pd.DatetimeIndex(pd.to_datetime(
    ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
))  # Thu, Fri, (weekend), Mon, Tue


def _headlines(rows):
    return pd.DataFrame(
        rows,
        columns=["date", "date_published_utc", "ticker", "sector", "title", "url", "publisher"],
    )


def test_weekend_headlines_map_to_the_next_equity_trading_day():
    headlines = _headlines([
        [pd.Timestamp("2020-01-04"), pd.Timestamp("2020-01-04", tz="UTC"),
         "AAA", "Tech", "Saturday headline", "u", "p"],
        [pd.Timestamp("2020-01-05"), pd.Timestamp("2020-01-05", tz="UTC"),
         "AAA", "Tech", "Sunday headline", "u", "p"],
    ])
    aligned, report = features.assemble_headline_panel(headlines, TRADING_DATES)

    assert (aligned["trading_date"] == pd.Timestamp("2020-01-06")).all()
    assert report["forward_mapped_assignments"] == 2
    assert report["same_day_assignments"] == 0


def test_trading_day_headlines_map_to_the_same_day():
    headlines = _headlines([
        [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-03", tz="UTC"),
         "AAA", "Tech", "Friday headline", "u", "p"],
    ])
    aligned, report = features.assemble_headline_panel(headlines, TRADING_DATES)
    assert aligned.loc[0, "trading_date"] == pd.Timestamp("2020-01-03")
    assert report["same_day_assignments"] == 1


def test_headline_before_first_trading_day_maps_forward_to_it():
    headlines = _headlines([
        [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01", tz="UTC"),
         "AAA", "Tech", "New Year headline", "u", "p"],
    ])
    aligned, report = features.assemble_headline_panel(headlines, TRADING_DATES)
    assert aligned.loc[0, "trading_date"] == pd.Timestamp("2020-01-02")
    assert report["first_equity_trading_date"] == "2020-01-02"


def test_headlines_after_the_last_trading_day_are_counted_not_hidden():
    headlines = _headlines([
        [pd.Timestamp("2020-01-07"), pd.Timestamp("2020-01-07", tz="UTC"),
         "AAA", "Tech", "Last trading day", "u", "p"],
        [pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-08", tz="UTC"),
         "AAA", "Tech", "After the sample", "u", "p"],
    ])
    aligned, report = features.assemble_headline_panel(headlines, TRADING_DATES)
    assert len(aligned) == 1
    assert report["unassignable_headlines"] == 1
    assert report["input_headlines"] == 2


def test_original_headline_text_and_metadata_are_preserved():
    title = "NVDA's Q3 Beat: 'Stunning' Demand -- Shares SURGE 24%!"
    published = pd.Timestamp("2020-01-04 14:37:00", tz="UTC")
    headlines = _headlines([
        [pd.Timestamp("2020-01-04"), published, "NVDA", "Tech", title, "http://x", "Reuters"],
    ])
    aligned, _ = features.assemble_headline_panel(headlines, TRADING_DATES)
    row = aligned.loc[0]

    assert row["title"] == title  # casing and punctuation untouched
    assert row["ticker"] == "NVDA"
    assert row["sector"] == "Tech"
    assert row["url"] == "http://x"
    assert row["publisher"] == "Reuters"
    assert row["date"] == pd.Timestamp("2020-01-04")       # original calendar date
    assert row["date_published_utc"] == published          # original timestamp
    assert row["trading_date"] == pd.Timestamp("2020-01-06")


def test_alignment_rejects_bad_calendars_and_tz_aware_headlines():
    headlines = _headlines([
        [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-03", tz="UTC"),
         "AAA", "Tech", "t", "u", "p"],
    ])
    with pytest.raises(ValueError):
        features.assemble_headline_panel(headlines, pd.DatetimeIndex([]))
    with pytest.raises(ValueError):
        features.assemble_headline_panel(
            headlines, pd.DatetimeIndex(pd.to_datetime(["2020-01-06", "2020-01-02"]))
        )
    with pytest.raises(ValueError):
        features.assemble_headline_panel(
            headlines, pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-02"]))
        )
    tz_aware = headlines.assign(date=headlines["date"].dt.tz_localize("UTC"))
    with pytest.raises(ValueError):
        features.assemble_headline_panel(tz_aware, TRADING_DATES)


def test_trading_calendar_is_sorted_unique_price_dates():
    prices = pd.DataFrame({
        "ticker": ["AAA", "BBB", "AAA", "BBB"],
        "date": pd.to_datetime(["2020-01-03", "2020-01-03", "2020-01-02", "2020-01-02"]),
        "adjClose": [1.0, 2.0, 3.0, 4.0],
    })
    calendar = features.trading_calendar(prices)
    assert list(calendar) == list(pd.to_datetime(["2020-01-02", "2020-01-03"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
