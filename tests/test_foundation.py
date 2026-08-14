"""End-to-end assembly invariants for src/foundation.py.

Runs the whole Station 1 -> Station 2 chain on the synthetic datasets from
tests/conftest.py, so no network or hosted data is involved.

    python -m pytest -q tests/test_foundation.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import foundation


@pytest.fixture
def data(patched_loaders):
    return foundation.build_data_foundation()


def test_combined_panel_sits_on_the_equity_return_calendar(data):
    equity_return_dates = pd.DatetimeIndex(data.equity_returns["date"].unique()).sort_values()
    assert list(data.combined_returns.index) == list(equity_return_dates)

    # One date shorter than the equity PRICE calendar - the first return needs
    # two prices.
    assert len(data.combined_returns) == len(data.equity_trading_calendar) - 1

    # No crypto-only date (the weekend) leaked in.
    assert pd.Timestamp("2020-01-04") not in data.combined_returns.index
    assert pd.Timestamp("2020-01-05") not in data.combined_returns.index


def test_crypto_only_panel_keeps_every_calendar_day(data):
    # 7 calendar days of prices -> 6 returns, weekend included.
    assert len(data.crypto_returns_wide) == 6
    assert pd.Timestamp("2020-01-04") in data.crypto_returns_wide.index
    assert pd.Timestamp("2020-01-05") in data.crypto_returns_wide.index


def test_crypto_returns_in_the_combined_panel_were_computed_before_alignment(data):
    # Monday's crypto return in the combined panel must equal the return
    # computed on the 7-day calendar (Sunday -> Monday), not a Friday -> Monday
    # difference of price levels.
    monday = pd.Timestamp("2020-01-06")
    on_crypto_calendar = data.crypto_returns_wide.loc[monday, "BTC-USD"]
    in_combined = data.combined_returns.loc[monday, "BTC-USD"]
    assert np.isclose(in_combined, on_crypto_calendar)


def test_asset_classes_and_annualisation_factors_stay_distinguishable(data):
    assert data.equity_tickers == ["AAA", "BBB"]
    assert data.crypto_tickers == ["BTC-USD"]
    assert data.annualisation_factor(foundation.EQUITY) == 252
    assert data.annualisation_factor(foundation.CRYPTO) == 365
    with pytest.raises(ValueError):
        data.annualisation_factor("commodities")


def test_sector_information_is_available_for_the_equities(data):
    assert data.sector_map.to_dict() == {"AAA": "Tech", "BBB": "Energy"}


def test_headline_panel_is_aligned_and_keeps_its_source_fields(data):
    assert {"date", "date_published_utc", "ticker", "sector", "title", "url",
            "publisher", "trading_date"}.issubset(data.headline_panel.columns)

    saturday = data.headline_panel[data.headline_panel["title"] == "Saturday headline"].iloc[0]
    assert saturday["date"] == pd.Timestamp("2020-01-04")
    assert saturday["trading_date"] == pd.Timestamp("2020-01-06")

    # Headlines align to the equity PRICE calendar, so 2020-01-02 is a valid
    # target even though it is not a return date.
    first_day = data.headline_panel[data.headline_panel["date"] == pd.Timestamp("2020-01-02")]
    assert (first_day["trading_date"] == pd.Timestamp("2020-01-02")).all()


def test_reports_cover_every_dataset(data):
    assert set(data.reports) == {
        "equity_prices", "crypto_prices", "news_headlines", "headline_alignment",
    }
    assert data.reports["headline_alignment"]["forward_mapped_assignments"] >= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
