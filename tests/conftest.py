"""Shared synthetic datasets for the Part B tests.

The three hosted loaders are monkeypatched with small hand-built frames shaped
like the real files, so every test in tests/ runs offline and deterministically.
The synthetic data deliberately contains one of each trap the pipeline must
handle: rows outside the analysis window, a duplicate ticker-date, a genuine
extreme return, weekend crypto observations, a tz-aware intraday headline, an
exact duplicate headline, and two different headlines on the same ticker-date.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import etl

RAW_TITLE = "AAA's Q4 Beat: 'Stunning' Demand -- Shares SURGE 24%!"


def raw_equities() -> pd.DataFrame:
    rows = [
        # ticker, date, adjClose, sector
        ("AAA", "2019-12-31", 90.0, "Tech"),        # before the window
        ("AAA", "2020-01-02", 100.0, "Tech"),
        ("AAA", "2020-01-03", 101.0, "Tech"),
        ("AAA", "2020-01-03", 101.0, "Tech"),       # duplicate ticker-date
        ("AAA", "2020-01-06", 200.0, "Tech"),       # +98% - genuine extreme
        ("BBB", "2020-01-02", 50.0, "Energy"),
        ("BBB", "2020-01-03", 51.0, "Energy"),
        ("BBB", "2020-01-06", 52.0, "Energy"),
        ("BBB", "2024-01-01", 60.0, "Energy"),      # after the window
    ]
    df = pd.DataFrame(rows, columns=["ticker", "date", "adjClose", "sector"])
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df["adjClose"]
    df["volume"] = 1_000
    return df


def raw_crypto() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", "2020-01-07", freq="D")   # includes the weekend
    df = pd.DataFrame({
        "ticker": ["BTC-USD"] * len(dates),
        "date": dates,
        "adjClose": np.linspace(100.0, 130.0, len(dates)),
    })
    stray = pd.DataFrame({
        "ticker": ["BTC-USD"],
        "date": [pd.Timestamp("2024-01-01")],
        "adjClose": [200.0],
    })
    df = pd.concat([df, stray], ignore_index=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df["adjClose"]
    df["volume"] = 500
    return df


def raw_headlines() -> pd.DataFrame:
    rows = [
        # date (UTC, tz-aware), ticker, sector, title
        ("2019-12-30 00:00:00", "AAA", "Tech", "Before the window"),
        ("2020-01-02 00:00:00", "AAA", "Tech", RAW_TITLE),
        ("2020-01-02 00:00:00", "AAA", "Tech", RAW_TITLE),          # exact duplicate
        ("2020-01-02 00:00:00", "AAA", "Tech", "A different headline, same day"),
        ("2020-01-02 14:37:00", "BBB", "Energy", "Intraday on a trading day"),
        ("2020-01-04 00:00:00", "BBB", "Energy", "Saturday headline"),
        ("2024-01-02 00:00:00", "AAA", "Tech", "After the window"),
    ]
    df = pd.DataFrame(rows, columns=["date", "ticker", "sector", "title"])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize("UTC")
    df["url"] = "http://example.test"
    df["publisher"] = ["Reuters", "", "", "AP", None, "AP", "AP"]
    return df[["date", "ticker", "sector", "title", "url", "publisher"]]


def raw_equities_with_gap() -> pd.DataFrame:
    """Equity panel with one ticker-level gap and one market-wide closure.

    Observed equity calendar = {01-02, 01-03, 01-07}. BBB has no 01-03 row, so
    that is a genuine ticker-level gap. 01-06 (a Monday) is absent for every
    ticker, so it is a common non-observed weekday, not a ticker-level gap.
    """
    rows = [
        ("AAA", "2020-01-02", 100.0, "Tech"),
        ("AAA", "2020-01-03", 101.0, "Tech"),
        ("AAA", "2020-01-07", 102.0, "Tech"),
        ("BBB", "2020-01-02", 50.0, "Energy"),
        ("BBB", "2020-01-07", 52.0, "Energy"),
    ]
    df = pd.DataFrame(rows, columns=["ticker", "date", "adjClose", "sector"])
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df["adjClose"]
    df["volume"] = 1_000
    return df


def raw_crypto_with_gap() -> pd.DataFrame:
    """Crypto panel missing 2020-01-05 (a Sunday) - a genuine gap on a 7-day calendar."""
    df = raw_crypto()
    return df[df["date"] != pd.Timestamp("2020-01-05")].reset_index(drop=True)


@pytest.fixture
def patched_loaders_with_gaps(monkeypatch):
    """Same as `patched_loaders`, but the two price panels carry missing dates."""
    monkeypatch.setattr(etl.data_access, "load_equity_prices", raw_equities_with_gap)
    monkeypatch.setattr(etl.data_access, "load_crypto_prices", raw_crypto_with_gap)
    monkeypatch.setattr(etl.data_access, "load_news_headlines", raw_headlines)


@pytest.fixture
def raw_title() -> str:
    """The one synthetic headline carrying casing, punctuation, and an apostrophe."""
    return RAW_TITLE


@pytest.fixture
def patched_loaders(monkeypatch):
    """Point src.data_access's three loaders at the synthetic frames."""
    monkeypatch.setattr(etl.data_access, "load_equity_prices", raw_equities)
    monkeypatch.setattr(etl.data_access, "load_crypto_prices", raw_crypto)
    monkeypatch.setattr(etl.data_access, "load_news_headlines", raw_headlines)
