"""Station 1 - ETL: load, window, and clean the three hosted datasets.

Part B reuses the Part A data foundation, so this module keeps only the
cleaning rules the funds and the sentiment model actually depend on:

  - one shared analysis window (2020-01-01 to 2023-12-31) applied to every
    dataset by a date-value filter, never a row-position cut;
  - prices unique by ticker+date, news exact duplicates removed on
    ticker+date+title (many different headlines per ticker-date are valid);
  - timezone-aware UTC headline dates normalised to tz-naive calendar days
    before any merge or trading-day alignment;
  - an extreme-return screen that FLAGS and KEEPS genuine extremes - no
    return observation is deleted, clipped, or winsorised here;
  - equity sector labels carried through, because the sentiment index is
    built per sector in Station 3.

Returns are computed in src/features.py (Station 2) on each asset's own
calendar. Nothing in this module scores sentiment or touches portfolios.
"""
from __future__ import annotations

import pandas as pd

from src import data_access, features

# One analysis window for every dataset. The raw crypto file carries 10 stray
# rows dated 2024-01-01, so the upper bound is a documented requirement, not a
# convenience.
SAMPLE_START = pd.Timestamp("2020-01-01")
SAMPLE_END = pd.Timestamp("2023-12-31")

# |daily return| above this is flagged for review and RETAINED.
EXTREME_RETURN_THRESHOLD = 0.50


def restrict_sample(
    df: pd.DataFrame,
    date_col: str = "date",
    start: pd.Timestamp = SAMPLE_START,
    end: pd.Timestamp = SAMPLE_END,
) -> pd.DataFrame:
    """Restrict `df` to the inclusive [start, end] analysis window.

    A date-value filter, so it is reproducible regardless of how many stray
    out-of-window rows the raw file happens to contain. `date_col` must
    already be tz-naive (see `to_tz_naive_calendar_day`).
    """
    if df[date_col].dt.tz is not None:
        raise ValueError(f"{date_col} must be tz-naive before windowing")
    mask = (df[date_col] >= start) & (df[date_col] <= end)
    return df.loc[mask].copy()


def to_tz_naive(dates: pd.Series) -> pd.Series:
    """Drop the timezone via an explicit UTC conversion, keeping the resolution.

    Converting to UTC first means a tz-aware series is always interpreted in
    one stated zone instead of having whatever offset it carried silently
    discarded.
    """
    if dates.dt.tz is not None:
        return dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return dates


def to_tz_naive_calendar_day(dates: pd.Series) -> pd.Series:
    """Normalise a possibly tz-aware date series to tz-naive calendar days.

    Two separate steps, both needed before headlines can meet price dates:

    1. Timezone: convert to UTC and then drop the offset, so a tz-aware
       series is always interpreted in one explicit zone rather than having
       its offset silently discarded at whatever zone it happened to carry.
    2. Resolution: floor to midnight. 575 raw headlines carry an intraday UTC
       time; 400 of those fall on days the equity market traded. Aligning on
       the raw timestamp would push each of them to the NEXT trading day,
       because a 14:30 timestamp sorts after that same day's midnight trading
       date. Flooring keeps a headline published during a trading session on
       that session's date.

    The original timestamp is not lost - `load_clean_headlines` keeps it in
    `date_published_utc`.
    """
    return to_tz_naive(dates).dt.normalize()


def _ticker_date_gaps(
    df: pd.DataFrame,
    expected_calendar: pd.DatetimeIndex,
) -> tuple[int, dict[str, int]]:
    """Count, per ticker, the expected dates that ticker has no observation for.

    Audit only. Nothing is filled, interpolated, forward-filled, or deleted -
    an absent observation stays absent, and the return series simply measures
    the move to that ticker's next observed price.
    """
    gaps: dict[str, int] = {}
    for ticker, group in df.groupby("ticker"):
        missing = expected_calendar.difference(pd.DatetimeIndex(group["date"]))
        if len(missing):
            gaps[ticker] = len(missing)
    return int(sum(gaps.values())), gaps


def _clean_price_panel(
    df: pd.DataFrame,
    dataset: str,
    calendar_basis: str,
    price_col: str = "adjClose",
) -> tuple[pd.DataFrame, dict]:
    """Shared price cleaning for both asset classes (they differ only in calendar).

    Deduplicates on ticker+date, audits per-ticker missing dates against the
    calendar the asset class is supposed to trade on, screens extreme returns
    without deleting them, and returns the panel sorted by ticker then date
    with a `daily_return` column attached for the screen's audit trail.

    `calendar_basis` selects the reference calendar for the missing-date audit:

    - "observed": the union of dates observed across all tickers. Correct for
      equities, where the market itself is closed on weekends and holidays -
      those dates are absent for everyone and are not ticker-level gaps.
    - "calendar_day": every calendar day from the cleaned sample's first to
      last date. Correct for crypto, which trades 7 days a week, so any absent
      day is a genuine gap.
    """
    report: dict = {"dataset": dataset, "rows_raw": len(df)}

    df = restrict_sample(df)
    report["rows_removed_outside_window"] = report["rows_raw"] - len(df)
    report["sample_window"] = (str(SAMPLE_START.date()), str(SAMPLE_END.date()))

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Prices must be unique by ticker+date (unlike news - see load_clean_headlines).
    report["duplicate_rows_in_groups"] = int(
        df.duplicated(subset=["ticker", "date"], keep=False).sum()
    )
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=["ticker", "date"], keep="first")
    report["duplicate_rows_removed"] = rows_before_dedup - len(df)

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    report["missing_price_rows"] = int(df[price_col].isna().sum())

    # Missing-date audit: a date the asset class was trading on, but for which
    # THIS ticker has no row. Reported, never repaired.
    observed_calendar = pd.DatetimeIndex(df["date"].unique()).sort_values()
    if calendar_basis == "observed":
        expected_calendar = observed_calendar
    elif calendar_basis == "calendar_day":
        expected_calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    else:
        raise ValueError(f"unknown calendar_basis: {calendar_basis!r}")

    missing_total, missing_by_ticker = _ticker_date_gaps(df, expected_calendar)
    report["expected_calendar_basis"] = calendar_basis
    report["expected_calendar_dates"] = len(expected_calendar)
    report["genuine_missing_ticker_date_obs"] = missing_total
    report["tickers_with_genuine_gaps"] = missing_by_ticker
    report["missing_dates_action"] = (
        "audited and reported only; no observation filled, interpolated, or deleted"
    )

    # Extreme-return screen: flag, count, KEEP. The 2020 COVID drawdown and
    # the 2021 crypto moves are real events; deleting them would understate
    # the risk the funds are optimised against.
    df["daily_return"] = features.within_ticker_returns(df, price_col=price_col)
    extreme_mask = df["daily_return"].abs() > EXTREME_RETURN_THRESHOLD
    report["extreme_return_threshold"] = EXTREME_RETURN_THRESHOLD
    report["extreme_returns_flagged"] = int(extreme_mask.sum())
    report["extreme_returns_removed"] = 0
    report["extreme_returns_retained"] = True

    report["rows_final"] = len(df)
    report["tickers"] = int(df["ticker"].nunique())
    report["date_span"] = (str(df["date"].min().date()), str(df["date"].max().date()))
    report["observed_dates"] = int(df["date"].nunique())
    return df, report


def load_clean_equities() -> tuple[pd.DataFrame, dict]:
    """Clean equity price panel on the equity trading calendar (~252 days/yr).

    Keeps `sector`, which Station 3 needs to build the sector sentiment index
    and any sector-level fund constraint.

    Two different things are counted separately, because conflating them would
    turn every market closure into a fake data error:

    - `genuine_missing_ticker_date_obs`: dates in the OBSERVED equity calendar
      that a specific ticker has no row for.
    - `common_non_observed_weekdays`: weekdays absent for every ticker,
      compared against a generic Monday-to-Friday range only. These are
      consistent with market closures but are NOT verified against an official
      exchange calendar, so they are never labelled as holidays.
    """
    df, report = _clean_price_panel(
        data_access.load_equity_prices(), "equity_prices", calendar_basis="observed"
    )
    report["sectors"] = int(df["sector"].nunique())

    observed_calendar = pd.DatetimeIndex(df["date"].unique()).sort_values()
    weekday_reference = pd.bdate_range(df["date"].min(), df["date"].max())
    non_observed_weekdays = weekday_reference.difference(observed_calendar)
    report["common_non_observed_weekdays"] = len(non_observed_weekdays)
    report["common_non_observed_weekdays_sample"] = [
        str(d.date()) for d in non_observed_weekdays[:5]
    ]
    report["common_non_observed_weekdays_label"] = (
        "weekdays absent for every ticker, consistent with market closures; not "
        "verified against an official exchange calendar and not a ticker-level gap"
    )
    return df, report


def load_clean_crypto() -> tuple[pd.DataFrame, dict]:
    """Clean crypto price panel on the FULL 7-day calendar (365 days/yr).

    The 7-day calendar is retained deliberately: crypto-only funds are
    backtested on it, and crypto returns must be computed here before any
    alignment to equity trading dates.

    Because crypto trades every day, the missing-date audit compares each coin
    against EVERY calendar day between the cleaned sample's first and last
    date - there is no closure to excuse an absent day.
    """
    return _clean_price_panel(
        data_access.load_crypto_prices(), "crypto_prices", calendar_basis="calendar_day"
    )


def load_clean_headlines() -> tuple[pd.DataFrame, dict]:
    """Clean headline panel: windowed, tz-normalised, exact duplicates removed.

    Text handling: `title` is never lowercased, stripped of punctuation, or
    otherwise touched. VADER (Station 3) reads casing and punctuation as
    intensity signals, so the raw string has to survive the whole pipeline.

    Columns out: date (tz-naive calendar day), date_published_utc (the
    original timestamp), ticker, sector, title, url, publisher.
    """
    df = data_access.load_news_headlines()
    report: dict = {"dataset": "news_headlines", "rows_raw": len(df)}

    raw_dates = df["date"]
    report["raw_date_dtype"] = str(raw_dates.dtype)
    report["raw_date_timezone"] = str(raw_dates.dt.tz)

    # Preserve the publication timestamp before normalising the merge key.
    naive_timestamp = to_tz_naive(raw_dates)
    calendar_day = naive_timestamp.dt.normalize()
    report["rows_with_intraday_timestamp"] = int((naive_timestamp != calendar_day).sum())
    df = df.assign(date_published_utc=raw_dates, date=calendar_day)

    df = restrict_sample(df)
    report["rows_removed_outside_window"] = report["rows_raw"] - len(df)
    report["sample_window"] = (str(SAMPLE_START.date()), str(SAMPLE_END.date()))

    # Many DIFFERENT headlines per ticker-date is normal, so a ticker-date
    # duplicate check would flag almost every row. Exact duplicates are
    # repeats of ticker + date + title.
    dup_keys = ["ticker", "date", "title"]
    report["duplicate_check_keys"] = dup_keys
    report["rows_in_duplicate_groups"] = int(
        df.duplicated(subset=dup_keys, keep=False).sum()
    )
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=dup_keys, keep="first")
    report["duplicate_rows_removed"] = rows_before_dedup - len(df)

    df = (df[["date", "date_published_utc", "ticker", "sector", "title", "url", "publisher"]]
          .sort_values(["date", "ticker"])
          .reset_index(drop=True))

    # Measured on the final cleaned panel, so the number describes the data the
    # sentiment model actually reads. No row is dropped for a blank publisher.
    publisher_missing = df["publisher"].isna() | (
        df["publisher"].astype(str).str.strip() == ""
    )
    report["publisher_missing_rows"] = int(publisher_missing.sum())
    report["publisher_missing_pct"] = round(float(publisher_missing.mean() * 100), 2)

    report["rows_final"] = len(df)
    report["tickers"] = int(df["ticker"].nunique())
    report["sectors"] = int(df["sector"].nunique())
    report["date_span"] = (str(df["date"].min().date()), str(df["date"].max().date()))
    return df, report


def sector_map(equity_prices: pd.DataFrame) -> pd.Series:
    """Ticker -> sector, from the cleaned equity panel (one row per ticker)."""
    pairs = equity_prices[["ticker", "sector"]].drop_duplicates()
    if pairs["ticker"].duplicated().any():
        raise ValueError("a ticker maps to more than one sector in the equity panel")
    return pairs.set_index("ticker")["sector"].sort_index()


__all__ = [
    "EXTREME_RETURN_THRESHOLD",
    "SAMPLE_END",
    "SAMPLE_START",
    "load_clean_crypto",
    "load_clean_equities",
    "load_clean_headlines",
    "restrict_sample",
    "sector_map",
    "to_tz_naive",
    "to_tz_naive_calendar_day",
]
