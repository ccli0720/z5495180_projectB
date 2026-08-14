"""Station 2 - features: returns and headline text assembly.

The rule this module exists to enforce: returns are computed WITHIN ticker, on
each asset's own calendar, BEFORE any calendar is combined. Merging equity and
crypto price levels first and differencing afterwards would manufacture
returns across the weekend gap, which is the single most expensive error in
this pipeline.

What Station 3 consumes from here:
  - `daily_returns` -> long [ticker, date, return] per asset class;
  - `to_wide` -> date x ticker matrices for the optimiser;
  - `build_combined_panel` -> the equity-calendar equity+crypto panel;
  - `assemble_headline_panel` -> headlines mapped to the trading day the
    market can first act on, raw text intact.

Scoring the text and lagging the signal are Station 3 (src/sentiment.py), not
here.
"""
from __future__ import annotations

import pandas as pd

# Annualisation factors belong with the calendar they describe, so the two are
# never mixed up downstream: equities trade ~252 days/yr, crypto 365.
EQUITY_ANN_FACTOR = 252
CRYPTO_ANN_FACTOR = 365


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def within_ticker_returns(prices: pd.DataFrame, price_col: str = "adjClose") -> pd.Series:
    """Simple daily returns, computed strictly within ticker.

    r_t = P_t / P_{t-1} - 1, where P_{t-1} is the previous observation FOR
    THAT TICKER. Returned aligned to `prices`' own index, so the first
    observation of every ticker is NaN - a first-day return does not exist,
    and filling it with 0 would inject a fake flat day into the covariance.

    `prices` must be sorted by ticker then date; callers that build panels
    (`daily_returns`) sort first. Uses adjClose by default so splits and
    dividends do not appear as price jumps.
    """
    missing = {"ticker", price_col} - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required column(s): {sorted(missing)}")
    return prices.groupby("ticker")[price_col].pct_change()


def daily_returns(prices: pd.DataFrame, price_col: str = "adjClose") -> pd.DataFrame:
    """Long-format daily returns [ticker, date, return] on the input calendar.

    This function never merges calendars: it computes returns inside whatever
    calendar `prices` already uses (equity trading days, or the crypto 7-day
    calendar). Each ticker contributes one fewer row than its price panel,
    because the first return per ticker is dropped rather than imputed.
    """
    prices = prices.sort_values(["ticker", "date"]).copy()
    prices["return"] = within_ticker_returns(prices, price_col=price_col)
    out = prices[["ticker", "date", "return"]].dropna(subset=["return"])
    return out.reset_index(drop=True)


def to_wide(returns_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot long returns to a date x ticker matrix (the optimiser's input shape)."""
    wide = returns_long.pivot(index="date", columns="ticker", values="return")
    wide.index.name = "date"
    wide.columns.name = "ticker"
    return wide.sort_index()


def build_combined_panel(
    eq_returns: pd.DataFrame,
    crypto_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Left-align already-computed crypto returns onto the equity return calendar.

    Inputs must already BE returns. The function pivots both to wide and does
    `eq_wide.join(cr_wide, how="left")`, so the equity return dates are the
    anchor and the row count equals the number of equity return dates. Crypto
    weekend and holiday returns never become rows: a fund that rebalances on
    equity trading days could not have acted on them. Those observations are
    not lost to the project - the crypto-only fund runs on the full 7-day
    crypto panel, which this function leaves untouched.

    Crypto columns are NaN on any equity date with no matching crypto
    observation.
    """
    combined = to_wide(eq_returns).join(to_wide(crypto_returns), how="left")
    combined.index.name = "date"
    combined.columns.name = "ticker"
    return combined


def trading_calendar(prices: pd.DataFrame, date_col: str = "date") -> pd.DatetimeIndex:
    """Sorted, unique observed dates of a price panel.

    For equities this is the PRICE calendar, which is one date longer than the
    equity RETURN calendar. Headlines align to the price calendar so the very
    first trading day stays a valid target; returns-based work uses the return
    calendar. Keeping the two apart is deliberate.
    """
    return pd.DatetimeIndex(prices[date_col].unique()).sort_values()


# ---------------------------------------------------------------------------
# Text assembly
# ---------------------------------------------------------------------------

def assemble_headline_panel(
    headlines: pd.DataFrame,
    equity_trading_dates: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, dict]:
    """Map every headline to the equity trading day the market can first act on.

    For headline date d, `trading_date` is the smallest trading date >= d,
    found with `searchsorted(d, side="left")` - the vectorised equivalent of
    `merge_asof(direction="forward")`. A headline dated on a trading day maps
    to itself; a Saturday or Sunday headline maps to the following Monday (or
    the next open day). A headline dated after the last trading date has no
    valid target: those rows are excluded and counted, not silently dropped.

    Every input column passes through unchanged - `title` keeps its original
    casing and punctuation, and `date_published_utc` keeps the original
    publication timestamp alongside the derived `trading_date`.

    Both `headlines["date"]` and `equity_trading_dates` must be tz-naive;
    normalising the timezone is an ETL step (`src/etl.py`).
    """
    trading_dates = pd.DatetimeIndex(equity_trading_dates)
    if len(trading_dates) == 0:
        raise ValueError("equity_trading_dates must not be empty")
    if trading_dates.tz is not None:
        raise ValueError("equity_trading_dates must be tz-naive")
    if not trading_dates.is_monotonic_increasing:
        raise ValueError("equity_trading_dates must be sorted in increasing order")
    if trading_dates.has_duplicates:
        raise ValueError("equity_trading_dates must contain unique dates")
    if headlines["date"].dt.tz is not None:
        raise ValueError("headline dates must be tz-naive before alignment")

    df = headlines.copy()
    positions = trading_dates.searchsorted(df["date"], side="left")
    unassignable_mask = positions >= len(trading_dates)
    aligned_mask = ~unassignable_mask

    mapped = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    mapped.loc[aligned_mask] = trading_dates[positions[aligned_mask]]
    df["trading_date"] = mapped

    same_day_mask = aligned_mask & (df["date"] == df["trading_date"])
    report = {
        "input_headlines": len(df),
        "aligned_headlines": int(aligned_mask.sum()),
        "unassignable_headlines": int(unassignable_mask.sum()),
        "same_day_assignments": int(same_day_mask.sum()),
        "forward_mapped_assignments": int((aligned_mask & ~same_day_mask).sum()),
        "first_equity_trading_date": str(trading_dates.min().date()),
        "last_equity_trading_date": str(trading_dates.max().date()),
    }

    aligned = df.loc[aligned_mask].reset_index(drop=True)
    return aligned, report


__all__ = [
    "CRYPTO_ANN_FACTOR",
    "EQUITY_ANN_FACTOR",
    "assemble_headline_panel",
    "build_combined_panel",
    "daily_returns",
    "to_wide",
    "trading_calendar",
    "within_ticker_returns",
]
