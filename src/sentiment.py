"""Station 3 - the standalone VADER sector sentiment index.

Four steps, each a separate function so the aggregation choices stay auditable:

1. `score_headlines`      - one VADER compound score per aligned headline.
2. `ticker_day_sentiment` - average the headlines within a ticker-day.
3. `complete_ticker_day_grid` - reindex onto every equity trading date x ticker.
4. `sector_sentiment_index`   - equal-weight the tickers inside each sector, and
   lag the signal by one observed trading date.

Text handling: the raw `title` reaches VADER untouched. VADER reads casing
("SURGE" scores harder than "surge"), punctuation ("!" amplifies), and negation
("not good" is negative), so lowercasing, stripping punctuation, or removing
stop words would destroy signal the model is built to use. Part A's descriptive
token counts needed the opposite treatment; that preprocessing is not used here.

Aggregation order matters and is fixed: headlines -> ticker-day -> sector. A
sector index built by averaging headlines directly would let one heavily covered
ticker (NVDA on an earnings day) speak for its whole sector.

No-news ticker-days are filled with neutral 0 for this baseline, so every ticker
carries equal weight in its sector every day. That choice dilutes sparse sectors
towards zero rather than letting a single covered name define them - the
`has_news` flag and `coverage_rate` column are what separate "scored neutral"
from "nothing was published", and a zero must never be read as "no information"
without them.

Look-ahead: `lagged_sentiment_index` at date t is the raw index from the
PREVIOUS observed equity trading date. A Saturday headline and a Monday headline
both align to Monday, so both first become tradable on Tuesday.

VADER's lexicon is a one-time build-step download; this module never calls
`nltk.download` (the deployed app must read precomputed artifacts, not score
text).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPOUND_COLUMN = "compound"
SENTIMENT_BOUNDS = (-1.0, 1.0)
NEUTRAL_FILL = 0.0

VADER_SETUP_COMMAND = (
    "python -c \"import nltk; nltk.download('vader_lexicon')\""
)
NEUTRAL_FILL_NOTE = (
    "ticker-days with no headline are filled with a neutral 0 so every ticker in a sector "
    "carries equal weight every day; this dilutes sparsely covered sectors towards zero, so "
    "read a 0 together with has_news and coverage_rate - it is not evidence of 'no information'"
)
LAG_NOTE = (
    "lagged_sentiment_index at date t is the raw index from the previous observed equity "
    "trading date within the sector, so Saturday and Monday headlines - both aligned to "
    "Monday - are first usable on Tuesday"
)

SECTOR_INDEX_COLUMNS = [
    "date", "sector", "raw_sentiment_index", "lagged_sentiment_index",
    "headline_count", "tickers_with_news", "total_tickers", "coverage_rate",
]


# ---------------------------------------------------------------------------
# 1. Headline scoring
# ---------------------------------------------------------------------------

def load_vader_analyser():
    """Return a `SentimentIntensityAnalyzer`, or raise with the exact setup command.

    Deliberately never calls `nltk.download`: fetching a corpus is a build step
    the student runs once, not something a scoring function - or the deployed
    app - should do behind the user's back.
    """
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
    except ImportError as exc:
        raise RuntimeError(
            "nltk is not installed, so VADER cannot score the headlines. Install the "
            "build dependencies with `pip install -r requirements-dev.txt`, then run the "
            f"one-time lexicon download: {VADER_SETUP_COMMAND}"
        ) from exc

    try:
        return SentimentIntensityAnalyzer()
    except LookupError as exc:
        raise RuntimeError(
            "The VADER lexicon is not available in this environment. Run this one-time "
            f"setup command and then re-run the build: {VADER_SETUP_COMMAND}"
        ) from exc


def score_headlines(headline_panel: pd.DataFrame, analyser=None) -> pd.DataFrame:
    """Score every aligned headline with VADER's compound score.

    `headline_panel` is `DataFoundation.headline_panel`: one row per cleaned,
    deduplicated headline, already aligned to the equity trading day it can
    first be acted on. The `title` string is passed to VADER exactly as stored -
    original casing, punctuation, and wording.

    Returns the identifying fields plus a `compound` column in [-1, 1]. Raises
    if any score is non-finite or out of range, so a broken lexicon cannot slip
    through into the index.
    """
    required = {"trading_date", "ticker", "sector", "title"}
    missing = required - set(headline_panel.columns)
    if missing:
        raise ValueError(f"headline panel is missing required column(s): {sorted(missing)}")

    analyser = analyser or load_vader_analyser()
    titles = headline_panel["title"]
    if titles.isna().any():
        raise ValueError("headline panel contains a missing title; cannot score it")

    scores = np.array([analyser.polarity_scores(str(title))["compound"] for title in titles])

    if not np.isfinite(scores).all():
        raise ValueError("VADER returned a non-finite compound score")
    low, high = SENTIMENT_BOUNDS
    if scores.size and (scores.min() < low or scores.max() > high):
        raise ValueError(
            f"VADER compound scores must lie in [{low}, {high}]; got "
            f"[{scores.min()!r}, {scores.max()!r}]"
        )

    keep = [c for c in ["trading_date", "date", "date_published_utc", "ticker", "sector",
                        "title", "publisher"] if c in headline_panel.columns]
    scored = headline_panel[keep].copy()
    scored[COMPOUND_COLUMN] = scores
    return scored.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Ticker-day aggregation
# ---------------------------------------------------------------------------

def ticker_day_sentiment(scored_headlines: pd.DataFrame) -> pd.DataFrame:
    """Average the compound scores within each (trading_date, ticker).

    This is the first of the two averaging steps, and it is what stops a ticker
    with 40 headlines from outvoting one with 2 inside its sector.

    Returns trading_date, ticker, sector, sentiment (mean compound),
    headline_count, and has_news - the flag that keeps a genuine VADER 0
    distinguishable from a day with nothing published.
    """
    required = {"trading_date", "ticker", "sector", COMPOUND_COLUMN}
    missing = required - set(scored_headlines.columns)
    if missing:
        raise ValueError(f"scored headlines missing required column(s): {sorted(missing)}")

    grouped = (
        scored_headlines
        .groupby(["trading_date", "ticker", "sector"], as_index=False)
        .agg(sentiment=(COMPOUND_COLUMN, "mean"), headline_count=(COMPOUND_COLUMN, "size"))
    )
    grouped["has_news"] = True
    return grouped.sort_values(["trading_date", "ticker"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Complete ticker x trading-day grid
# ---------------------------------------------------------------------------

def complete_ticker_day_grid(
    ticker_day: pd.DataFrame,
    equity_trading_calendar: pd.DatetimeIndex,
    sector_map: pd.Series,
) -> pd.DataFrame:
    """Reindex ticker-day sentiment onto every trading date x ticker combination.

    `equity_trading_calendar` is the full equity PRICE calendar (the same one
    headlines were aligned to, including the first price date), and `sector_map`
    is the fixed ticker -> sector mapping for all 50 equities. Missing
    combinations are filled with sentiment 0, headline_count 0, has_news False -
    see `NEUTRAL_FILL_NOTE` for why, and for how to read those zeros.

    Returns exactly `len(calendar) * len(sector_map)` rows.
    """
    calendar = pd.DatetimeIndex(equity_trading_calendar).sort_values().unique()
    if len(calendar) == 0:
        raise ValueError("equity_trading_calendar must not be empty")
    if sector_map.index.has_duplicates:
        raise ValueError("sector_map must have one row per ticker")

    tickers = pd.Index(sector_map.index, name="ticker").sort_values()
    unknown = sorted(set(ticker_day["ticker"]) - set(tickers))
    if unknown:
        raise ValueError(f"scored headlines reference tickers outside sector_map: {unknown}")
    off_calendar = sorted(set(ticker_day["trading_date"]) - set(calendar))
    if off_calendar:
        raise ValueError(
            f"{len(off_calendar)} trading_date value(s) are absent from the equity trading "
            f"calendar, e.g. {[str(pd.Timestamp(d).date()) for d in off_calendar[:3]]}"
        )

    full_index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(calendar, name="trading_date"), tickers]
    )
    grid = (
        ticker_day.set_index(["trading_date", "ticker"])[
            ["sentiment", "headline_count", "has_news"]
        ]
        .reindex(full_index)
    )
    grid["sentiment"] = grid["sentiment"].fillna(NEUTRAL_FILL)
    grid["headline_count"] = grid["headline_count"].fillna(0).astype(int)
    grid["has_news"] = grid["has_news"].fillna(False).astype(bool)

    grid = grid.reset_index()
    grid["sector"] = grid["ticker"].map(sector_map)
    if grid["sector"].isna().any():
        raise ValueError("sector_map does not cover every ticker in the grid")
    return grid[["trading_date", "ticker", "sector", "sentiment", "headline_count", "has_news"]]


# ---------------------------------------------------------------------------
# 4. Sector aggregation and the one-day lag
# ---------------------------------------------------------------------------

def sector_sentiment_index(complete_grid: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight the tickers inside each sector, then lag by one trading date.

    `raw_sentiment_index` is the unweighted mean of that sector's ticker-day
    sentiment scores on the aligned date, neutral-filled no-news tickers
    included - never a headline-count-weighted mean, and never weighted by how
    many headlines a sector produced.

    `lagged_sentiment_index` is that sector's raw index from the previous
    observed equity trading date (`groupby(sector).shift(1)` over
    date-sorted rows). The first date of each sector therefore has NaN: there is
    no earlier trading day, and substituting the same day's value would be
    exactly the look-ahead the lag exists to prevent.

    Coverage columns (`headline_count`, `tickers_with_news`, `total_tickers`,
    `coverage_rate`) travel with the index so a reader can tell a genuinely
    neutral day from an uncovered one.
    """
    required = {"trading_date", "ticker", "sector", "sentiment", "headline_count", "has_news"}
    missing = required - set(complete_grid.columns)
    if missing:
        raise ValueError(f"complete grid missing required column(s): {sorted(missing)}")
    if complete_grid.duplicated(["trading_date", "ticker"]).any():
        raise ValueError("complete grid has duplicate (trading_date, ticker) rows")

    index = (
        complete_grid
        .groupby(["trading_date", "sector"], as_index=False)
        .agg(
            raw_sentiment_index=("sentiment", "mean"),      # equal weight per ticker
            headline_count=("headline_count", "sum"),
            tickers_with_news=("has_news", "sum"),
            total_tickers=("ticker", "nunique"),
        )
    )
    index["tickers_with_news"] = index["tickers_with_news"].astype(int)
    index["coverage_rate"] = index["tickers_with_news"] / index["total_tickers"]

    index = index.rename(columns={"trading_date": "date"})
    index = index.sort_values(["sector", "date"])
    index["lagged_sentiment_index"] = index.groupby("sector")["raw_sentiment_index"].shift(1)

    index = index.sort_values(["date", "sector"]).reset_index(drop=True)
    return index[SECTOR_INDEX_COLUMNS]


def build_sector_sentiment_index(
    headline_panel: pd.DataFrame,
    equity_trading_calendar: pd.DatetimeIndex,
    sector_map: pd.Series,
    analyser=None,
) -> tuple[pd.DataFrame, dict]:
    """Run the four steps end to end and return the index plus diagnostics.

    Returns
    -------
    index : pd.DataFrame
        The `SECTOR_INDEX_COLUMNS` frame, sorted by date then sector.
    diagnostics : dict
        Scored-headline counts, the neutrality rate, ticker-day coverage, the
        sector and ticker structure, the date range, and the lag audit.
    """
    scored = score_headlines(headline_panel, analyser=analyser)
    ticker_day = ticker_day_sentiment(scored)
    grid = complete_ticker_day_grid(ticker_day, equity_trading_calendar, sector_map)
    index = sector_sentiment_index(grid)

    exact_zero = int((scored[COMPOUND_COLUMN] == 0.0).sum())
    with_news = int(grid["has_news"].sum())
    coverage = index["coverage_rate"]
    diagnostics = {
        "input_aligned_headlines": len(headline_panel),
        "scored_headlines": len(scored),
        "headline_score_min": float(scored[COMPOUND_COLUMN].min()),
        "headline_score_max": float(scored[COMPOUND_COLUMN].max()),
        "headline_score_mean": float(scored[COMPOUND_COLUMN].mean()),
        "headlines_scored_exactly_zero": exact_zero,
        "headlines_scored_exactly_zero_pct": round(100.0 * exact_zero / max(len(scored), 1), 2),
        "ticker_days_total": len(grid),
        "ticker_days_with_news": with_news,
        "ticker_days_without_news": len(grid) - with_news,
        "ticker_day_coverage_rate": round(with_news / max(len(grid), 1), 4),
        "sectors": int(index["sector"].nunique()),
        "tickers": int(grid["ticker"].nunique()),
        "tickers_per_sector": sorted(
            grid.groupby("sector")["ticker"].nunique().unique().tolist()
        ),
        "trading_dates": int(index["date"].nunique()),
        "date_range": (str(index["date"].min().date()), str(index["date"].max().date())),
        "sector_day_rows": len(index),
        "duplicate_date_sector_rows": int(index.duplicated(["date", "sector"]).sum()),
        "missing_lagged_values": int(index["lagged_sentiment_index"].isna().sum()),
        "raw_index_min": float(index["raw_sentiment_index"].min()),
        "raw_index_max": float(index["raw_sentiment_index"].max()),
        "daily_coverage_min": float(coverage.min()),
        "daily_coverage_median": float(coverage.median()),
        "daily_coverage_mean": float(coverage.mean()),
        "daily_coverage_max": float(coverage.max()),
        "lag_basis": LAG_NOTE,
        "no_news_treatment": NEUTRAL_FILL_NOTE,
    }
    return index, diagnostics


def lag_audit(index: pd.DataFrame) -> dict:
    """Verify the lag against the previous observed trading date, from the output alone.

    Recomputes the expected lagged column by shifting each sector's raw index
    one observed date and compares.

    A same-day leak is counted only where the lagged value equals the same day's
    raw index AND differs from the previous date's - the signature of using
    today's sentiment. The lagged and same-day values matching while also
    matching the previous date is an ordinary tie (two consecutive quiet days
    both sit at the neutral fill), so that is reported separately rather than
    flagged as a fault.
    """
    check = index.sort_values(["sector", "date"]).copy()
    expected = check.groupby("sector")["raw_sentiment_index"].shift(1)
    lagged = check["lagged_sentiment_index"].to_numpy(dtype=float)
    raw = check["raw_sentiment_index"].to_numpy(dtype=float)

    matches_previous = np.isclose(lagged, expected.to_numpy(dtype=float), equal_nan=True)
    ties_same_day = np.isclose(lagged, raw, equal_nan=False)
    return {
        "rows_checked": len(check),
        "lag_matches_previous_trading_date": int(matches_previous.sum()),
        "lag_mismatches": int((~matches_previous).sum()),
        "missing_lagged_values": int(check["lagged_sentiment_index"].isna().sum()),
        "sectors": int(check["sector"].nunique()),
        "same_day_leaks": int((ties_same_day & ~matches_previous).sum()),
        "rows_where_lag_ties_same_day_raw": int(ties_same_day.sum()),
    }


__all__ = [
    "COMPOUND_COLUMN",
    "LAG_NOTE",
    "NEUTRAL_FILL",
    "NEUTRAL_FILL_NOTE",
    "SECTOR_INDEX_COLUMNS",
    "VADER_SETUP_COMMAND",
    "build_sector_sentiment_index",
    "complete_ticker_day_grid",
    "lag_audit",
    "load_vader_analyser",
    "score_headlines",
    "sector_sentiment_index",
    "ticker_day_sentiment",
]
