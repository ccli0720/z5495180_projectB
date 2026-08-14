"""Historical Market Mood Briefing: dates, windows, contributions, events.

Build-time only, and pure: every function takes frames and returns frames. This
module opens no file, writes no file, reaches no network, and holds no state -
the phase that assembles artifacts supplies the inputs and decides what, if
anything, is written.

What it does
------------
A briefing is a look back at one date's market-wide news tone. Four steps get
there, and each reuses a definition that already exists in the project rather
than inventing a parallel one:

1. **Which dates.** One per calendar quarter, the date whose 20-day mood sits
   furthest from its own expanding median.
2. **Which evidence window.** The exact 20 observed trading dates behind that
   reading, and the raw headline dates one trading day before each of them.
3. **What each headline contributed.** The published index is a chain of plain
   means, so a single headline's share of the reading is exact arithmetic:

       c_h = compound_h / (20 * 10 * 5 * n_i_a)

   - 20 observed dates in the window,
   - 10 equally weighted sectors,
   - 5 equally weighted tickers per sector,
   - `n_i_a` headlines for that ticker on that aligned trading date.

   Summed over every headline in the window, those contributions reproduce the
   displayed mood exactly - which is asserted, not assumed.
4. **Which six events.** Three from the sectors that moved the reading most,
   three spread across the window so a briefing is not all one week.

What it does not do
-------------------
A contribution is arithmetic, not causation: it says how much a headline's tone
moved an average, never that the headline moved a price. Nothing here writes a
summary, and no original headline text leaves the in-memory frame - the selection
carries a SHA-256 of the title so a later human-verification step can match a
summary back to its source without the text being committed anywhere.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from src import fusion

# The published aggregation, restated as the constants the decomposition needs.
SIGNAL_WINDOW = fusion.SIGNAL_WINDOW          # 20 observed trading dates
EXPECTED_SECTORS = 10
TICKERS_PER_SECTOR = 5
CONTRIBUTION_DIVISOR = SIGNAL_WINDOW * EXPECTED_SECTORS * TICKERS_PER_SECTOR
CONTRIBUTION_TOLERANCE = 1e-12

FIRST_BRIEFING_YEAR = 2021
LAST_BRIEFING_YEAR = 2023
# The one canonical definition of the programme. These twelve dates are what
# `select_briefing_dates` reproduces from the committed mood table, and a
# complete programme means these dates and no others - a caller cannot authorise
# a different twelve by passing a different list.
ESTABLISHED_BRIEFING_DATES = (
    "2021-01-07", "2021-06-18", "2021-08-27", "2021-12-07",
    "2022-02-10", "2022-06-21", "2022-09-20", "2022-10-06",
    "2023-01-19", "2023-04-11", "2023-09-29", "2023-10-04",
)
EVENTS_PER_BRIEFING = 6
SECTOR_TIER_EVENTS = 3
# Fixed thirds of the 20 raw dates, so a briefing spans the window rather than
# clustering in whichever week happened to be loudest.
WINDOW_GROUPS = ((1, 7), (8, 14), (15, 20))
TIER_SECTOR = "sector"
TIER_WINDOW = "window"

SELECTION_RULE = (
    "one date per calendar quarter: the largest absolute difference between mood_20d and "
    "its expanding median over all observations up to and including that date, earliest "
    "date wins a tie"
)
LAG_NOTE = (
    "each observed date in the window carries the previous observed equity trading date's "
    "raw sector index, so the newest headline behind a briefing is dated strictly before "
    "the briefing date itself"
)
CONTRIBUTION_NOTE = (
    "c_h = compound / (20 x 10 x 5 x headlines for that ticker-day): a headline's exact "
    "arithmetic share of the displayed average, not evidence that it moved a price"
)

BRIEFING_DATE_COLUMNS = [
    "briefing_date", "quarter", "aggregate_mood", "expanding_median",
    "absolute_deviation", "selection_rule",
]
BRIEFING_WINDOW_COLUMNS = [
    "briefing_date", "signal_window_start", "signal_window_end", "n_observed_dates",
    "raw_span_start", "latest_raw_headline_date", "lag_note",
]
SECTOR_EVIDENCE_COLUMNS = [
    "briefing_date", "sector", "window_mean_lagged_index", "contribution_to_mood",
    "contribution_share", "sector_rank_in_window", "n_headlines_in_window",
    "ticker_days_with_news", "coverage_rate", "sector_mean_return_window",
]
EVENT_COLUMNS = [
    "briefing_date", "event_rank", "selection_tier", "sector", "ticker",
    "source_publication_date", "aligned_trading_date", "window_position",
    "contribution_c_h", "share_of_window_mood", "ticker_return_aligned_date",
    "ticker_return_next_trading_date", "publisher", "source_url",
    "source_headline_sha256",
]
# The title travels only in memory, for the later human-verification step.
PRIVATE_EVENT_COLUMNS = [*EVENT_COLUMNS, "title"]

# --- the private summary workspace and its public projection ---------------
# The workspace is where a person writes; it holds the original headline so the
# author can read it. It is never returned by the verifier and never written.
SUMMARY_AUTHORED_COLUMNS = ["event_summary", "verified_by", "verified_on"]
SUMMARY_WORKSPACE_COLUMNS = [*PRIVATE_EVENT_COLUMNS, *SUMMARY_AUTHORED_COLUMNS]
EVENT_SUMMARY_COLUMNS = [
    "briefing_date", "event_rank", "selection_tier", "sector", "ticker",
    "source_publication_date", "aligned_trading_date", "window_position",
    "event_summary", "summary_word_count", "event_summary_sha256",
    "contribution_c_h", "share_of_window_mood",
    "ticker_return_aligned_date", "ticker_return_next_trading_date",
    "publisher", "publisher_display", "source_url", "source_headline_sha256",
    "verified_by", "verified_on", "observation_note",
]

PUBLISHER_MISSING = "Publisher not recorded"
OBSERVATION_NOTE = (
    "the return shown is what the ticker did on the aligned trading date and the next one; "
    "it is evidence observed alongside the headline, not proof that the headline caused the "
    "movement"
)
SUMMARY_WORD_RULE = (
    "a word is a whitespace-separated token holding at least one letter or digit"
)
VERIFICATION_LIMIT_NOTE = (
    "these checks are gates, not proof of review: no automated test can show that a person "
    "read the headline. Before anything is published the student must compare all 72 "
    "summaries against their original headlines by hand"
)

# A summary may compress the headline; it may not copy it. Five consecutive
# source words in a row is redistribution, not summarising.
MAX_VERBATIM_RUN = 4
# Whole words and whole phrases only, so "droves" does not trip "drove".
BANNED_SUMMARY_PHRASES = (
    "caused", "because", "because of", "due to", "drove", "driven by", "led to",
    "triggered", "reacted to", "resulted in", "investors felt", "investors thought",
    "public opinion", "sentiment shows people", "predicts", "will rise", "will fall",
    "should buy", "should sell", "guaranteed", "opportunity", "bullish", "bearish",
)
AUTOMATED_VERIFIER_NAMES = (
    "ai", "ai assistant", "ai reviewer", "anthropic", "automated verifier", "bot",
    "chatgpt", "claude", "codex", "gemini", "gpt", "language model", "llm",
    "machine", "openai", "qwen",
)

# Multi-word forms are folded to a single token before anything else, so
# "basis points" and "bps" compare equal.
PHRASE_EQUIVALENTS = (
    ("basis points", " bps "), ("basis point", " bps "), ("per cent", " % "),
)
# Equivalent single tokens, folded to one canonical spelling.
UNIT_EQUIVALENTS = {
    "percent": "%", "percentage": "%", "pct": "%",
    "usd": "$", "dollar": "$", "dollars": "$",
    "m": "million", "mn": "million", "bn": "billion",
    "euro": "eur", "euros": "eur", "pound": "gbp", "pounds": "gbp", "sterling": "gbp",
}
# Scales and currencies a summary may only use if the source used them too.
PROTECTED_UNITS = frozenset({"%", "$", "eur", "gbp", "yen", "million", "billion", "bps"})
_TOKEN_PATTERN = re.compile(r"%|\$|\d+(?:\.\d+)?|[a-z0-9]+")
_ACRONYM_PATTERN = re.compile(r"^[A-Z][A-Z0-9.&-]+$")
_PROPER_NAME_PATTERN = re.compile(r"^[A-Z][a-z]+$")
# Straight and typographic possessives, stripped before a name is recognised:
# "Microsoft's" is the same claim about the same company as "Microsoft".
_POSSESSIVE_PATTERN = re.compile(r"(?:\u2019|\u02bc|')s?$")
# The only capitalised words allowed to open a sentence without being treated as
# a name. Everything else is checked against the source, at every position - a
# name is no less invented for sitting behind a full stop.
SENTENCE_OPENERS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "their",
    "in", "on", "at", "by", "for", "from", "with", "within", "over", "under",
    "after", "before", "during", "since", "both", "and", "but", "or", "no",
    "not", "all", "each", "every", "there", "here", "when", "while", "if",
    "as", "per", "about", "across", "against", "between", "into", "than",
})

# --- the concise spoken transcript -----------------------------------------
# The lightweight product has ONE transcript per briefing date, meant to read
# aloud in about a minute and a quarter. There is no short/long variant, so
# there is no length_variant column and nothing to choose between.
TRANSCRIPT_TARGET_SECONDS = 75
TRANSCRIPT_WORDS_PER_MINUTE = 150
TRANSCRIPT_TEMPLATE_VERSION = "lightweight-concise-v1"
# 75 seconds at 150 words a minute is 188 words. The band is 150 to 225 words,
# which is exactly 60 to 90 seconds at that rate: the agreed product is a short
# spoken briefing, so a script that would take two minutes fails the build
# rather than shipping under a 75-second label.
TRANSCRIPT_WORD_RANGE = (150, 225)
TRANSCRIPT_SECONDS_RANGE = (60.0, 90.0)
TRANSCRIPT_COLUMNS = [
    "briefing_date", "target_seconds", "words_per_minute", "word_count",
    "estimated_seconds", "transcript", "transcript_sha256", "template_version",
    "events_cited", "banned_phrase_check_passed", "entity_check_passed",
]
# Columns that would carry source text into a spoken script. Their presence in
# any input is refused, so the private title cannot arrive by accident.
FORBIDDEN_SOURCE_COLUMNS = (
    "title", "headline", "headline_text", "source_title", "original_title",
    "raw_title", "body", "article", "article_text", "summary_source",
)
MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
RANK_WORDS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth")
EVIDENCE_ENDS = "29 December 2023"

# Wording that would imply a headline moved a price, on top of the phrases a
# summary is already checked against.
CAUSAL_IMPLICATION_PHRASES = (
    "as a result", "in response", "sent shares", "pushed shares", "lifted shares",
    "knocked shares", "on the back of", "thanks to", "sparked", "prompted",
    "following the news", "on the news", "after the announcement",
)

MOOD_ABOVE = "above"
MOOD_BELOW = "below"
MOOD_LEVEL = "level with"
TRANSCRIPT_OPENING = (
    "Market mood briefing for {date}, a look back at news already published, not a live "
    "market update."
)
TRANSCRIPT_MOOD = (
    "Over the twenty trading days to that date, the average tone of company headlines sat "
    "{standing} its historical middle."
)
TRANSCRIPT_SECTORS = (
    "The parts of the market most associated with that reading were {sectors}."
)
# The three loudest events carry the matched-day movement; the other three are
# read out without a figure, which is what keeps this version to a minute or so.
TRANSCRIPT_EVENT_WITH_RETURN = (
    "{rank}, {ticker} in {sector}. {summary} Its shares {same_day} that day."
)
TRANSCRIPT_EVENT = "{rank}, {ticker} in {sector}. {summary}"
TRANSCRIPT_RETURNS_NOTE = (
    "Any movement mentioned is association, not causation."
)
TRANSCRIPT_TONE_NOTE = (
    "VADER scores the wording of headlines. It does not measure what investors were "
    "thinking, feeling or doing."
)
TRANSCRIPT_END_NOTE = f"The evidence ends on {EVIDENCE_ENDS}."
TRANSCRIPT_ADVICE_NOTE = "This briefing is educational, not investment advice."
TRANSCRIPT_STATIC_FRAGMENTS = (
    TRANSCRIPT_OPENING, TRANSCRIPT_MOOD, TRANSCRIPT_SECTORS,
    TRANSCRIPT_EVENT, TRANSCRIPT_EVENT_WITH_RETURN, TRANSCRIPT_RETURNS_NOTE,
    TRANSCRIPT_TONE_NOTE, TRANSCRIPT_END_NOTE,
    TRANSCRIPT_ADVICE_NOTE, MOOD_ABOVE, MOOD_BELOW, MOOD_LEVEL, *RANK_WORDS, *MONTH_NAMES,
)
SCORED_HEADLINE_COLUMNS = (
    "ticker", "trading_date", "date_published_utc", "title", "url", "publisher", "compound",
)
CONTRIBUTION_COLUMNS = ("sector", "ticker", "trading_date", "contribution_c_h")
SECTOR_INDEX_COLUMNS = ("date", "sector", "raw_sentiment_index")
TICKER_RETURN_COLUMNS = ("ticker", "date", "daily_return")


class BriefingError(ValueError):
    """A briefing input failed a production assumption or a reconciliation."""


# ---------------------------------------------------------------------------
# 0. Shared input checks
# ---------------------------------------------------------------------------

def _finite_float(value, label: str) -> float:
    """A single finite number, or a `BriefingError` naming what was wrong."""
    if isinstance(value, (bool, str, bytes)) or value is None:
        raise BriefingError(f"{label} must be a finite number; got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise BriefingError(f"{label} must be a finite number; got {value!r}") from error
    if not np.isfinite(number):
        raise BriefingError(f"{label} must be a finite number; got {value!r}")
    return number


def _one_date(value, label: str) -> pd.Timestamp:
    """One parsable, present timestamp."""
    if value is None:
        raise BriefingError(f"{label} is missing")
    try:
        date = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise BriefingError(f"{label} cannot be read as a date: {value!r}") from error
    if pd.isna(date):
        raise BriefingError(f"{label} is missing")
    return date


def _to_datetime_index(values, label: str) -> pd.DatetimeIndex:
    """Parse a collection of dates, refusing anything missing or unreadable."""
    listed = list(values)
    try:
        converted = pd.to_datetime(pd.Series(listed, dtype="object"))
    except (ValueError, TypeError, OverflowError) as error:
        raise BriefingError(f"{label} holds a date that cannot be read: {error}") from error
    if converted.isna().any():
        raise BriefingError(f"{label} holds a missing date")
    return pd.DatetimeIndex(converted)


def _checked_window(window) -> int:
    """The production window is 20, and no other value may redefine a briefing.

    A briefing IS its window: a caller that quietly passed 10 would produce a
    table that looks like a briefing, reconciles against a different divisor, and
    describes a different half-month. There is no legitimate second value.
    """
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise BriefingError(
            f"the briefing window must be the integer {SIGNAL_WINDOW}; got {window!r}"
        )
    if int(window) != SIGNAL_WINDOW:
        raise BriefingError(
            f"the production briefing window is fixed at {SIGNAL_WINDOW} observed dates; "
            f"{int(window)} would define a different briefing"
        )
    return int(window)


# ---------------------------------------------------------------------------
# 1. Which dates
# ---------------------------------------------------------------------------

def _mood_series(mood_states: pd.DataFrame) -> pd.Series:
    required = {"date", "mood_20d"}
    missing = sorted(required - set(mood_states.columns))
    if missing:
        raise BriefingError(f"the mood table is missing required column(s): {missing}")
    frame = mood_states.copy().reset_index(drop=True)
    frame["date"] = _to_datetime_index(frame["date"], "the mood table")
    if frame["date"].duplicated().any():
        raise BriefingError("the mood table repeats a date")
    series = frame.set_index("date")["mood_20d"].sort_index().dropna()
    if series.empty:
        raise BriefingError("the mood table holds no mood_20d observation")
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise BriefingError("mood_20d holds a non-finite value")
    return numeric


def _required_quarters(first_year, last_year) -> list[pd.Period]:
    """Every calendar quarter a complete briefing programme must cover."""
    for label, year in (("first_year", first_year), ("last_year", last_year)):
        if isinstance(year, bool) or not isinstance(year, (int, np.integer)):
            raise BriefingError(f"{label} must be an integer year; got {year!r}")
    first_year, last_year = int(first_year), int(last_year)
    if first_year > last_year:
        raise BriefingError(
            f"first_year {first_year} is after last_year {last_year}; a briefing programme "
            "runs forwards"
        )
    return [pd.Period(f"{year}Q{quarter}", freq="Q")
            for year in range(first_year, last_year + 1)
            for quarter in (1, 2, 3, 4)]


def select_briefing_dates(
    mood_states: pd.DataFrame,
    *,
    first_year: int = FIRST_BRIEFING_YEAR,
    last_year: int = LAST_BRIEFING_YEAR,
) -> pd.DataFrame:
    """One briefing date per quarter: the reading furthest from its own median.

    The median expands over every observation up to AND INCLUDING the candidate
    date, so no future reading can influence which date is chosen. Ties break on
    the earliest date, which makes the selection reproducible rather than
    dependent on row order.

    Every quarter from `first_year`Q1 to `last_year`Q4 must be represented. A
    quarter with no observation is a gap in the mood history, not a quarter to
    skip quietly: returning eleven briefings for a twelve-quarter programme would
    misdescribe the sample the app shows.
    """
    required = _required_quarters(first_year, last_year)
    mood = _mood_series(mood_states)
    median = mood.expanding(1).median()
    deviation = (mood - median).abs()

    window = deviation[(deviation.index.year >= first_year)
                       & (deviation.index.year <= last_year)]
    if window.empty:
        raise BriefingError(
            f"no mood observation falls between {first_year} and {last_year}"
        )

    quarters = pd.PeriodIndex(window.index, freq="Q")
    absent = [str(quarter) for quarter in required if quarter not in set(quarters)]
    if absent:
        raise BriefingError(
            f"the mood table has no observation in quarter(s): {absent}; a briefing is "
            f"required for every quarter from {first_year}Q1 to {last_year}Q4"
        )

    rows = []
    for quarter in required:
        inside = window[quarters == quarter]
        best = float(inside.max())
        # Earliest date among the joint maxima: a deterministic final tie-break.
        chosen = inside[np.isclose(inside.to_numpy(), best, rtol=0.0, atol=0.0)].index.min()
        rows.append({
            "briefing_date": chosen,
            "quarter": str(quarter),
            "aggregate_mood": float(mood[chosen]),
            "expanding_median": float(median[chosen]),
            "absolute_deviation": float(deviation[chosen]),
            "selection_rule": SELECTION_RULE,
        })
    return pd.DataFrame(rows)[BRIEFING_DATE_COLUMNS].sort_values(
        "briefing_date", kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Which evidence window
# ---------------------------------------------------------------------------

def _lagged_signal(sector_index: pd.DataFrame) -> pd.DataFrame:
    """The validated LAGGED index the published reading was built from.

    `prepare_signal_frame` raises plain `ValueError`s; they are re-raised as
    `BriefingError` so a caller has one exception type to handle.
    """
    try:
        lagged = fusion.prepare_signal_frame(sector_index)
    except BriefingError:
        raise
    except (ValueError, KeyError, TypeError) as error:
        raise BriefingError(f"the sector index failed panel validation: {error}") from error
    if lagged.index.has_duplicates:
        raise BriefingError("the lagged signal index repeats a date")
    if not lagged.index.is_monotonic_increasing:
        raise BriefingError("the lagged signal index is not ordered by date")
    return lagged


def _briefing_window(lagged: pd.DataFrame, briefing_date, window):
    """One briefing's observed dates and the raw dates one step behind them.

    The briefing date must BE an observed signal date. A Saturday, a market
    holiday, a future date, or a date that falls between two observations would
    otherwise silently slide the window back onto the last observation before it
    and publish a reading under a date the index never carried.
    """
    window = _checked_window(window)
    date = _one_date(briefing_date, "the briefing date")
    if date not in lagged.index:
        raise BriefingError(
            f"{date.date()} is not an observed signal date; a briefing date must be one of "
            "the dates the published index carries"
        )
    position = int(lagged.index.get_loc(date))
    if position + 1 < window:
        raise BriefingError(
            f"{date.date()} has {position + 1} observed date(s) on or before it; a briefing "
            f"window needs {window}"
        )
    if position + 1 - window < 1:
        raise BriefingError(
            f"{date.date()}: the window reaches the first observed date, which has no "
            "earlier raw date behind it"
        )
    used = lagged.index[position + 1 - window:position + 1]
    raw = lagged.index[position - window:position]
    if used[-1] != date or len(used) != window or len(raw) != window:
        raise BriefingError(f"{date.date()}: the window does not end on the briefing date")
    if not raw[-1] < date:
        raise BriefingError(
            f"{date.date()}: the newest raw headline date {raw[-1].date()} is not strictly "
            "earlier than the briefing date"
        )
    return date, used, raw


def briefing_windows(
    sector_index: pd.DataFrame, briefing_dates, *, window: int = SIGNAL_WINDOW
) -> pd.DataFrame:
    """The exact observed dates behind each briefing, and their raw headline span.

    `fusion.prepare_signal_frame` does the panel validation and returns the
    LAGGED index, so the window here is the same one the published reading used.
    Every raw date is one observed trading date earlier than the lagged date that
    carries it, which is what keeps a briefing's newest headline strictly before
    its own date.
    """
    lagged = _lagged_signal(sector_index)
    dates = _to_datetime_index(briefing_dates, "the requested briefing dates")
    if len(dates) == 0:
        raise BriefingError("no briefing date was requested")
    if dates.has_duplicates:
        repeated = sorted({f"{date:%Y-%m-%d}" for date in dates[dates.duplicated()]})
        raise BriefingError(f"the requested briefing dates repeat: {repeated}")

    rows = []
    for briefing_date in dates:
        date, used, raw = _briefing_window(lagged, briefing_date, window)
        rows.append({
            "briefing_date": date,
            "signal_window_start": used[0],
            "signal_window_end": used[-1],
            "n_observed_dates": len(used),
            "raw_span_start": raw[0],
            "latest_raw_headline_date": raw[-1],
            "lag_note": LAG_NOTE,
        })
    return pd.DataFrame(rows)[BRIEFING_WINDOW_COLUMNS]


def window_raw_dates(
    sector_index: pd.DataFrame, briefing_date, *, window: int = SIGNAL_WINDOW
) -> pd.DatetimeIndex:
    """The `window` raw headline dates behind one briefing, oldest first."""
    lagged = _lagged_signal(sector_index)
    _, _, raw = _briefing_window(lagged, briefing_date, window)
    return pd.DatetimeIndex(raw)


# ---------------------------------------------------------------------------
# 3. What each headline contributed
# ---------------------------------------------------------------------------

def validate_sector_map(sector_map: pd.Series) -> pd.Series:
    """Ten sectors, five tickers each, one sector per ticker."""
    mapping = pd.Series(sector_map).rename("sector")
    if mapping.index.has_duplicates:
        repeated = sorted(mapping.index[mapping.index.duplicated()].unique())
        raise BriefingError(f"sector_map maps ticker(s) more than once: {repeated}")
    if mapping.isna().any():
        raise BriefingError(
            f"sector_map has no sector for ticker(s): {sorted(mapping[mapping.isna()].index)}"
        )
    counts = mapping.value_counts()
    if len(counts) != EXPECTED_SECTORS:
        raise BriefingError(
            f"sector_map covers {len(counts)} sector(s), expected {EXPECTED_SECTORS}"
        )
    wrong = counts[counts != TICKERS_PER_SECTOR]
    if len(wrong):
        raise BriefingError(
            f"every sector needs {TICKERS_PER_SECTOR} mapped tickers; "
            f"{wrong.index[0]} has {int(wrong.iloc[0])}"
        )
    return mapping.astype(str)


def headline_sha256(title: str) -> str:
    """SHA-256 of the exact UTF-8 bytes of the original headline."""
    if not isinstance(title, str):
        raise BriefingError(f"a headline title must be a string; got {title!r}")
    return hashlib.sha256(title.encode("utf-8")).hexdigest()


def _validated_headlines(scored_headlines: pd.DataFrame, mapping: pd.Series) -> pd.DataFrame:
    missing = sorted(set(SCORED_HEADLINE_COLUMNS) - set(scored_headlines.columns))
    if missing:
        raise BriefingError(f"scored headlines are missing column(s): {missing}")

    frame = scored_headlines.copy()
    frame["trading_date"] = pd.to_datetime(frame["trading_date"])
    frame["date_published_utc"] = pd.to_datetime(frame["date_published_utc"], utc=True)
    compound = pd.to_numeric(frame["compound"], errors="coerce")
    if compound.isna().any() or not np.isfinite(compound.to_numpy(dtype=float)).all():
        raise BriefingError("scored headlines hold a missing or non-finite compound score")
    frame["compound"] = compound

    unknown = sorted(set(frame["ticker"]) - set(mapping.index))
    if unknown:
        raise BriefingError(f"scored headlines carry unmapped ticker(s): {unknown}")
    if frame["title"].isna().any() or (frame["title"].astype(str).str.strip() == "").any():
        raise BriefingError("scored headlines hold a missing or blank title")
    frame["sector"] = frame["ticker"].map(mapping)
    return frame


def _window_dates(raw_dates, window: int) -> pd.DatetimeIndex:
    """Exactly `window` distinct, present raw dates, oldest first."""
    dates = _to_datetime_index(raw_dates, "the briefing window").sort_values()
    if len(dates) != window:
        raise BriefingError(
            f"a briefing window needs exactly {window} raw dates; got {len(dates)}"
        )
    if dates.has_duplicates:
        raise BriefingError("the briefing window repeats a raw date")
    return dates


def headline_contributions(
    scored_headlines: pd.DataFrame,
    sector_map: pd.Series,
    raw_dates,
    *,
    window: int = SIGNAL_WINDOW,
) -> pd.DataFrame:
    """Each headline's exact share of one briefing's 20-day mood reading.

    `n_i_a` divides the contribution, so a ticker-day carrying twenty headlines
    spreads one ticker-day's worth of weight across all twenty rather than
    counting each one twenty times over. That is what makes the sum reconcile.
    """
    mapping = validate_sector_map(sector_map)
    window = _checked_window(window)
    dates = _window_dates(raw_dates, window)

    frame = _validated_headlines(scored_headlines, mapping)
    inside = frame[frame["trading_date"].isin(dates)].copy()
    if inside.empty:
        raise BriefingError("no scored headline falls inside the briefing window")

    counts = inside.groupby(["ticker", "trading_date"])["compound"].transform("size")
    inside["headlines_for_ticker_day"] = counts.astype(int)
    inside["contribution_c_h"] = (
        inside["compound"] / (window * EXPECTED_SECTORS * TICKERS_PER_SECTOR * counts)
    )
    position = {date: index + 1 for index, date in enumerate(dates)}
    inside["window_position"] = inside["trading_date"].map(position).astype(int)
    inside["source_headline_sha256"] = [headline_sha256(title) for title in inside["title"]]
    return inside.sort_values(
        ["trading_date", "sector", "ticker", "source_headline_sha256"], kind="mergesort"
    ).reset_index(drop=True)


def _contribution_values(contributions: pd.DataFrame) -> np.ndarray:
    """The contribution column as finite floats, with nothing skipped.

    `Series.sum()` skips NaN by default, so an unchecked column of contributions
    could sum to the displayed mood while half its rows were missing. Every value
    is therefore proved numeric and finite before anything is added up.
    """
    if "contribution_c_h" not in contributions.columns:
        raise BriefingError("contributions are missing the contribution_c_h column")
    values = contributions["contribution_c_h"]
    if len(values) == 0:
        raise BriefingError("there is no contribution row to reconcile")
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any():
        raise BriefingError("contributions hold a missing or non-numeric value")
    array = numeric.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise BriefingError("contributions hold a non-finite value")
    return array


def check_contribution_reconciliation(
    contributions: pd.DataFrame, mood: float, *, tolerance: float = CONTRIBUTION_TOLERANCE
) -> float:
    """The contributions must rebuild the displayed reading, or nothing ships."""
    tolerance = _finite_float(tolerance, "the reconciliation tolerance")
    if tolerance < 0:
        raise BriefingError(f"the reconciliation tolerance must not be negative; got {tolerance!r}")
    mood = _finite_float(mood, "the displayed mood")
    total = float(_contribution_values(contributions).sum())
    error = abs(total - mood)
    if not np.isfinite(error) or error > tolerance:
        raise BriefingError(
            f"headline contributions sum to {total!r} against a displayed mood of "
            f"{mood!r}; the {error:.3e} gap exceeds the {tolerance:g} tolerance"
        )
    return error


# ---------------------------------------------------------------------------
# 4. Sector evidence
# ---------------------------------------------------------------------------

def _validated_contributions(
    contributions: pd.DataFrame, mapping: pd.Series, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Contribution rows whose values, tickers and dates all belong to this window.

    A contribution frame carries its own lineage: which window it came from, and
    which ticker in which sector produced it. Contributions from another month, or
    a row whose ticker sits in a different sector from the one it claims, would
    still sum to something and still produce ten tidy rows - which is exactly why
    each link is proved here rather than assumed.

    A raw date with no headline is left alone: a quiet trading date legitimately
    contributes zero, so only the reverse direction is an error.
    """
    missing = sorted(set(CONTRIBUTION_COLUMNS) - set(contributions.columns))
    if missing:
        raise BriefingError(f"contributions are missing column(s): {missing}")
    frame = contributions.copy().reset_index(drop=True)
    frame["contribution_c_h"] = _contribution_values(frame)

    # --- ticker and sector lineage -----------------------------------------
    if frame["ticker"].isna().any():
        raise BriefingError("contributions hold a missing ticker")
    tickers = frame["ticker"].astype(str)
    if (tickers.str.strip() == "").any():
        raise BriefingError("contributions hold a blank ticker")
    unmapped = sorted(set(tickers) - set(mapping.index.astype(str)))
    if unmapped:
        raise BriefingError(f"contributions carry unmapped ticker(s): {unmapped}")
    if frame["sector"].isna().any():
        raise BriefingError("contributions hold a missing sector")
    sectors = frame["sector"].astype(str)
    unknown = sorted(set(sectors) - set(mapping.unique()))
    if unknown:
        raise BriefingError(f"contributions carry sector(s) outside the sector map: {unknown}")
    expected_sector = tickers.map(pd.Series(mapping.to_numpy(), index=mapping.index.astype(str)))
    wrong = frame[sectors.to_numpy() != expected_sector.to_numpy()]
    if len(wrong):
        row = wrong.iloc[0]
        raise BriefingError(
            f"contribution ticker {row['ticker']!r} is mapped to sector "
            f"{expected_sector.iloc[wrong.index[0]]!r} but the row claims {row['sector']!r}"
        )

    # --- window lineage ----------------------------------------------------
    trading = _to_datetime_index(frame["trading_date"], "the contribution trading dates")
    frame["trading_date"] = trading
    outside = sorted({f"{date:%Y-%m-%d}" for date in trading if date not in set(dates)})
    if outside:
        raise BriefingError(
            f"contributions are dated outside the declared briefing window: {outside[:5]}"
        )
    if "window_position" in frame.columns:
        positions = pd.to_numeric(frame["window_position"], errors="coerce")
        if positions.isna().any():
            raise BriefingError("contributions hold a missing or non-numeric window_position")
        if not (positions == positions.round()).all():
            raise BriefingError("window_position must be a whole number")
        positions = positions.astype(int)
        if positions.min() < 1 or positions.max() > len(dates):
            raise BriefingError(
                f"window_position must run from 1 to {len(dates)}; got "
                f"{int(positions.min())} to {int(positions.max())}"
            )
        canonical = {date: index + 1 for index, date in enumerate(dates)}
        expected_position = frame["trading_date"].map(canonical)
        if not (positions.to_numpy() == expected_position.to_numpy()).all():
            raise BriefingError(
                "window_position does not match the position of trading_date in the "
                "declared briefing window"
            )
        frame["window_position"] = positions
    return frame


def _validated_window_index(
    sector_index: pd.DataFrame, dates: pd.DatetimeIndex, sectors: list[str]
) -> pd.DataFrame:
    """One raw index row for every raw date x sector, all of them finite."""
    missing = sorted(set(SECTOR_INDEX_COLUMNS) - set(sector_index.columns))
    if missing:
        raise BriefingError(f"the sector index is missing column(s): {missing}")
    frame = sector_index.copy().reset_index(drop=True)
    frame["date"] = _to_datetime_index(frame["date"], "the sector index")
    inside = frame[frame["date"].isin(dates)].copy()
    if inside.duplicated(["date", "sector"]).any():
        raise BriefingError("the sector index repeats a (date, sector) row inside the window")

    wanted = {(date, sector) for date in dates for sector in sectors}
    held = set(zip(inside["date"], inside["sector"].astype(str), strict=True))
    if held != wanted:
        absent = sorted(f"{date:%Y-%m-%d} {sector}" for date, sector in wanted - held)
        extra = sorted(f"{date:%Y-%m-%d} {sector}" for date, sector in held - wanted)
        raise BriefingError(
            f"the sector index must hold exactly one row for each of the "
            f"{len(wanted)} raw date x sector pairs; missing {absent[:5]}, unexpected "
            f"{extra[:5]}"
        )
    values = pd.to_numeric(inside["raw_sentiment_index"], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise BriefingError(
            "the sector index holds a missing or non-finite raw_sentiment_index inside the "
            "window"
        )
    inside["raw_sentiment_index"] = values
    return inside


def sector_window_evidence(
    contributions: pd.DataFrame,
    sector_index: pd.DataFrame,
    sector_map: pd.Series,
    briefing_date,
    raw_dates,
    *,
    expected_mood: float,
    ticker_returns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Ten rows: what each sector contributed to one briefing's reading.

    `expected_mood` is required, not optional: the sector table is the page a
    reader checks the headline number against, so it has to prove it rebuilds
    that number rather than merely restating whatever it was handed. The
    reconciliation runs twice - once over the headline rows, once over the ten
    finished sector rows - so an error introduced while aggregating cannot pass.

    The briefing date and the window are checked against each other rather than
    trusted: the date must be an observed signal date, and `raw_dates` must equal,
    in order, the window that date reconstructs. A row of evidence labelled with
    the wrong date is worse than no evidence.
    """
    mapping = validate_sector_map(sector_map)
    expected_mood = _finite_float(expected_mood, "the expected mood")
    sectors = sorted(mapping.unique())

    # --- the date and its window must reconstruct each other ---------------
    lagged = _lagged_signal(sector_index)
    briefing_date, used, _ = _briefing_window(lagged, briefing_date, SIGNAL_WINDOW)
    if used[-1] != briefing_date:
        raise BriefingError(
            f"{briefing_date.date()}: the signal window does not end on the briefing date"
        )
    canonical = window_raw_dates(sector_index, briefing_date)
    supplied = _to_datetime_index(raw_dates, "the briefing window")
    if len(supplied) != SIGNAL_WINDOW:
        raise BriefingError(
            f"a briefing window needs exactly {SIGNAL_WINDOW} raw dates; got {len(supplied)}"
        )
    if supplied.has_duplicates:
        raise BriefingError("the briefing window repeats a raw date")
    if not supplied.equals(canonical):
        # Order is lineage, not presentation: a reordered window is a different
        # claim about which headline sat where, so it is refused, not sorted.
        raise BriefingError(
            f"the supplied raw dates are not the window {briefing_date.date()} reconstructs; "
            f"expected {canonical[0].date()}..{canonical[-1].date()} in order, got "
            f"{supplied[0].date()}..{supplied[-1].date()}"
        )
    dates = canonical

    frame_in = _validated_contributions(contributions, mapping, dates)
    inside = _validated_window_index(sector_index, dates, sectors)
    check_contribution_reconciliation(frame_in, expected_mood)

    means = inside.groupby("sector")["raw_sentiment_index"].mean()
    contributed = frame_in.groupby("sector")["contribution_c_h"].sum()
    total = float(contributed.sum())
    headline_counts = frame_in.groupby("sector").size()
    ticker_days = frame_in.groupby("sector").apply(
        lambda group: group[["ticker", "trading_date"]].drop_duplicates().shape[0],
        include_groups=False,
    )

    returns_by_sector = {}
    if ticker_returns is not None:
        returns = _validated_ticker_returns(ticker_returns)
        window_returns = returns[returns["date"].isin(dates)].copy()
        window_returns["sector"] = window_returns["ticker"].map(mapping)
        returns_by_sector = window_returns.groupby("sector")["daily_return"].mean().to_dict()

    rows = []
    for sector in sectors:
        contribution = float(contributed.get(sector, 0.0))
        days_with_news = int(ticker_days.get(sector, 0))
        rows.append({
            "briefing_date": briefing_date,
            "sector": sector,
            "window_mean_lagged_index": float(means.get(sector, np.nan)),
            "contribution_to_mood": contribution,
            "contribution_share": contribution / total if total else np.nan,
            "sector_rank_in_window": 0,
            "n_headlines_in_window": int(headline_counts.get(sector, 0)),
            "ticker_days_with_news": days_with_news,
            "coverage_rate": days_with_news / (TICKERS_PER_SECTOR * len(dates)),
            "sector_mean_return_window": float(returns_by_sector.get(sector, np.nan)),
        })

    frame = pd.DataFrame(rows)
    ranks = frame["contribution_to_mood"].abs().rank(ascending=False, method="first")
    frame["sector_rank_in_window"] = ranks.astype(int)
    if len(frame) != EXPECTED_SECTORS:
        raise BriefingError(
            f"sector evidence holds {len(frame)} rows, expected {EXPECTED_SECTORS}"
        )

    sector_total = float(frame["contribution_to_mood"].sum())
    if abs(sector_total - expected_mood) > CONTRIBUTION_TOLERANCE:
        raise BriefingError(
            f"the ten sector rows sum to {sector_total!r} against a displayed mood of "
            f"{expected_mood!r}; the {abs(sector_total - expected_mood):.3e} gap exceeds the "
            f"{CONTRIBUTION_TOLERANCE:g} tolerance"
        )
    if expected_mood != 0.0:
        if total == 0.0:
            raise BriefingError(
                f"sector contributions sum to zero against a displayed mood of "
                f"{expected_mood!r}"
            )
        share_total = float(frame["contribution_share"].sum())
        if abs(share_total - 1.0) > CONTRIBUTION_TOLERANCE:
            raise BriefingError(
                f"contribution shares sum to {share_total!r}, not 1"
            )
    return frame[SECTOR_EVIDENCE_COLUMNS].sort_values("sector").reset_index(drop=True)


def _validated_ticker_returns(ticker_returns: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(TICKER_RETURN_COLUMNS) - set(ticker_returns.columns))
    if missing:
        raise BriefingError(f"ticker returns are missing column(s): {missing}")
    frame = ticker_returns.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.duplicated(["ticker", "date"]).any():
        raise BriefingError("ticker returns hold duplicate (ticker, date) rows")
    values = pd.to_numeric(frame["daily_return"], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise BriefingError("ticker returns hold a missing or non-finite value")
    frame["daily_return"] = values
    return frame


# ---------------------------------------------------------------------------
# 5. Which six events
# ---------------------------------------------------------------------------

def _tie_break(frame: pd.DataFrame) -> pd.DataFrame:
    """Largest |c_h| first, then a complete deterministic ordering."""
    return frame.assign(_magnitude=frame["contribution_c_h"].abs()).sort_values(
        ["_magnitude", "aligned_trading_date", "sector", "ticker", "source_headline_sha256"],
        ascending=[False, True, True, True, True], kind="mergesort",
    ).drop(columns="_magnitude")


def select_events(
    contributions: pd.DataFrame,
    sector_evidence: pd.DataFrame,
    briefing_date,
    *,
    ticker_returns: pd.DataFrame | None = None,
    trading_calendar=None,
) -> pd.DataFrame:
    """Six events: three from the loudest sectors, three across the window.

    Tier 1 takes the largest single contribution inside each of the three sectors
    that moved the reading most. Tier 2 then covers the window's thirds, so a
    briefing describes a month rather than one busy afternoon. A headline already
    chosen is never chosen again.

    The returned frame keeps `title` in memory for the later human-verification
    step; `EVENT_COLUMNS` is what may ever be written.
    """
    briefing_date = pd.Timestamp(briefing_date)
    pool = contributions.rename(columns={"trading_date": "aligned_trading_date"}).copy()
    if pool.empty:
        raise BriefingError(f"{briefing_date.date()}: no headline to select from")

    top_sectors = list(sector_evidence.sort_values(
        ["sector_rank_in_window", "sector"], kind="mergesort")["sector"].head(SECTOR_TIER_EVENTS))

    chosen: list[pd.Series] = []
    taken: set[str] = set()
    for sector in top_sectors:
        inside = pool[(pool["sector"] == sector) & (~pool["source_headline_sha256"].isin(taken))]
        if inside.empty:
            raise BriefingError(
                f"{briefing_date.date()}: sector {sector} has no headline to represent it"
            )
        best = _tie_break(inside).iloc[0]
        chosen.append(best.copy())
        taken.add(str(best["source_headline_sha256"]))

    sector_events = len(chosen)
    for first, last in WINDOW_GROUPS:
        inside = pool[(pool["window_position"] >= first) & (pool["window_position"] <= last)
                      & (~pool["source_headline_sha256"].isin(taken))]
        if inside.empty:
            raise BriefingError(
                f"{briefing_date.date()}: window positions {first}-{last} hold no unused "
                "headline"
            )
        best = _tie_break(inside).iloc[0]
        chosen.append(best.copy())
        taken.add(str(best["source_headline_sha256"]))

    total = float(contributions["contribution_c_h"].sum())
    returns = _validated_ticker_returns(ticker_returns) if ticker_returns is not None else None
    calendar = (pd.DatetimeIndex(pd.to_datetime(pd.Series(list(trading_calendar)))).sort_values()
                if trading_calendar is not None else None)

    rows = []
    for rank, event in enumerate(chosen, start=1):
        aligned = pd.Timestamp(event["aligned_trading_date"])
        same_day, next_day = _event_returns(returns, calendar, str(event["ticker"]), aligned)
        contribution = float(event["contribution_c_h"])
        rows.append({
            "briefing_date": briefing_date,
            "event_rank": rank,
            "selection_tier": TIER_SECTOR if rank <= sector_events else TIER_WINDOW,
            "sector": str(event["sector"]),
            "ticker": str(event["ticker"]),
            "source_publication_date": pd.Timestamp(event["date_published_utc"]),
            "aligned_trading_date": aligned,
            "window_position": int(event["window_position"]),
            "contribution_c_h": contribution,
            "share_of_window_mood": contribution / total if total else np.nan,
            "ticker_return_aligned_date": same_day,
            "ticker_return_next_trading_date": next_day,
            "publisher": event["publisher"],
            "source_url": event["url"],
            "source_headline_sha256": str(event["source_headline_sha256"]),
            "title": str(event["title"]),
        })

    frame = pd.DataFrame(rows)[PRIVATE_EVENT_COLUMNS]
    if len(frame) != EVENTS_PER_BRIEFING:
        raise BriefingError(
            f"{briefing_date.date()}: selected {len(frame)} events, expected "
            f"{EVENTS_PER_BRIEFING}"
        )
    if frame["source_headline_sha256"].duplicated().any():
        raise BriefingError(f"{briefing_date.date()}: a headline was selected twice")
    return frame


def _event_returns(returns, calendar, ticker: str, aligned: pd.Timestamp):
    """The ticker's return on the aligned date and on the next trading date."""
    if returns is None:
        return np.nan, np.nan
    rows = returns[returns["ticker"] == ticker].set_index("date")["daily_return"]
    same_day = float(rows[aligned]) if aligned in rows.index else np.nan
    if calendar is None:
        later = rows.index[rows.index > aligned]
        following = later.min() if len(later) else None
    else:
        after = calendar[calendar > aligned]
        following = after.min() if len(after) else None
    next_day = float(rows[following]) if following is not None and following in rows.index \
        else np.nan
    return same_day, next_day


# ---------------------------------------------------------------------------
# 6. The private summary workspace and its public projection
# ---------------------------------------------------------------------------

def summary_workspace(events: pd.DataFrame) -> pd.DataFrame:
    """The private sheet a person writes the 72 summaries in.

    It carries the original headline, because an author has to read the headline
    to summarise it. Blank authoring columns are added when absent; nothing is
    ever filled in for the author. An empty `verified_by` means nobody has
    verified anything yet, and that is exactly what it must keep saying.
    """
    missing = sorted(set(PRIVATE_EVENT_COLUMNS) - set(events.columns))
    if missing:
        raise BriefingError(f"selected events are missing column(s): {missing}")
    frame = events.copy().reset_index(drop=True)
    for column in SUMMARY_AUTHORED_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
        else:
            frame[column] = frame[column].where(frame[column].notna(), "")
    return frame[SUMMARY_WORKSPACE_COLUMNS]


def summary_word_count(text: str) -> int:
    """Words under one documented rule, used for both the summary and the title."""
    return sum(1 for part in str(text).split() if any(ch.isalnum() for ch in part))


def _canonical_tokens(text) -> list[str]:
    """Lower-cased comparison tokens with equivalent forms folded together.

    `1,200` and `1200`, `24%` and `24 percent`, `$5m` and `5 million dollars`,
    `35bps` and `35 basis points` all reduce to the same tokens, so a summary that
    restates a source figure in another notation is not mistaken for a new claim.
    """
    lowered = str(text).lower()
    for phrase, token in PHRASE_EQUIVALENTS:
        lowered = lowered.replace(phrase, token)
    lowered = re.sub(r"(?<=\d),(?=\d)", "", lowered)
    tokens = []
    for raw in _TOKEN_PATTERN.findall(lowered):
        if re.fullmatch(r"\d+(?:\.\d+)?", raw):
            number = float(raw)
            raw = str(int(number)) if number == int(number) else str(number)
        tokens.append(UNIT_EQUIVALENTS.get(raw, raw))
    return tokens


def _word_tokens(text) -> list[str]:
    """Canonical tokens without the bare `%` and `$` marks.

    A currency or percent sign is not a word, so it does not count towards a
    verbatim run: "revenue of $5 million" would otherwise read as six copied
    words instead of five and make an honest summary impossible to write.
    """
    return [token for token in _canonical_tokens(text) if token not in {"%", "$"}]


# The transcript may use its own fixed wording plus the verified evidence, and
# nothing else. Deriving the vocabulary from the fragments above means a new
# claim cannot be slipped into a sentence without also being declared here.
TEMPLATE_VOCABULARY = frozenset(_canonical_tokens(" ".join(TRANSCRIPT_STATIC_FRAGMENTS)))


def _banned_phrase(text: str, phrases) -> str | None:
    """The first banned phrase present as whole words, or None."""
    lowered = str(text).lower()
    for phrase in phrases:
        pattern = r"\b" + r"\s+".join(re.escape(word) for word in phrase.split()) + r"\b"
        if re.search(pattern, lowered):
            return phrase
    return None


def _verbatim_run(title: str, summary: str, limit: int = MAX_VERBATIM_RUN):
    """The first run of more than `limit` consecutive source words, or None."""
    source = _word_tokens(title)
    written = _word_tokens(summary)
    span = limit + 1
    for start in range(len(source) - limit):
        run = source[start:start + span]
        for begin in range(len(written) - limit):
            if written[begin:begin + span] == run:
                return " ".join(run)
    return None


def _protected_tokens(summary: str) -> list[str]:
    """Everything in a summary that could smuggle in a new fact.

    Numbers, currency and percentage marks, scale units, all-capital acronyms and
    tickers, and any capitalised word that is not opening a sentence. The rule is
    deliberately blunt: a false rejection costs an author one rewrite, while a
    false acceptance publishes an invented fact.
    """
    protected = [token for token in _canonical_tokens(summary)
                 if re.fullmatch(r"\d+(?:\.\d+)?", token) or token in PROTECTED_UNITS]
    for word in str(summary).split():
        bare = _POSSESSIVE_PATTERN.sub("", word.strip(",;:()[]\u201c\u201d\"\u2018\u2019'"))
        bare = bare.rstrip(".!?")
        if not bare:
            continue
        looks_like_a_name = _ACRONYM_PATTERN.match(bare) or (
            _PROPER_NAME_PATTERN.match(bare) and bare.lower() not in SENTENCE_OPENERS)
        if looks_like_a_name:
            protected.extend(_canonical_tokens(bare))
    return protected


def _allowed_tokens(title: str, ticker: str, sector: str, publisher: str) -> set:
    allowed = set()
    for source in (title, ticker, sector, publisher):
        allowed.update(_canonical_tokens(source))
    return allowed


def _is_missing(value) -> bool:
    """True for None, NaN and NaT. `pd.NaT` subclasses `datetime`, so `isinstance`
    checks alone would let it through as a real date."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _iso_date(value, label: str) -> str:
    """A calendar date parsed deterministically, returned as `YYYY-MM-DD`."""
    if value is None or _is_missing(value):
        raise BriefingError(f"{label} is missing")
    if isinstance(value, (dt.datetime, pd.Timestamp)):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        raise BriefingError(f"{label} is missing")
    try:
        return dt.date.fromisoformat(text).isoformat()
    except ValueError as error:
        raise BriefingError(
            f"{label} must be an ISO calendar date such as 2026-03-09; got {value!r}"
        ) from error


def _url_problem(url: str) -> str | None:
    """Why this is not a usable http(s) link, or None.

    `urlsplit` is pure string parsing from the standard library - it opens no
    connection. Prefix matching alone would accept "https://" and "http:///story",
    which name no host and can never be a source anyone can check.
    """
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127
           for character in url):
        return "holds whitespace or a control character"
    try:
        parts = urlsplit(url)
    except ValueError:
        return "cannot be parsed as a URL"
    if parts.scheme.lower() not in ("http", "https"):
        return f"uses the {parts.scheme.lower() or 'missing'} scheme, not http or https"
    try:
        host = parts.hostname
    except ValueError:
        return "has an unreadable host"
    if not host:
        return "names no host"
    return None


def _required_text(row, column: str, position) -> str:
    value = row[column]
    if _is_missing(value):
        raise BriefingError(f"row {position}: {column} is missing")
    text = str(value).strip()
    if not text:
        raise BriefingError(f"row {position}: {column} is empty")
    return text


def _verify_one_summary(row, position) -> dict:
    """Every gate for one row, returning only public-safe fields."""
    title = _required_text(row, "title", position)
    summary = _required_text(row, "event_summary", position)
    ticker = _required_text(row, "ticker", position)
    sector = _required_text(row, "sector", position)

    digest = headline_sha256(title)
    if str(row["source_headline_sha256"]) != digest:
        raise BriefingError(
            f"row {position}: source_headline_sha256 does not match the title it claims "
            "to identify"
        )

    title_words = summary_word_count(title)
    summary_words = summary_word_count(summary)
    if summary_words >= title_words:
        raise BriefingError(
            f"row {position}: the summary is {summary_words} words against a "
            f"{title_words}-word headline; a summary must be shorter ({SUMMARY_WORD_RULE})"
        )
    if _canonical_tokens(summary) == _canonical_tokens(title):
        raise BriefingError(f"row {position}: the summary is a copy of the headline")
    run = _verbatim_run(title, summary)
    if run is not None:
        raise BriefingError(
            f"row {position}: the summary copies more than {MAX_VERBATIM_RUN} consecutive "
            f"source words: {run!r}"
        )

    publisher_raw = row["publisher"]
    blank_publisher = _is_missing(publisher_raw) or str(publisher_raw).strip() == ""
    publisher_display = PUBLISHER_MISSING if blank_publisher else str(publisher_raw).strip()

    allowed = _allowed_tokens(title, ticker, sector, "" if blank_publisher else publisher_display)
    invented = sorted({token for token in _protected_tokens(summary) if token not in allowed})
    if invented:
        raise BriefingError(
            f"row {position}: the summary states {invented} which the headline, ticker, "
            "sector and publisher do not support"
        )

    banned = _banned_phrase(summary, BANNED_SUMMARY_PHRASES)
    if banned is not None:
        raise BriefingError(
            f"row {position}: the summary uses causal, predictive or advisory language: "
            f"{banned!r}"
        )

    verified_by = _required_text(row, "verified_by", position)
    machine = _banned_phrase(verified_by, AUTOMATED_VERIFIER_NAMES)
    if machine is not None:
        raise BriefingError(
            f"row {position}: verified_by names an automated identity ({machine!r}); a "
            "person must do the verification"
        )
    verified_on = _iso_date(row["verified_on"], f"row {position}: verified_on")

    published = _one_date(row["source_publication_date"], f"row {position}: "
                          "source_publication_date")
    aligned = _one_date(row["aligned_trading_date"], f"row {position}: aligned_trading_date")
    naive_published = published.tz_localize(None) if published.tzinfo else published
    if naive_published.normalize() > aligned.normalize():
        raise BriefingError(
            f"row {position}: the headline is dated {naive_published.date()}, after its "
            f"aligned trading date {aligned.date()}"
        )

    url = _required_text(row, "source_url", position)
    problem = _url_problem(url)
    if problem is not None:
        raise BriefingError(f"row {position}: source_url {problem}: {url!r}")

    position_in_window = pd.to_numeric(row["window_position"], errors="coerce")
    if pd.isna(position_in_window) or position_in_window != int(position_in_window):
        raise BriefingError(f"row {position}: window_position must be a whole number")
    position_in_window = int(position_in_window)
    if not 1 <= position_in_window <= SIGNAL_WINDOW:
        raise BriefingError(
            f"row {position}: window_position {position_in_window} is outside 1 to "
            f"{SIGNAL_WINDOW}"
        )

    numbers = {}
    for column in ("contribution_c_h", "share_of_window_mood",
                   "ticker_return_aligned_date", "ticker_return_next_trading_date"):
        numbers[column] = _finite_float(row[column], f"row {position}: {column}")

    rank = pd.to_numeric(row["event_rank"], errors="coerce")
    if pd.isna(rank) or rank != int(rank):
        raise BriefingError(f"row {position}: event_rank must be a whole number")
    tier = str(row["selection_tier"])
    if tier not in (TIER_SECTOR, TIER_WINDOW):
        raise BriefingError(f"row {position}: selection_tier {tier!r} is not a known tier")

    return {
        "briefing_date": _one_date(row["briefing_date"], f"row {position}: briefing_date"),
        "event_rank": int(rank),
        "selection_tier": tier,
        "sector": sector,
        "ticker": ticker,
        "source_publication_date": published,
        "aligned_trading_date": aligned,
        "window_position": position_in_window,
        "event_summary": summary,
        "summary_word_count": summary_words,
        "event_summary_sha256": hashlib.sha256(summary.encode("utf-8")).hexdigest(),
        "contribution_c_h": numbers["contribution_c_h"],
        "share_of_window_mood": numbers["share_of_window_mood"],
        "ticker_return_aligned_date": numbers["ticker_return_aligned_date"],
        "ticker_return_next_trading_date": numbers["ticker_return_next_trading_date"],
        "publisher": "" if blank_publisher else str(publisher_raw).strip(),
        "publisher_display": publisher_display,
        "source_url": url,
        "source_headline_sha256": digest,
        "verified_by": verified_by,
        "verified_on": verified_on,
        "observation_note": OBSERVATION_NOTE,
    }


def _check_briefing_structure(frame: pd.DataFrame) -> None:
    """Ranks, tiers and keys, one briefing date at a time."""
    if frame.duplicated(["briefing_date", "event_rank"]).any():
        raise BriefingError("the summaries repeat a (briefing_date, event_rank) key")
    for briefing_date, group in frame.groupby("briefing_date", sort=True):
        label = pd.Timestamp(briefing_date).date()
        if sorted(group["event_rank"]) != list(range(1, EVENTS_PER_BRIEFING + 1)):
            raise BriefingError(
                f"{label}: event ranks must be 1 to {EVENTS_PER_BRIEFING}; got "
                f"{sorted(group['event_rank'])}"
            )
        counts = group["selection_tier"].value_counts().to_dict()
        if counts.get(TIER_SECTOR, 0) != SECTOR_TIER_EVENTS or \
                counts.get(TIER_WINDOW, 0) != EVENTS_PER_BRIEFING - SECTOR_TIER_EVENTS:
            raise BriefingError(
                f"{label}: a briefing needs {SECTOR_TIER_EVENTS} sector-tier and "
                f"{EVENTS_PER_BRIEFING - SECTOR_TIER_EVENTS} window-tier summaries; got "
                f"{counts}"
            )
        if group["source_headline_sha256"].duplicated().any():
            raise BriefingError(f"{label}: the same headline is summarised twice")


def verify_event_summaries(
    workspace: pd.DataFrame, *, complete_programme: bool = False,
    briefing_dates=None,
) -> pd.DataFrame:
    """Check the human-written summaries and return only what may be published.

    The returned frame drops `title`: the workspace holds the headline, the public
    projection holds a SHA-256 of it. Every rule here is a gate, and a gate is not
    proof - see `VERIFICATION_LIMIT_NOTE`. Nothing in this function can show that a
    person read anything; it can only refuse the summaries that are provably wrong.
    """
    missing = sorted(set(SUMMARY_WORKSPACE_COLUMNS) - set(workspace.columns))
    if missing:
        raise BriefingError(f"the summary workspace is missing column(s): {missing}")
    if len(workspace) == 0:
        raise BriefingError("the summary workspace holds no row to verify")

    rows = [_verify_one_summary(row, position)
            for position, (_, row) in enumerate(workspace.iterrows(), start=1)]
    frame = pd.DataFrame(rows)[EVENT_SUMMARY_COLUMNS]
    _check_briefing_structure(frame)

    if complete_programme:
        established = pd.DatetimeIndex(pd.to_datetime(list(ESTABLISHED_BRIEFING_DATES)))
        if briefing_dates is not None:
            # The argument may confirm the programme; it may never redefine it.
            asked = _to_datetime_index(briefing_dates, "the requested briefing dates")
            if not asked.sort_values().equals(established):
                raise BriefingError(
                    "briefing_dates does not match the established programme; a complete "
                    "programme is always the 12 dates in ESTABLISHED_BRIEFING_DATES"
                )
        held = pd.DatetimeIndex(sorted(frame["briefing_date"].unique()))
        if not held.equals(established):
            absent = sorted(f"{date:%Y-%m-%d}" for date in set(established) - set(held))
            extra = sorted(f"{date:%Y-%m-%d}" for date in set(held) - set(established))
            raise BriefingError(
                f"a complete programme must cover exactly the {len(established)} established "
                f"briefing dates; missing {absent}, unexpected {extra}"
            )
        if len(frame) != len(established) * EVENTS_PER_BRIEFING:
            raise BriefingError(
                f"a complete programme needs {len(established) * EVENTS_PER_BRIEFING} "
                f"summaries; got {len(frame)}"
            )
        tiers = frame["selection_tier"].value_counts().to_dict()
        if tiers.get(TIER_SECTOR) != len(established) * SECTOR_TIER_EVENTS:
            raise BriefingError(f"the programme holds {tiers} tier rows, expected an even split")
    return frame


# ---------------------------------------------------------------------------
# 7. The concise spoken transcript
# ---------------------------------------------------------------------------

def _spoken_date(value) -> str:
    """`18 June 2021`, built from the parts rather than the C library.

    `strftime("%B")` follows the machine's locale, which would make the same
    briefing read differently on two computers. Month names are spelled out here
    so the transcript, and its hash, are the same everywhere.
    """
    date = pd.Timestamp(value)
    return f"{date.day} {MONTH_NAMES[date.month - 1]} {date.year}"


def _spoken_return(value: float) -> str:
    """`rose 0.4 percent`, `fell 0.2 percent`, or `did not move`.

    One decimal place, always: an author cannot change how a figure reads, and
    the same number always produces the same words and the same hash.
    """
    percent = f"{abs(value) * 100:.1f}"
    if float(percent) == 0.0:
        return "did not move"
    return f"{'rose' if value > 0 else 'fell'} {percent} percent"


def _spoken_list(items) -> str:
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def _required_columns(frame: pd.DataFrame, columns, label: str) -> None:
    present = sorted(set(FORBIDDEN_SOURCE_COLUMNS) & set(frame.columns))
    if present:
        raise BriefingError(
            f"{label} carries private source text the transcript may never see: {present}"
        )
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise BriefingError(f"{label} is missing column(s): {missing}")


def _checked_summary(event, position: str) -> str:
    """The verified summary text, proved to be the text that was verified.

    `verify_event_summaries` checked this wording against the private headline;
    that is where entity and figure claims are settled. This layer never sees the
    headline, so it cannot and must not re-argue those claims. What it can prove
    is that the text has not drifted since: the recorded hash must still describe
    it. That is an integrity check and nothing more - it says the string is
    unchanged, never that a person reviewed it.
    """
    summary = str(event["event_summary"]).strip()
    if not summary:
        raise BriefingError(f"{position}: carries no summary to read out")
    recorded = str(event["event_summary_sha256"])
    if hashlib.sha256(summary.encode("utf-8")).hexdigest() != recorded:
        raise BriefingError(
            f"{position}: the summary text does not match the hash recorded when it was "
            "verified; it has been changed since verification"
        )
    return summary


def _checked_sector_evidence(sectors: pd.DataFrame, label) -> list[str]:
    """Ten sectors, ranked one to ten, each named once.

    The transcript names the three leading sectors, so a duplicated rank or a
    missing one would silently change which parts of the market get spoken about.
    """
    if len(sectors) != EXPECTED_SECTORS:
        raise BriefingError(
            f"{label}: the sector evidence holds {len(sectors)} row(s), expected "
            f"{EXPECTED_SECTORS}"
        )
    names = sectors["sector"].astype(str).str.strip()
    if (names == "").any() or sectors["sector"].isna().any():
        raise BriefingError(f"{label}: the sector evidence holds a blank sector name")
    if names.nunique() != EXPECTED_SECTORS:
        repeated = sorted(names[names.duplicated()].unique())
        raise BriefingError(f"{label}: the sector evidence repeats sector(s): {repeated}")

    ranks = pd.to_numeric(sectors["sector_rank_in_window"], errors="coerce")
    if ranks.isna().any() or not np.isfinite(ranks.to_numpy(dtype=float)).all():
        raise BriefingError(f"{label}: a sector rank is missing or not a finite number")
    if not (ranks == ranks.round()).all():
        raise BriefingError(f"{label}: a sector rank is not a whole number")
    held = sorted(int(rank) for rank in ranks)
    if held != list(range(1, EXPECTED_SECTORS + 1)):
        raise BriefingError(
            f"{label}: sector ranks must be 1 to {EXPECTED_SECTORS} exactly once each; "
            f"got {held}"
        )
    ordered = sectors.assign(_rank=ranks.astype(int)).sort_values(
        ["_rank", "sector"], kind="mergesort")
    return [str(name) for name in ordered["sector"]]


def _transcript_for_one_date(date_row, sectors: pd.DataFrame, events: pd.DataFrame) -> dict:
    """One briefing's fixed-structure transcript, and the checks it must survive."""
    briefing_date = _one_date(date_row["briefing_date"], "the briefing date")
    label = briefing_date.date()

    ranks = sorted(int(rank) for rank in events["event_rank"])
    if len(events) != EVENTS_PER_BRIEFING:
        raise BriefingError(
            f"{label}: a transcript needs {EVENTS_PER_BRIEFING} verified events; got "
            f"{len(events)}"
        )
    if ranks != list(range(1, EVENTS_PER_BRIEFING + 1)):
        raise BriefingError(f"{label}: event ranks must be 1 to {EVENTS_PER_BRIEFING}; got {ranks}")

    mood = _finite_float(date_row["aggregate_mood"], f"{label}: the mood reading")
    median = _finite_float(date_row["expanding_median"], f"{label}: the historical middle")
    standing = MOOD_ABOVE if mood > median else MOOD_BELOW if mood < median else MOOD_LEVEL

    ranked_sectors = _checked_sector_evidence(sectors, label)
    named_sectors = ranked_sectors[:SECTOR_TIER_EVENTS]
    unknown = sorted({str(sector) for sector in events["sector"]} - set(ranked_sectors))
    if unknown:
        raise BriefingError(
            f"{label}: event sector(s) {unknown} do not appear in this date's sector evidence"
        )

    narrated = [int(rank) for rank in
                events[events["selection_tier"] == TIER_SECTOR]["event_rank"]]
    if len(narrated) != SECTOR_TIER_EVENTS:
        raise BriefingError(
            f"{label}: a transcript narrates the {SECTOR_TIER_EVENTS} sector-tier events; "
            f"this date holds {len(narrated)}"
        )

    spoken_figures, event_lines, summaries = [], [], []
    for rank in range(1, EVENTS_PER_BRIEFING + 1):
        match = events[events["event_rank"] == rank]
        if len(match) != 1:
            raise BriefingError(
                f"{label}: event {rank} could not be resolved to exactly one summary"
            )
        event = match.iloc[0]
        summary = _checked_summary(event, f"{label}: event {rank}")
        summaries.append(summary)
        spoken = summary if summary.endswith((".", "!", "?")) else summary + "."
        parts = {"rank": RANK_WORDS[rank - 1], "sector": str(event["sector"]),
                 "ticker": str(event["ticker"]), "summary": spoken}
        if rank in narrated:
            same_day = _spoken_return(_finite_float(
                event["ticker_return_aligned_date"], f"{label}: event {rank} return"))
            spoken_figures.append(same_day)
            event_lines.append(TRANSCRIPT_EVENT_WITH_RETURN.format(**parts,
                                                                   same_day=same_day))
        else:
            event_lines.append(TRANSCRIPT_EVENT.format(**parts))

    spoken_date = _spoken_date(briefing_date)
    transcript = " ".join([
        TRANSCRIPT_OPENING.format(date=spoken_date),
        TRANSCRIPT_MOOD.format(standing=standing),
        TRANSCRIPT_SECTORS.format(sectors=_spoken_list(named_sectors)),
        *event_lines,
        TRANSCRIPT_RETURNS_NOTE,
        TRANSCRIPT_TONE_NOTE,
        TRANSCRIPT_END_NOTE,
        TRANSCRIPT_ADVICE_NOTE,
    ])

    banned = _banned_phrase(transcript, (*BANNED_SUMMARY_PHRASES, *CAUSAL_IMPLICATION_PHRASES))
    if banned is not None:
        raise BriefingError(
            f"{label}: the transcript uses causal, predictive or advisory language: {banned!r}"
        )

    # What the transcript may say: its own fixed wording, whatever each verified
    # summary already says, the row's ticker and sector, the figures formatted
    # from validated returns, and this briefing's date. Anything else is
    # something the template introduced, and the template may not make claims.
    allowed = set(TEMPLATE_VOCABULARY)
    for summary, (_, event) in zip(summaries, events.iterrows(), strict=True):
        allowed.update(_canonical_tokens(summary))
        allowed.update(_canonical_tokens(event["ticker"]))
        allowed.update(_canonical_tokens(event["sector"]))
    for sector in ranked_sectors:
        allowed.update(_canonical_tokens(sector))
    for figure in (*spoken_figures, spoken_date):
        allowed.update(_canonical_tokens(figure))
    invented = sorted({token for token in _protected_tokens(transcript)
                       if token not in allowed})
    if invented:
        raise BriefingError(
            f"{label}: the transcript states {invented} which the verified evidence does not "
            "support"
        )

    words = summary_word_count(transcript)
    low, high = TRANSCRIPT_WORD_RANGE
    seconds = round(words / TRANSCRIPT_WORDS_PER_MINUTE * 60, 1)
    shortest, longest = TRANSCRIPT_SECONDS_RANGE
    if not low <= words <= high or not shortest <= seconds <= longest:
        raise BriefingError(
            f"{label}: the transcript runs to {words} words, about {seconds} seconds; a "
            f"lightweight briefing must be {low} to {high} words, {shortest} to {longest} "
            "seconds"
        )

    return {
        "briefing_date": briefing_date,
        "target_seconds": TRANSCRIPT_TARGET_SECONDS,
        "words_per_minute": TRANSCRIPT_WORDS_PER_MINUTE,
        "word_count": words,
        "estimated_seconds": seconds,
        "transcript": transcript,
        "transcript_sha256": hashlib.sha256(transcript.encode("utf-8")).hexdigest(),
        "template_version": TRANSCRIPT_TEMPLATE_VERSION,
        "events_cited": len(events),
        "banned_phrase_check_passed": True,
        "entity_check_passed": True,
    }


def build_briefing_transcripts(
    briefing_dates: pd.DataFrame,
    sector_evidence: pd.DataFrame,
    event_summaries: pd.DataFrame,
    *,
    complete_programme: bool = False,
) -> pd.DataFrame:
    """One concise spoken transcript per briefing date, from verified inputs only.

    The three inputs are the validated briefing-date rows, the validated sector
    evidence, and the PUBLIC output of `verify_event_summaries`. The private title
    never reaches this function: a workspace frame is refused outright, so a
    headline cannot be read aloud by accident.

    Nothing here is generated. The wording is a fixed template, the figures are
    formatted from validated returns by one rule, and the same inputs always
    produce the same bytes and the same hash.
    """
    _required_columns(briefing_dates, BRIEFING_DATE_COLUMNS, "the briefing-date rows")
    _required_columns(sector_evidence, SECTOR_EVIDENCE_COLUMNS, "the sector evidence")
    _required_columns(event_summaries, EVENT_SUMMARY_COLUMNS, "the verified summaries")
    for frame, label in ((briefing_dates, "the briefing-date rows"),
                         (sector_evidence, "the sector evidence"),
                         (event_summaries, "the verified summaries")):
        if len(frame) == 0:
            raise BriefingError(f"{label} hold no row")

    dates = _to_datetime_index(briefing_dates["briefing_date"], "the briefing-date rows")
    if dates.has_duplicates:
        raise BriefingError("the briefing-date rows repeat a date")
    sector_dates = set(_to_datetime_index(sector_evidence["briefing_date"], "the sector evidence"))
    event_dates = set(_to_datetime_index(event_summaries["briefing_date"],
                                         "the verified summaries"))
    if sector_dates != set(dates) or event_dates != set(dates):
        raise BriefingError(
            "the briefing dates disagree across the three inputs: "
            f"{len(set(dates))} date row(s), {len(sector_dates)} in the sector evidence, "
            f"{len(event_dates)} in the summaries"
        )

    sectors_by_date = sector_evidence.copy()
    sectors_by_date["briefing_date"] = _to_datetime_index(
        sectors_by_date["briefing_date"], "the sector evidence")
    events_by_date = event_summaries.copy()
    events_by_date["briefing_date"] = _to_datetime_index(
        events_by_date["briefing_date"], "the verified summaries")

    ordered = briefing_dates.copy()
    ordered["briefing_date"] = dates
    ordered = ordered.sort_values("briefing_date", kind="mergesort")

    rows = []
    for _, date_row in ordered.iterrows():
        date = date_row["briefing_date"]
        rows.append(_transcript_for_one_date(
            date_row,
            sectors_by_date[sectors_by_date["briefing_date"] == date],
            events_by_date[events_by_date["briefing_date"] == date].sort_values(
                "event_rank", kind="mergesort"),
        ))

    frame = pd.DataFrame(rows)[TRANSCRIPT_COLUMNS]
    for _, row in frame.iterrows():
        if hashlib.sha256(row["transcript"].encode("utf-8")).hexdigest() \
                != row["transcript_sha256"]:
            raise BriefingError("a transcript hash does not match its own transcript")

    if complete_programme:
        established = pd.DatetimeIndex(pd.to_datetime(list(ESTABLISHED_BRIEFING_DATES)))
        held = pd.DatetimeIndex(frame["briefing_date"])
        if not held.equals(established):
            absent = sorted(f"{date:%Y-%m-%d}" for date in set(established) - set(held))
            extra = sorted(f"{date:%Y-%m-%d}" for date in set(held) - set(established))
            raise BriefingError(
                f"a complete programme must cover exactly the {len(established)} established "
                f"briefing dates; missing {absent}, unexpected {extra}"
            )
    return frame.reset_index(drop=True)


__all__ = [
    "AUTOMATED_VERIFIER_NAMES",
    "BANNED_SUMMARY_PHRASES",
    "BRIEFING_DATE_COLUMNS",
    "BRIEFING_WINDOW_COLUMNS",
    "CAUSAL_IMPLICATION_PHRASES",
    "CONTRIBUTION_COLUMNS",
    "CONTRIBUTION_DIVISOR",
    "CONTRIBUTION_NOTE",
    "CONTRIBUTION_TOLERANCE",
    "ESTABLISHED_BRIEFING_DATES",
    "EVENTS_PER_BRIEFING",
    "EVENT_COLUMNS",
    "EVENT_SUMMARY_COLUMNS",
    "EVIDENCE_ENDS",
    "EXPECTED_SECTORS",
    "FIRST_BRIEFING_YEAR",
    "FORBIDDEN_SOURCE_COLUMNS",
    "LAG_NOTE",
    "LAST_BRIEFING_YEAR",
    "MAX_VERBATIM_RUN",
    "MONTH_NAMES",
    "OBSERVATION_NOTE",
    "PHRASE_EQUIVALENTS",
    "PRIVATE_EVENT_COLUMNS",
    "PROTECTED_UNITS",
    "PUBLISHER_MISSING",
    "RANK_WORDS",
    "SCORED_HEADLINE_COLUMNS",
    "SECTOR_EVIDENCE_COLUMNS",
    "SECTOR_INDEX_COLUMNS",
    "SECTOR_TIER_EVENTS",
    "SELECTION_RULE",
    "SENTENCE_OPENERS",
    "SIGNAL_WINDOW",
    "SUMMARY_AUTHORED_COLUMNS",
    "SUMMARY_WORD_RULE",
    "SUMMARY_WORKSPACE_COLUMNS",
    "TICKERS_PER_SECTOR",
    "TICKER_RETURN_COLUMNS",
    "TIER_SECTOR",
    "TIER_WINDOW",
    "TRANSCRIPT_COLUMNS",
    "TRANSCRIPT_EVENT_WITH_RETURN",
    "TRANSCRIPT_SECONDS_RANGE",
    "TRANSCRIPT_TARGET_SECONDS",
    "TRANSCRIPT_TEMPLATE_VERSION",
    "TRANSCRIPT_WORDS_PER_MINUTE",
    "TRANSCRIPT_WORD_RANGE",
    "UNIT_EQUIVALENTS",
    "VERIFICATION_LIMIT_NOTE",
    "WINDOW_GROUPS",
    "BriefingError",
    "briefing_windows",
    "build_briefing_transcripts",
    "check_contribution_reconciliation",
    "headline_contributions",
    "headline_sha256",
    "sector_window_evidence",
    "select_briefing_dates",
    "select_events",
    "summary_word_count",
    "summary_workspace",
    "validate_sector_map",
    "verify_event_summaries",
    "window_raw_dates",
]
