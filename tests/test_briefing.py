"""The briefing engine: dates, windows, contributions and event selection.

Offline and deterministic, and not by convention: an autouse fixture switches the
network off for every test in this file, so a test that reached for the source
bundle would fail rather than quietly download it. The only files read are two
committed derived artifacts - the mood-state table and the sector index - which
pin the twelve production dates and their twenty-observation windows. Everything
else is synthetic: the fixtures build a sector index FROM a set of headlines using
the published aggregation, so the contribution decomposition is checked against an
index it must reproduce rather than against itself.

    python -m pytest -q tests/test_briefing.py     # the permanent, offline suite
    python tests/test_briefing.py --replay         # manual read-only real-data check

The replay needs the source bundle and is never collected by pytest.
"""
import ast
import hashlib
import io
import pathlib
import re
import socket
import sys
import tokenize

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import briefing

ROOT = pathlib.Path(__file__).resolve().parent.parent
MOOD_STATES = ROOT / "results" / "data" / "sentiment_market_mood_states.csv"
SECTOR_INDEX = ROOT / "results" / "data" / "sector_sentiment_index.csv"


@pytest.fixture(autouse=True, scope="module")
def network_is_off():
    """Every test in this file runs with the network genuinely unavailable."""
    def refuse(*args, **kwargs):
        raise RuntimeError("a permanent briefing test tried to open a network connection")

    saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection)
    socket.socket.connect, socket.socket.connect_ex = refuse, refuse
    socket.create_connection = refuse
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection = saved

PRODUCTION_DATES = list(briefing.ESTABLISHED_BRIEFING_DATES)
SECTORS = [f"S{index}" for index in range(10)]
TICKERS = {sector: [f"{sector}T{n}" for n in range(5)] for sector in SECTORS}
SECTOR_MAP = pd.Series(
    {ticker: sector for sector, names in TICKERS.items() for ticker in names},
    name="sector",
).rename_axis("ticker")


# ---------------------------------------------------------------------------
# Synthetic world: headlines first, index derived from them
# ---------------------------------------------------------------------------

def synthetic_headlines(n_dates: int = 40, seed: int = 3) -> pd.DataFrame:
    """Headlines on a business-day calendar, some ticker-days heavily covered."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates)
    rows = []
    for date in dates:
        for sector, names in TICKERS.items():
            for ticker in names:
                if rng.random() < 0.25:          # a quiet ticker-day
                    continue
                count = int(rng.integers(1, 4))
                if ticker == "S0T0" and date == dates[25]:
                    count = 12                    # one deliberately loud ticker-day
                for index in range(count):
                    rows.append({
                        "ticker": ticker,
                        "trading_date": date,
                        "date_published_utc": pd.Timestamp(date, tz="UTC"),
                        "title": f"{ticker} headline {index} on {date:%Y-%m-%d}",
                        "url": f"https://news.test/{ticker}/{date:%Y%m%d}/{index}",
                        "publisher": "Test Wire" if index % 2 == 0 else "",
                        "compound": round(float(rng.normal(0.1, 0.3)), 4),
                    })
    return pd.DataFrame(rows)


def index_from_headlines(headlines: pd.DataFrame) -> pd.DataFrame:
    """The published aggregation: ticker-day mean, neutral fill, sector mean, lag."""
    dates = pd.DatetimeIndex(sorted(headlines["trading_date"].unique()))
    ticker_day = headlines.groupby(["ticker", "trading_date"])["compound"].mean()

    rows = []
    for date in dates:
        for sector, names in TICKERS.items():
            values = [float(ticker_day.get((ticker, date), 0.0)) for ticker in names]
            inside = headlines[(headlines["trading_date"] == date)
                               & (headlines["ticker"].isin(names))]
            rows.append({
                "date": date, "sector": sector,
                "raw_sentiment_index": float(np.mean(values)),
                "headline_count": len(inside),
                "tickers_with_news": int(inside["ticker"].nunique()),
                "total_tickers": len(names),
                "coverage_rate": inside["ticker"].nunique() / len(names),
            })
    frame = pd.DataFrame(rows)
    wide = frame.pivot(index="date", columns="sector", values="raw_sentiment_index")
    lagged = wide.shift(1).stack().rename("lagged_sentiment_index").reset_index()
    return frame.merge(lagged, on=["date", "sector"], how="left").sort_values(
        ["date", "sector"]).reset_index(drop=True)


def mood_from_index(index: pd.DataFrame, window: int = 20) -> pd.Series:
    """The 20-day mean of the cross-sector mean of the lagged index."""
    wide = index.pivot(index="date", columns="sector", values="lagged_sentiment_index")
    wide = wide.dropna(how="all")
    return wide.mean(axis=1).rolling(window, min_periods=window).mean()


def synthetic_returns(headlines: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = sorted(headlines["trading_date"].unique())
    rows = [{"ticker": ticker, "date": date,
             "daily_return": float(rng.normal(0.0004, 0.01))}
            for ticker in SECTOR_MAP.index for date in dates]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def world():
    headlines = synthetic_headlines()
    index = index_from_headlines(headlines)
    mood = mood_from_index(index)
    briefing_date = mood.dropna().index[-1]
    raw_dates = briefing.window_raw_dates(index, briefing_date)
    contributions = briefing.headline_contributions(headlines, SECTOR_MAP, raw_dates)
    return {
        "headlines": headlines, "index": index, "mood": mood,
        "briefing_date": briefing_date, "raw_dates": raw_dates,
        "contributions": contributions, "returns": synthetic_returns(headlines),
    }


# ---------------------------------------------------------------------------
# 1. Briefing dates
# ---------------------------------------------------------------------------

def test_the_twelve_production_dates_come_out_of_the_committed_mood_table():
    if not MOOD_STATES.exists():                                # pragma: no cover
        pytest.skip("sentiment_market_mood_states.csv not built")
    frame = briefing.select_briefing_dates(pd.read_csv(MOOD_STATES, parse_dates=["date"]))
    assert [f"{date:%Y-%m-%d}" for date in frame["briefing_date"]] == PRODUCTION_DATES
    assert len(frame) == 12
    assert list(frame.columns) == briefing.BRIEFING_DATE_COLUMNS
    assert frame["quarter"].tolist() == [
        f"{year}Q{quarter}" for year in (2021, 2022, 2023) for quarter in (1, 2, 3, 4)]
    assert (frame["selection_rule"] == briefing.SELECTION_RULE).all()
    assert np.isfinite(frame[["aggregate_mood", "expanding_median",
                              "absolute_deviation"]].to_numpy(dtype=float)).all()
    assert (frame["absolute_deviation"] >= 0).all()


def test_one_date_per_quarter_and_it_is_the_largest_deviation():
    if not MOOD_STATES.exists():                                # pragma: no cover
        pytest.skip("sentiment_market_mood_states.csv not built")
    mood = pd.read_csv(MOOD_STATES, parse_dates=["date"])
    frame = briefing.select_briefing_dates(mood)
    series = mood.set_index("date")["mood_20d"].dropna()
    median = series.expanding(1).median()
    deviation = (series - median).abs()
    for _, row in frame.iterrows():
        quarter = pd.Period(row["quarter"], freq="Q")
        inside = deviation[pd.PeriodIndex(deviation.index, freq="Q") == quarter]
        assert row["absolute_deviation"] == pytest.approx(float(inside.max()), abs=1e-15)
        assert row["briefing_date"] == inside.idxmax()


# Two observations in each quarter of 2021, so a one-year call is complete.
FULL_YEAR_DATES = pd.DatetimeIndex([
    "2021-01-04", "2021-02-01", "2021-04-01", "2021-05-03",
    "2021-07-01", "2021-08-02", "2021-10-01", "2021-11-01",
])


def test_the_expanding_median_is_inclusive_and_never_looks_ahead():
    values = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 5.00]
    mood = pd.DataFrame({"date": FULL_YEAR_DATES, "mood_20d": values})
    frame = briefing.select_briefing_dates(mood, first_year=2021, last_year=2021)
    assert list(frame["quarter"]) == ["2021Q1", "2021Q2", "2021Q3", "2021Q4"]

    fourth = frame.iloc[3]
    # The last value is an outlier, so it wins Q4; its median includes itself.
    assert fourth["briefing_date"] == FULL_YEAR_DATES[-1]
    assert fourth["expanding_median"] == pytest.approx(float(np.median(values)), abs=1e-15)
    assert fourth["absolute_deviation"] == pytest.approx(5.0 - np.median(values), abs=1e-15)

    # Q1's own median uses only the two observations up to its own date.
    assert frame.iloc[0]["briefing_date"] == FULL_YEAR_DATES[1]
    assert frame.iloc[0]["expanding_median"] == pytest.approx(0.15, abs=1e-15)

    # Truncating the future cannot change any earlier quarter's answer.
    truncated = briefing.select_briefing_dates(
        mood.iloc[:-1], first_year=2021, last_year=2021)
    pd.testing.assert_frame_equal(truncated.iloc[:3], frame.iloc[:3])
    assert truncated.iloc[3]["briefing_date"] == FULL_YEAR_DATES[-2]


def test_a_tie_is_broken_by_the_earliest_date():
    # 0.10, 0.20, 0.25 puts two Q1 dates at exactly 0.05 from their own medians.
    dates = pd.DatetimeIndex(["2021-01-04", "2021-02-01", "2021-03-01",
                              "2021-04-01", "2021-07-01", "2021-10-01"])
    values = [0.10, 0.20, 0.25, 0.30, 0.31, 0.32]
    mood = pd.DataFrame({"date": dates, "mood_20d": values})
    frame = briefing.select_briefing_dates(mood, first_year=2021, last_year=2021)

    series = pd.Series(values, index=dates)
    gaps = (series - series.expanding(1).median()).abs()
    first_quarter = gaps[gaps.index < "2021-04-01"]
    joint = first_quarter[first_quarter == first_quarter.max()]
    assert len(joint) == 2, "the fixture must produce a real tie"
    assert frame.iloc[0]["briefing_date"] == joint.index.min()
    assert frame.iloc[0]["briefing_date"] != joint.index.max()


@pytest.mark.parametrize(("frame", "message"), [
    (pd.DataFrame({"date": []}), "missing required column"),
    (pd.DataFrame({"date": ["2021-01-04", "2021-01-04"], "mood_20d": [0.1, 0.2]}),
     "repeats a date"),
    (pd.DataFrame({"date": ["2021-01-04"], "mood_20d": [np.nan]}), "no mood_20d"),
    (pd.DataFrame({"date": ["2021-01-04"], "mood_20d": [np.inf]}), "non-finite"),
])
def test_a_broken_mood_table_is_rejected(frame, message):
    with pytest.raises(briefing.BriefingError, match=message):
        briefing.select_briefing_dates(frame)


def test_a_year_range_without_observations_is_rejected():
    mood = pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=3),
                         "mood_20d": [0.1, 0.2, 0.3]})
    with pytest.raises(briefing.BriefingError, match="no mood observation falls"):
        briefing.select_briefing_dates(mood, first_year=2030, last_year=2031)


# --- defect 1: incomplete quarters must not be accepted --------------------

def test_an_incomplete_year_is_rejected_rather_than_silently_shortened():
    """A quarter with no observation is a gap, not a quarter to skip."""
    mood = pd.DataFrame({"date": FULL_YEAR_DATES[:6], "mood_20d": [0.1] * 5 + [0.9]})
    with pytest.raises(briefing.BriefingError, match=r"2021Q4"):
        briefing.select_briefing_dates(mood, first_year=2021, last_year=2021)


def test_every_missing_quarter_is_named():
    mood = pd.DataFrame({"date": pd.DatetimeIndex(["2021-01-04", "2021-07-01"]),
                         "mood_20d": [0.1, 0.9]})
    with pytest.raises(briefing.BriefingError) as raised:
        briefing.select_briefing_dates(mood, first_year=2021, last_year=2021)
    message = str(raised.value)
    assert "2021Q2" in message and "2021Q4" in message
    assert "2021Q1" not in message.split(";")[0]


def test_a_multi_year_call_requires_all_quarters_of_every_year():
    dates = pd.DatetimeIndex([f"{year}-{month:02d}-01" for year in (2021, 2022)
                              for month in (1, 4, 7, 10)])
    mood = pd.DataFrame({"date": dates, "mood_20d": np.linspace(0.1, 0.9, len(dates))})
    frame = briefing.select_briefing_dates(mood, first_year=2021, last_year=2022)
    assert len(frame) == 8
    with pytest.raises(briefing.BriefingError, match="2023Q1"):
        briefing.select_briefing_dates(mood, first_year=2021, last_year=2023)


def test_a_reversed_year_range_is_rejected():
    mood = pd.DataFrame({"date": FULL_YEAR_DATES, "mood_20d": np.arange(8.0)})
    with pytest.raises(briefing.BriefingError, match="is after last_year"):
        briefing.select_briefing_dates(mood, first_year=2023, last_year=2021)


@pytest.mark.parametrize(("year", "message"), [
    (2021.5, "must be an integer year"),
    ("2021", "must be an integer year"),
    (True, "must be an integer year"),
])
def test_a_non_integer_year_is_rejected(year, message):
    mood = pd.DataFrame({"date": FULL_YEAR_DATES, "mood_20d": np.arange(8.0)})
    with pytest.raises(briefing.BriefingError, match=message):
        briefing.select_briefing_dates(mood, first_year=year, last_year=2021)


@pytest.mark.parametrize(("dates", "message"), [
    ([None, "2021-02-01"], "missing date"),
    ([pd.NaT, "2021-02-01"], "missing date"),
    (["not a date", "2021-02-01"], "cannot be read"),
])
def test_a_missing_or_unparsable_mood_date_is_rejected(dates, message):
    mood = pd.DataFrame({"date": dates, "mood_20d": [0.1, 0.2]})
    with pytest.raises(briefing.BriefingError, match=message):
        briefing.select_briefing_dates(mood, first_year=2021, last_year=2021)


# ---------------------------------------------------------------------------
# 2. Evidence windows
# ---------------------------------------------------------------------------

def test_the_window_holds_exactly_twenty_observed_dates(world):
    frame = briefing.briefing_windows(world["index"], [world["briefing_date"]])
    assert list(frame.columns) == briefing.BRIEFING_WINDOW_COLUMNS
    row = frame.iloc[0]
    assert row["n_observed_dates"] == briefing.SIGNAL_WINDOW == 20
    assert row["signal_window_end"] == row["briefing_date"]
    assert row["lag_note"] == briefing.LAG_NOTE


def test_the_newest_raw_headline_date_precedes_the_briefing_date(world):
    frame = briefing.briefing_windows(world["index"], [world["briefing_date"]])
    row = frame.iloc[0]
    assert row["latest_raw_headline_date"] < row["briefing_date"]
    assert row["raw_span_start"] < row["signal_window_start"]
    raw = briefing.window_raw_dates(world["index"], world["briefing_date"])
    assert len(raw) == 20
    assert raw.max() == row["latest_raw_headline_date"]
    assert raw.min() == row["raw_span_start"]
    assert (raw < row["briefing_date"]).all()


def test_each_raw_date_is_one_observed_date_before_its_signal_date(world):
    index = world["index"]
    observed = pd.DatetimeIndex(sorted(index["date"].unique()))
    raw = briefing.window_raw_dates(index, world["briefing_date"])
    signal = observed[observed <= world["briefing_date"]][-20:]
    for raw_date, signal_date in zip(raw, signal, strict=True):
        position = observed.get_loc(signal_date)
        assert raw_date == observed[position - 1]


def test_the_production_windows_are_all_twenty_dates_ending_before_the_briefing():
    index_path = ROOT / "results" / "data" / "sector_sentiment_index.csv"
    if not index_path.exists():                                 # pragma: no cover
        pytest.skip("sector_sentiment_index.csv not built")
    index = pd.read_csv(index_path, parse_dates=["date"])
    frame = briefing.briefing_windows(index, pd.to_datetime(PRODUCTION_DATES))
    assert len(frame) == 12
    assert (frame["n_observed_dates"] == 20).all()
    assert (frame["latest_raw_headline_date"] < frame["briefing_date"]).all()
    assert (frame["signal_window_end"] == frame["briefing_date"]).all()


def test_a_window_that_runs_off_the_start_of_the_sample_is_rejected(world):
    index = world["index"]
    early = pd.DatetimeIndex(sorted(index["date"].unique()))[5]
    with pytest.raises(briefing.BriefingError, match="a briefing window needs 20"):
        briefing.briefing_windows(index, [early])


# --- defect 2: the briefing date must be an observed date ------------------

def observed_dates(index: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(index["date"].unique()))


@pytest.mark.parametrize("offset", [1, 2])
def test_a_weekend_briefing_date_is_rejected(world, offset):
    """A Saturday must not slide the window back onto the previous Friday."""
    observed = observed_dates(world["index"])
    weekend = observed[-1] + pd.Timedelta(days=offset)
    assert weekend.weekday() >= 5
    for call in (briefing.briefing_windows, briefing.window_raw_dates):
        argument = [weekend] if call is briefing.briefing_windows else weekend
        with pytest.raises(briefing.BriefingError, match="not an observed signal date"):
            call(world["index"], argument)


def test_a_date_between_two_observations_is_rejected(world):
    """A market holiday inside the sample is a hole, not a briefing date."""
    observed = observed_dates(world["index"])
    hole = observed[30]
    punched = world["index"][world["index"]["date"] != hole]
    with pytest.raises(briefing.BriefingError, match="not an observed signal date"):
        briefing.window_raw_dates(punched, hole)
    with pytest.raises(briefing.BriefingError, match="not an observed signal date"):
        briefing.briefing_windows(punched, [hole])


def test_a_future_briefing_date_is_rejected(world):
    future = observed_dates(world["index"])[-1] + pd.Timedelta(days=365)
    with pytest.raises(briefing.BriefingError, match="not an observed signal date"):
        briefing.window_raw_dates(world["index"], future)


@pytest.mark.parametrize("value", [None, pd.NaT, np.nan])
def test_a_missing_briefing_date_is_rejected(world, value):
    with pytest.raises(briefing.BriefingError, match="is missing"):
        briefing.window_raw_dates(world["index"], value)
    with pytest.raises(briefing.BriefingError, match="missing date"):
        briefing.briefing_windows(world["index"], [value])


def test_an_unparsable_briefing_date_is_rejected(world):
    with pytest.raises(briefing.BriefingError, match="cannot be read"):
        briefing.window_raw_dates(world["index"], "the third Tuesday")
    with pytest.raises(briefing.BriefingError, match="cannot be read"):
        briefing.briefing_windows(world["index"], ["the third Tuesday"])


def test_duplicate_or_empty_requested_briefing_dates_are_rejected(world):
    date = world["briefing_date"]
    with pytest.raises(briefing.BriefingError, match="repeat"):
        briefing.briefing_windows(world["index"], [date, date])
    with pytest.raises(briefing.BriefingError, match="no briefing date was requested"):
        briefing.briefing_windows(world["index"], [])


def test_the_window_length_cannot_be_changed_silently(world):
    """A briefing IS its 20-day window; no other value may redefine one."""
    for window in (10, 21, 20.0, True):
        with pytest.raises(briefing.BriefingError, match="window"):
            briefing.briefing_windows(world["index"], [world["briefing_date"]], window=window)
        with pytest.raises(briefing.BriefingError, match="window"):
            briefing.window_raw_dates(world["index"], world["briefing_date"], window=window)
        with pytest.raises(briefing.BriefingError, match="window"):
            briefing.headline_contributions(
                world["headlines"], SECTOR_MAP, world["raw_dates"], window=window)


def test_every_accepted_window_ends_on_its_briefing_date(world):
    observed = observed_dates(world["index"])
    candidates = observed[21:]
    frame = briefing.briefing_windows(world["index"], candidates)
    assert (frame["signal_window_end"] == frame["briefing_date"]).all()
    assert (frame["n_observed_dates"] == 20).all()
    assert (frame["latest_raw_headline_date"] < frame["briefing_date"]).all()
    for _, row in frame.iterrows():
        raw = briefing.window_raw_dates(world["index"], row["briefing_date"])
        end = observed.get_loc(row["briefing_date"])
        signal = observed[end - 19:end + 1]
        for raw_date, signal_date in zip(raw, signal, strict=True):
            assert raw_date == observed[observed.get_loc(signal_date) - 1]


# ---------------------------------------------------------------------------
# 3. Contributions
# ---------------------------------------------------------------------------

def test_contributions_reproduce_the_displayed_mood(world):
    mood = float(world["mood"][world["briefing_date"]])
    error = briefing.check_contribution_reconciliation(world["contributions"], mood)
    assert error <= briefing.CONTRIBUTION_TOLERANCE
    assert error == pytest.approx(0.0, abs=1e-15)


def test_the_divisor_is_the_published_aggregation(world):
    contributions = world["contributions"]
    assert briefing.CONTRIBUTION_DIVISOR == 20 * 10 * 5 == 1000
    row = contributions.iloc[0]
    expected = row["compound"] / (briefing.CONTRIBUTION_DIVISOR
                                  * row["headlines_for_ticker_day"])
    assert row["contribution_c_h"] == pytest.approx(expected, abs=1e-18)


def test_a_heavily_covered_ticker_day_is_divided_by_its_headline_count(world):
    contributions = world["contributions"]
    loud = contributions[contributions["headlines_for_ticker_day"] > 5]
    assert not loud.empty, "the fixture must contain a heavily covered ticker-day"
    for _, row in loud.iterrows():
        assert row["contribution_c_h"] == pytest.approx(
            row["compound"] / (1000 * row["headlines_for_ticker_day"]), abs=1e-18)
    # One loud ticker-day carries no more weight than a quiet one.
    ticker_day = loud.groupby(["ticker", "trading_date"])["contribution_c_h"].sum()
    assert (ticker_day.abs() <= 1.0 / 1000 + 1e-15).all()


def test_window_positions_run_one_to_twenty(world):
    positions = sorted(world["contributions"]["window_position"].unique())
    assert positions == list(range(1, 21))
    raw = list(briefing.window_raw_dates(world["index"], world["briefing_date"]))
    for _, row in world["contributions"].head(50).iterrows():
        assert raw[int(row["window_position"]) - 1] == row["trading_date"]


def test_the_headline_hash_is_the_utf8_sha256_of_the_title():
    title = "Nvidia beats earnings, shares surge — up 24%"
    assert briefing.headline_sha256(title) == hashlib.sha256(
        title.encode("utf-8")).hexdigest()
    assert briefing.headline_sha256(title) != briefing.headline_sha256(title + " ")
    with pytest.raises(briefing.BriefingError, match="must be a string"):
        briefing.headline_sha256(None)


def test_a_failed_reconciliation_raises(world):
    with pytest.raises(briefing.BriefingError, match="exceeds the 1e-12 tolerance"):
        briefing.check_contribution_reconciliation(world["contributions"], 0.5)


# --- defect 3: a non-finite reconciliation must not pass -------------------

def test_a_missing_contribution_cannot_be_skipped_into_a_pass(world):
    """`Series.sum()` skips NaN, so half a window could sum to the right number."""
    contributions = world["contributions"].copy()
    mood = float(world["mood"][world["briefing_date"]])
    broken = contributions.copy()
    broken.loc[broken.index[:200], "contribution_c_h"] = np.nan
    assert abs(float(broken["contribution_c_h"].sum()) - mood) > 1e-9
    with pytest.raises(briefing.BriefingError, match="missing or non-numeric"):
        briefing.check_contribution_reconciliation(broken, mood)


@pytest.mark.parametrize(("mutate", "mood", "kwargs", "message"), [
    (lambda f: f.drop(columns=["contribution_c_h"]), 0.0, {}, "missing the contribution_c_h"),
    (lambda f: f.iloc[0:0], 0.0, {}, "no contribution row"),
    (lambda f: f.assign(contribution_c_h=np.nan), 0.0, {}, "missing or non-numeric"),
    (lambda f: f.assign(contribution_c_h="loud"), 0.0, {}, "missing or non-numeric"),
    (lambda f: f.assign(contribution_c_h=np.inf), 0.0, {}, "non-finite value"),
    (lambda f: f.assign(contribution_c_h=-np.inf), 0.0, {}, "non-finite value"),
    (lambda f: f, np.nan, {}, "displayed mood must be a finite number"),
    (lambda f: f, np.inf, {}, "displayed mood must be a finite number"),
    (lambda f: f, "0.1", {}, "displayed mood must be a finite number"),
    (lambda f: f, 0.0, {"tolerance": -1e-12}, "must not be negative"),
    (lambda f: f, 0.0, {"tolerance": np.nan}, "tolerance must be a finite number"),
    (lambda f: f, 0.0, {"tolerance": np.inf}, "tolerance must be a finite number"),
])
def test_a_broken_reconciliation_input_is_rejected(world, mutate, mood, kwargs, message):
    with pytest.raises(briefing.BriefingError, match=message):
        briefing.check_contribution_reconciliation(
            mutate(world["contributions"]), mood, **kwargs)


def test_a_zero_tolerance_is_allowed_and_still_exact(world):
    mood = float(world["contributions"]["contribution_c_h"].sum())
    assert briefing.check_contribution_reconciliation(
        world["contributions"], mood, tolerance=0.0) == 0.0


@pytest.mark.parametrize(("mutate", "message"), [
    (lambda f: f.drop(columns=["compound"]), "missing column"),
    (lambda f: f.assign(compound=np.nan), "non-finite compound"),
    (lambda f: f.assign(compound=np.inf), "non-finite compound"),
    (lambda f: f.assign(ticker="UNKNOWN"), "unmapped ticker"),
    (lambda f: f.assign(title=""), "missing or blank title"),
])
def test_broken_headlines_are_rejected(world, mutate, message):
    with pytest.raises(briefing.BriefingError, match=message):
        briefing.headline_contributions(
            mutate(world["headlines"]), SECTOR_MAP, world["raw_dates"])


def test_a_window_of_the_wrong_length_or_with_repeats_is_rejected(world):
    with pytest.raises(briefing.BriefingError, match="exactly 20 raw dates"):
        briefing.headline_contributions(
            world["headlines"], SECTOR_MAP, world["raw_dates"][:5])
    repeated = pd.DatetimeIndex([*world["raw_dates"][:19], world["raw_dates"][0]])
    with pytest.raises(briefing.BriefingError, match="repeats a raw date"):
        briefing.headline_contributions(world["headlines"], SECTOR_MAP, repeated)


@pytest.mark.parametrize(("mapping", "message"), [
    (SECTOR_MAP.iloc[:-1], "5 mapped tickers"),
    (SECTOR_MAP.iloc[:20], "covers 4 sector"),
    (pd.concat([SECTOR_MAP, pd.Series({"S0T0": "S9"})]), "more than once"),
])
def test_a_broken_sector_map_is_rejected(mapping, message):
    with pytest.raises(briefing.BriefingError, match=message):
        briefing.validate_sector_map(mapping)


def test_an_empty_window_is_rejected(world):
    far = pd.DatetimeIndex(pd.date_range("2035-01-01", periods=20, freq="B"))
    with pytest.raises(briefing.BriefingError, match="no scored headline"):
        briefing.headline_contributions(world["headlines"], SECTOR_MAP, far)


# ---------------------------------------------------------------------------
# 4. Sector evidence
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sector_evidence(world):
    return briefing.sector_window_evidence(
        world["contributions"], world["index"], SECTOR_MAP,
        world["briefing_date"], world["raw_dates"],
        expected_mood=float(world["mood"][world["briefing_date"]]),
        ticker_returns=world["returns"])


def test_the_sector_table_is_ten_rows_with_the_declared_columns(sector_evidence):
    assert len(sector_evidence) == briefing.EXPECTED_SECTORS == 10
    assert list(sector_evidence.columns) == briefing.SECTOR_EVIDENCE_COLUMNS
    assert sector_evidence["sector"].is_unique
    assert sorted(sector_evidence["sector"]) == SECTORS


def test_sector_contributions_reconcile_to_the_mood(sector_evidence, world):
    mood = float(world["mood"][world["briefing_date"]])
    total = float(sector_evidence["contribution_to_mood"].sum())
    assert abs(total - mood) <= briefing.CONTRIBUTION_TOLERANCE
    assert float(sector_evidence["contribution_share"].sum()) == pytest.approx(1.0, abs=1e-12)


def test_sector_ranks_follow_absolute_contribution(sector_evidence):
    ordered = sector_evidence.sort_values("sector_rank_in_window")
    magnitudes = ordered["contribution_to_mood"].abs().to_numpy()
    assert (np.diff(magnitudes) <= 1e-15).all()
    assert sorted(sector_evidence["sector_rank_in_window"]) == list(range(1, 11))


def test_sector_coverage_and_counts_are_consistent(sector_evidence, world):
    assert (sector_evidence["coverage_rate"] >= 0).all()
    assert (sector_evidence["coverage_rate"] <= 1).all()
    assert sector_evidence["n_headlines_in_window"].sum() == len(world["contributions"])
    assert np.isfinite(sector_evidence["sector_mean_return_window"].to_numpy()).all()


# --- defect 4: the sector table must verify the mood it describes ----------

def evidence_call(world, **overrides):
    """`sector_window_evidence` with the working arguments, one swapped out."""
    arguments = {
        "contributions": world["contributions"],
        "sector_index": world["index"],
        "sector_map": SECTOR_MAP,
        "briefing_date": world["briefing_date"],
        "raw_dates": world["raw_dates"],
        "expected_mood": float(world["mood"][world["briefing_date"]]),
        "ticker_returns": world["returns"],
    }
    arguments.update(overrides)
    return briefing.sector_window_evidence(
        arguments.pop("contributions"), arguments.pop("sector_index"),
        arguments.pop("sector_map"), arguments.pop("briefing_date"),
        arguments.pop("raw_dates"), **arguments)


def test_the_expected_mood_is_required(world):
    with pytest.raises(TypeError, match="expected_mood"):
        briefing.sector_window_evidence(
            world["contributions"], world["index"], SECTOR_MAP,
            world["briefing_date"], world["raw_dates"])


def test_the_sector_table_refuses_a_mood_it_cannot_rebuild(world):
    mood = float(world["mood"][world["briefing_date"]])
    with pytest.raises(briefing.BriefingError, match="exceeds the 1e-12 tolerance"):
        evidence_call(world, expected_mood=mood + 1e-6)
    with pytest.raises(briefing.BriefingError, match="exceeds the 1e-12 tolerance"):
        evidence_call(world, expected_mood=0.5)


@pytest.mark.parametrize("mood", [np.nan, np.inf, "0.1", None])
def test_a_non_finite_expected_mood_is_rejected(world, mood):
    with pytest.raises(briefing.BriefingError, match="expected mood must be a finite number"):
        evidence_call(world, expected_mood=mood)


@pytest.mark.parametrize(("mutate", "message"), [
    (lambda f: f.drop(columns=["ticker"]), "missing column"),
    (lambda f: f.drop(columns=["contribution_c_h"]), "missing column"),
    (lambda f: f.assign(contribution_c_h=np.nan), "missing or non-numeric"),
    (lambda f: f.assign(contribution_c_h=np.inf), "non-finite value"),
    (lambda f: f.assign(sector="S99"), "outside the sector map"),
])
def test_broken_contributions_are_rejected_by_the_sector_table(world, mutate, message):
    with pytest.raises(briefing.BriefingError, match=message):
        evidence_call(world, contributions=mutate(world["contributions"]))


def test_the_sector_index_must_cover_every_raw_date_and_sector(world):
    index = world["index"]
    inside = index[index["date"].isin(world["raw_dates"])]
    assert len(inside) == 20 * 10, "the fixture must hold a full window grid"

    dropped = index.drop(index=inside.index[:1])
    with pytest.raises(briefing.BriefingError, match="missing lagged sentiment value"):
        evidence_call(world, sector_index=dropped)

    duplicated = pd.concat([index, inside.head(1)], ignore_index=True)
    with pytest.raises(briefing.BriefingError, match=r"duplicate \(date, sector\) rows"):
        evidence_call(world, sector_index=duplicated)

    # A complete grid whose sector labels are not the mapped ones still fails.
    renamed = index.assign(sector=index["sector"].replace({"S9": "S9X"}))
    with pytest.raises(briefing.BriefingError, match="exactly one row for each"):
        evidence_call(world, sector_index=renamed)


@pytest.mark.parametrize("value", [np.nan, np.inf, "quiet"])
def test_a_non_finite_sector_index_value_is_rejected(world, value):
    index = world["index"].copy()
    index["raw_sentiment_index"] = index["raw_sentiment_index"].astype(object)
    inside = index[index["date"].isin(world["raw_dates"])]
    index.loc[inside.index[0], "raw_sentiment_index"] = value
    with pytest.raises(briefing.BriefingError, match="missing or non-finite raw_sentiment"):
        evidence_call(world, sector_index=index)


def test_a_sector_index_missing_a_column_is_rejected(world):
    with pytest.raises(briefing.BriefingError, match="sector index is missing column"):
        evidence_call(world, sector_index=world["index"].drop(columns=["raw_sentiment_index"]))


def test_the_ten_sector_rows_are_reconciled_independently(world, monkeypatch):
    """Step 9 must not lean on step 7: silence the headline check and it still fires."""
    monkeypatch.setattr(briefing, "check_contribution_reconciliation",
                        lambda *args, **kwargs: 0.0)
    with pytest.raises(briefing.BriefingError, match="ten sector rows sum to"):
        evidence_call(world, expected_mood=0.5)


def test_contribution_shares_sum_to_one(world, sector_evidence, monkeypatch):
    assert float(sector_evidence["contribution_share"].sum()) == pytest.approx(1.0, abs=1e-12)

    # Contributions that cancel to zero cannot carry a non-zero mood.
    zeroed = world["contributions"].assign(contribution_c_h=0.0)
    monkeypatch.setattr(briefing, "check_contribution_reconciliation",
                        lambda *args, **kwargs: 0.0)
    with pytest.raises(briefing.BriefingError, match="sum to zero against a displayed mood"):
        evidence_call(world, contributions=zeroed, expected_mood=1e-13)


def test_a_window_of_the_wrong_length_is_rejected_by_the_sector_table(world):
    with pytest.raises(briefing.BriefingError, match="exactly 20 raw dates"):
        evidence_call(world, raw_dates=world["raw_dates"][:5])


# ---------------------------------------------------------------------------
# 5. Event selection
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def events(world, sector_evidence):
    calendar = sorted(world["headlines"]["trading_date"].unique())
    return briefing.select_events(
        world["contributions"], sector_evidence, world["briefing_date"],
        ticker_returns=world["returns"], trading_calendar=calendar)


def test_exactly_six_events_three_per_tier(events):
    assert len(events) == briefing.EVENTS_PER_BRIEFING == 6
    counts = events["selection_tier"].value_counts().to_dict()
    assert counts == {briefing.TIER_SECTOR: 3, briefing.TIER_WINDOW: 3}
    assert list(events["event_rank"]) == [1, 2, 3, 4, 5, 6]
    assert list(events.columns) == briefing.PRIVATE_EVENT_COLUMNS


def test_no_headline_is_selected_twice(events):
    assert events["source_headline_sha256"].is_unique
    keys = ["ticker", "aligned_trading_date", "source_headline_sha256"]
    assert events[keys].drop_duplicates().shape[0] == 6


def test_the_sector_tier_takes_the_three_largest_sectors(events, sector_evidence):
    top = list(sector_evidence.sort_values("sector_rank_in_window")["sector"].head(3))
    chosen = list(events[events["selection_tier"] == briefing.TIER_SECTOR]["sector"])
    assert sorted(chosen) == sorted(top)


def test_the_window_tier_covers_the_three_fixed_groups(events):
    positions = list(events[events["selection_tier"] == briefing.TIER_WINDOW]
                     ["window_position"])
    assert len(positions) == 3
    for position, (first, last) in zip(positions, briefing.WINDOW_GROUPS, strict=True):
        assert first <= position <= last
    assert briefing.WINDOW_GROUPS == ((1, 7), (8, 14), (15, 20))


def test_each_tier_one_event_is_the_largest_in_its_sector(events, world):
    contributions = world["contributions"]
    for _, event in events[events["selection_tier"] == briefing.TIER_SECTOR].iterrows():
        inside = contributions[contributions["sector"] == event["sector"]]
        assert abs(event["contribution_c_h"]) == pytest.approx(
            float(inside["contribution_c_h"].abs().max()), abs=1e-18)


def test_selection_is_deterministic_and_order_independent(world, sector_evidence):
    calendar = sorted(world["headlines"]["trading_date"].unique())
    first = briefing.select_events(world["contributions"], sector_evidence,
                                   world["briefing_date"], ticker_returns=world["returns"],
                                   trading_calendar=calendar)
    shuffled = world["contributions"].sample(frac=1.0, random_state=5).reset_index(drop=True)
    second = briefing.select_events(shuffled, sector_evidence, world["briefing_date"],
                                    ticker_returns=world["returns"],
                                    trading_calendar=calendar)
    pd.testing.assert_frame_equal(first, second)


def test_a_tie_between_two_headlines_breaks_on_the_declared_order(world, sector_evidence):
    """Equal magnitudes must resolve by date, sector, ticker, then hash."""
    contributions = world["contributions"].copy()
    magnitude = float(contributions["contribution_c_h"].abs().max()) * 2
    rows = contributions.index[:2]
    contributions.loc[rows, "contribution_c_h"] = magnitude
    contributions.loc[rows, "sector"] = contributions.loc[rows[0], "sector"]
    chosen = briefing.select_events(contributions, sector_evidence, world["briefing_date"])
    tied = contributions.loc[rows].rename(columns={"trading_date": "aligned_trading_date"})
    expected = tied.sort_values(["aligned_trading_date", "sector", "ticker",
                                 "source_headline_sha256"]).iloc[0]
    assert expected["source_headline_sha256"] in set(chosen["source_headline_sha256"])


def test_event_returns_use_the_aligned_and_next_trading_dates(events, world):
    returns = world["returns"].set_index(["ticker", "date"])["daily_return"]
    calendar = pd.DatetimeIndex(sorted(world["headlines"]["trading_date"].unique()))
    for _, event in events.iterrows():
        aligned = pd.Timestamp(event["aligned_trading_date"])
        assert event["ticker_return_aligned_date"] == pytest.approx(
            float(returns[(event["ticker"], aligned)]), abs=1e-15)
        later = calendar[calendar > aligned]
        if len(later):
            assert event["ticker_return_next_trading_date"] == pytest.approx(
                float(returns[(event["ticker"], later.min())]), abs=1e-15)


def test_returns_are_missing_rather_than_zero_when_not_supplied(world, sector_evidence):
    events = briefing.select_events(world["contributions"], sector_evidence,
                                    world["briefing_date"])
    assert events["ticker_return_aligned_date"].isna().all()
    assert events["ticker_return_next_trading_date"].isna().all()
    assert not (events["ticker_return_aligned_date"] == 0).any()


def test_broken_ticker_returns_are_rejected(world, sector_evidence):
    returns = world["returns"]
    with pytest.raises(briefing.BriefingError, match="missing column"):
        briefing.select_events(world["contributions"], sector_evidence,
                               world["briefing_date"],
                               ticker_returns=returns.drop(columns=["daily_return"]))
    duplicated = pd.concat([returns, returns.head(1)], ignore_index=True)
    with pytest.raises(briefing.BriefingError, match="duplicate"):
        briefing.select_events(world["contributions"], sector_evidence,
                               world["briefing_date"], ticker_returns=duplicated)
    broken = returns.copy()
    broken.loc[0, "daily_return"] = np.inf
    with pytest.raises(briefing.BriefingError, match="non-finite"):
        briefing.select_events(world["contributions"], sector_evidence,
                               world["briefing_date"], ticker_returns=broken)


def test_an_empty_window_group_is_reported(world, sector_evidence):
    thin = world["contributions"][world["contributions"]["window_position"] <= 7]
    with pytest.raises(briefing.BriefingError, match="window positions 8-14"):
        briefing.select_events(thin, sector_evidence, world["briefing_date"])


# ---------------------------------------------------------------------------
# 6. Window, ticker and date lineage
# ---------------------------------------------------------------------------

def test_contributions_from_another_window_are_rejected(world):
    """Valid arithmetic on the wrong month must not become this month's evidence."""
    moved = world["contributions"].assign(trading_date=pd.Timestamp("2035-01-01"))
    assert float(moved["contribution_c_h"].sum()) == pytest.approx(
        float(world["contributions"]["contribution_c_h"].sum()), abs=1e-18)
    with pytest.raises(briefing.BriefingError, match="dated outside the declared briefing"):
        evidence_call(world, contributions=moved)


def test_a_single_stray_contribution_date_is_rejected(world):
    strayed = world["contributions"].copy()
    strayed.loc[strayed.index[0], "trading_date"] = pd.Timestamp("2035-01-01")
    with pytest.raises(briefing.BriefingError, match="dated outside the declared briefing"):
        evidence_call(world, contributions=strayed)


@pytest.mark.parametrize(("value", "message"), [
    (pd.NaT, "missing date"),
    (None, "missing date"),
    ("the second Friday", "cannot be read"),
])
def test_missing_or_unparsable_contribution_dates_are_rejected(world, value, message):
    broken = world["contributions"].copy()
    broken["trading_date"] = broken["trading_date"].astype(object)
    broken.loc[broken.index[0], "trading_date"] = value
    with pytest.raises(briefing.BriefingError, match=message):
        evidence_call(world, contributions=broken)


def test_a_quiet_raw_date_with_no_headline_is_allowed(world):
    """A date nobody wrote about contributes zero; it is not an error."""
    contributions = world["contributions"]
    quiet = contributions[contributions["window_position"] != 4]
    assert len(quiet) < len(contributions)
    mood = float(quiet["contribution_c_h"].sum())
    frame = evidence_call(world, contributions=quiet, expected_mood=mood)
    assert len(frame) == 10


@pytest.mark.parametrize(("mutate", "message"), [
    # A cyclic shift stays inside 1..20 and still contradicts every date.
    (lambda f: f.assign(window_position=(f["window_position"] % 20) + 1),
     "does not match the position"),
    (lambda f: f.assign(window_position=0), "must run from 1 to 20"),
    (lambda f: f.assign(window_position=21), "must run from 1 to 20"),
    (lambda f: f.assign(window_position=2.5), "must be a whole number"),
    (lambda f: f.assign(window_position=np.nan), "missing or non-numeric window_position"),
])
def test_a_window_position_that_contradicts_its_date_is_rejected(world, mutate, message):
    with pytest.raises(briefing.BriefingError, match=message):
        evidence_call(world, contributions=mutate(world["contributions"]))


def test_a_ticker_from_another_sector_is_rejected(world):
    """The sector column must be what the map says, not what the row claims."""
    contributions = world["contributions"].copy()
    row = contributions.index[0]
    original = contributions.loc[row, "sector"]
    stranger = next(t for t, s in SECTOR_MAP.items() if s != original)
    contributions.loc[row, "ticker"] = stranger        # sector column left untouched
    assert contributions.loc[row, "sector"] == original
    with pytest.raises(briefing.BriefingError, match="but the row claims"):
        evidence_call(world, contributions=contributions)


@pytest.mark.parametrize(("value", "message"), [
    (None, "missing ticker"),
    ("", "blank ticker"),
    ("   ", "blank ticker"),
    ("NOT_A_TICKER", "unmapped ticker"),
])
def test_a_missing_blank_or_unmapped_ticker_is_rejected(world, value, message):
    contributions = world["contributions"].copy()
    contributions["ticker"] = contributions["ticker"].astype(object)
    contributions.loc[contributions.index[0], "ticker"] = value
    with pytest.raises(briefing.BriefingError, match=message):
        evidence_call(world, contributions=contributions)


def test_a_briefing_date_unrelated_to_the_window_is_rejected(world):
    """Evidence labelled with the wrong date is worse than no evidence."""
    for wrong in ("2035-01-01", world["briefing_date"] + pd.Timedelta(days=1)):
        with pytest.raises(briefing.BriefingError, match="not an observed signal date"):
            evidence_call(world, briefing_date=wrong)

    observed = observed_dates(world["index"])
    earlier = observed[observed.get_loc(world["briefing_date"]) - 1]
    with pytest.raises(briefing.BriefingError, match="not the window"):
        evidence_call(world, briefing_date=earlier)


def test_reordered_raw_dates_are_rejected_rather_than_sorted(world):
    reversed_dates = pd.DatetimeIndex(list(world["raw_dates"])[::-1])
    assert sorted(reversed_dates) == sorted(world["raw_dates"])
    with pytest.raises(briefing.BriefingError, match="not the window"):
        evidence_call(world, raw_dates=reversed_dates)

    swapped = list(world["raw_dates"])
    swapped[3], swapped[4] = swapped[4], swapped[3]
    with pytest.raises(briefing.BriefingError, match="not the window"):
        evidence_call(world, raw_dates=pd.DatetimeIndex(swapped))


def test_a_shifted_twenty_date_window_is_rejected(world):
    observed = observed_dates(world["index"])
    end = observed.get_loc(world["raw_dates"][-1])
    shifted = observed[end - 20:end]                   # 20 dates, one step early
    assert len(shifted) == 20 and not shifted.equals(pd.DatetimeIndex(world["raw_dates"]))
    with pytest.raises(briefing.BriefingError, match="not the window"):
        evidence_call(world, raw_dates=shifted)


def test_a_window_with_a_duplicate_or_missing_date_is_rejected(world):
    repeated = pd.DatetimeIndex([*world["raw_dates"][:19], world["raw_dates"][0]])
    with pytest.raises(briefing.BriefingError, match="repeats a raw date"):
        evidence_call(world, raw_dates=repeated)
    with pytest.raises(briefing.BriefingError, match="missing date"):
        evidence_call(world, raw_dates=[pd.NaT, *world["raw_dates"][1:]])


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------

BANNED_CALLS = {
    ".to_csv(": r"\.\s*to_csv\s*\(",
    "open(": r"\bopen\s*\(",
    "read_csv": r"\bread_csv\b",
    "read_parquet": r"\bread_parquet\b",
    "Path(": r"\bPath\s*\(",
    "requests": r"\brequests\b",
    "urlopen": r"\burlopen\b",
    "st.": r"\bst\s*\.",
}


def code_only(source: str) -> str:
    """The source with docstrings, string literals and comments removed.

    Scanning raw source gives false positives, because prose such as "loudest."
    contains "st.". Tokens are rejoined with spaces so that word boundaries in
    the patterns below cannot match across an attribute access such as
    "best.copy()".
    """
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return " ".join(
        token.string for token in tokens
        if token.type not in (tokenize.STRING, tokenize.COMMENT)
    )


def banned_hits(source: str) -> list:
    code = code_only(source)
    return [name for name, pattern in BANNED_CALLS.items() if re.search(pattern, code)]


def test_the_module_writes_nothing_and_reads_nothing():
    source = (ROOT / "src" / "briefing.py").read_text(encoding="utf-8")
    assert banned_hits(source) == []

    imports = [line.strip() for line in source.splitlines()
               if line.strip().startswith(("import ", "from "))]
    for line in imports:
        for banned in ("streamlit", "pathlib", "os", "requests", "data_access"):
            assert banned not in line, line


def test_the_purity_scan_catches_real_input_and_output():
    guilty = (
        '''"""A docstring mentioning the loudest sector and st. nothing else."""\n'''
        "import streamlit as st\n"
        "def go(frame, name):\n"
        "    st.write(frame)\n"
        "    frame.to_csv(name)\n"
        "    with open(name) as handle:\n"
        "        return handle.read()\n"
    )
    assert sorted(banned_hits(guilty)) == [".to_csv(", "open(", "st."]
    assert banned_hits('''"""prose: the loudest sector, requests and read_csv."""\n''') == []


def test_no_public_function_mutates_its_inputs(world, sector_evidence):
    headlines = world["headlines"].copy(deep=True)
    index = world["index"].copy(deep=True)
    contributions = world["contributions"].copy(deep=True)
    returns = world["returns"].copy(deep=True)

    briefing.headline_contributions(world["headlines"], SECTOR_MAP, world["raw_dates"])
    briefing.briefing_windows(world["index"], [world["briefing_date"]])
    briefing.sector_window_evidence(world["contributions"], world["index"], SECTOR_MAP,
                                    world["briefing_date"], world["raw_dates"],
                                    expected_mood=float(world["mood"][world["briefing_date"]]),
                                    ticker_returns=world["returns"])
    briefing.select_events(world["contributions"], sector_evidence, world["briefing_date"],
                           ticker_returns=world["returns"])

    pd.testing.assert_frame_equal(world["headlines"], headlines)
    pd.testing.assert_frame_equal(world["index"], index)
    pd.testing.assert_frame_equal(world["contributions"], contributions)
    pd.testing.assert_frame_equal(world["returns"], returns)


def test_the_title_is_private_and_never_in_the_writable_columns():
    assert "title" not in briefing.EVENT_COLUMNS
    assert briefing.PRIVATE_EVENT_COLUMNS[-1] == "title"
    assert set(briefing.EVENT_COLUMNS) < set(briefing.PRIVATE_EVENT_COLUMNS)
    assert "source_headline_sha256" in briefing.EVENT_COLUMNS


# ---------------------------------------------------------------------------
# 7. The private summary workspace and the summary verifier
# ---------------------------------------------------------------------------

# One synthetic headline and one acceptable human-style summary of it. Nothing
# here is a real briefing summary: these are fixtures for the gates, and no
# `verified_by` in this file names a real person.
FIXTURE_TITLE = "S0T0 Holdings reports quarterly revenue of $5 million, up 24% on the year"
FIXTURE_SUMMARY = "S0T0 Holdings: revenue $5 million, up 24%."
FIXTURE_VERIFIER = "TEST FIXTURE - not a real reviewer"
FIXTURE_VERIFIED_ON = "2026-03-09"


def workspace_row(**overrides) -> dict:
    row = {
        "briefing_date": pd.Timestamp("2021-06-18"),
        "event_rank": 1,
        "selection_tier": briefing.TIER_SECTOR,
        "sector": "S0",
        "ticker": "S0T0",
        "source_publication_date": pd.Timestamp("2021-06-16", tz="UTC"),
        "aligned_trading_date": pd.Timestamp("2021-06-17"),
        "window_position": 20,
        "contribution_c_h": 0.00012,
        "share_of_window_mood": 0.0031,
        "ticker_return_aligned_date": 0.004,
        "ticker_return_next_trading_date": -0.002,
        "publisher": "Test Wire",
        "source_url": "https://news.test/S0T0/20210616/0",
        "source_headline_sha256": briefing.headline_sha256(FIXTURE_TITLE),
        "title": FIXTURE_TITLE,
        "event_summary": FIXTURE_SUMMARY,
        "verified_by": FIXTURE_VERIFIER,
        "verified_on": FIXTURE_VERIFIED_ON,
    }
    row.update(overrides)
    return row


def one_briefing(**overrides) -> pd.DataFrame:
    """Six rows for a single date: three sector-tier, three window-tier."""
    rows = []
    for rank in range(1, 7):
        title = f"{FIXTURE_TITLE} part {rank}"
        rows.append(workspace_row(
            event_rank=rank,
            selection_tier=briefing.TIER_SECTOR if rank <= 3 else briefing.TIER_WINDOW,
            window_position=rank + 2,
            title=title,
            source_headline_sha256=briefing.headline_sha256(title),
            **overrides))
    return pd.DataFrame(rows)[briefing.SUMMARY_WORKSPACE_COLUMNS]


def verify_one(**overrides) -> pd.DataFrame:
    """Verify a single row by padding the briefing out to its six ranks."""
    frame = one_briefing()
    for column, value in overrides.items():
        frame[column] = frame[column].astype(object)   # a bad value may not fit the dtype
        frame.loc[0, column] = value
    return briefing.verify_event_summaries(frame)


def test_the_workspace_carries_the_title_and_blank_authoring_fields(world, sector_evidence):
    events = briefing.select_events(world["contributions"], sector_evidence,
                                    world["briefing_date"])
    before = events.copy(deep=True)
    workspace = briefing.summary_workspace(events)

    assert list(workspace.columns) == briefing.SUMMARY_WORKSPACE_COLUMNS
    assert "title" in workspace.columns
    for column in briefing.SUMMARY_AUTHORED_COLUMNS:
        assert (workspace[column] == "").all(), f"{column} must start blank"
    assert workspace["title"].tolist() == events["title"].tolist()
    pd.testing.assert_frame_equal(events, before)          # the input is untouched


def test_the_workspace_never_invents_what_a_person_must_write(world, sector_evidence):
    events = briefing.select_events(world["contributions"], sector_evidence,
                                    world["briefing_date"])
    written = events.assign(event_summary="a person wrote this", verified_by="A Person",
                            verified_on="2026-03-09")
    workspace = briefing.summary_workspace(written)
    assert (workspace["event_summary"] == "a person wrote this").all()
    assert (workspace["verified_by"] == "A Person").all()

    partial = events.assign(event_summary=[None] * len(events))
    assert (briefing.summary_workspace(partial)["event_summary"] == "").all()

    with pytest.raises(briefing.BriefingError, match="missing column"):
        briefing.summary_workspace(events.drop(columns=["title"]))


def test_a_valid_human_summary_passes_and_returns_only_public_columns():
    frame = briefing.verify_event_summaries(one_briefing())
    assert list(frame.columns) == briefing.EVENT_SUMMARY_COLUMNS
    assert len(frame) == 6
    assert (frame["observation_note"] == briefing.OBSERVATION_NOTE).all()
    assert (frame["publisher_display"] == "Test Wire").all()
    assert (frame["verified_on"] == FIXTURE_VERIFIED_ON).all()
    assert frame["summary_word_count"].iloc[0] == briefing.summary_word_count(FIXTURE_SUMMARY)
    assert "title" not in frame.columns


def test_the_word_count_rule_is_the_documented_one():
    assert briefing.summary_word_count("up 24% on the year") == 5
    assert briefing.summary_word_count("  spaced   out  ") == 2
    assert briefing.summary_word_count("- - -") == 0
    assert "letter or digit" in briefing.SUMMARY_WORD_RULE


# --- what a summary may not do --------------------------------------------

def test_a_hash_that_does_not_match_the_title_is_rejected():
    with pytest.raises(briefing.BriefingError, match="does not match the title"):
        verify_one(source_headline_sha256=briefing.headline_sha256("another headline"))


@pytest.mark.parametrize("summary", ["", "   ", None])
def test_an_empty_summary_is_rejected(summary):
    with pytest.raises(briefing.BriefingError, match=r"event_summary is (empty|missing)"):
        verify_one(event_summary=summary)


def test_a_summary_no_shorter_than_its_headline_is_rejected():
    padded = FIXTURE_TITLE + " part 1 and then some additional words to make it longer"
    with pytest.raises(briefing.BriefingError, match="must be shorter"):
        verify_one(event_summary=padded)


def test_an_exact_copy_of_the_title_is_rejected():
    with pytest.raises(briefing.BriefingError, match=r"must be shorter|copy of the headline"):
        verify_one(event_summary=FIXTURE_TITLE + " part 1")


def test_a_five_word_verbatim_run_is_rejected():
    """Four source words in a row is summarising; five is redistribution."""
    four = "S0T0 posted revenue of $5 million."
    assert briefing._word_tokens(four)[1:] == ["posted", "revenue", "of", "5", "million"]
    briefing.verify_event_summaries(one_briefing().assign(event_summary=four))

    five = "S0T0 posted quarterly revenue of $5 million."
    with pytest.raises(briefing.BriefingError, match="consecutive source words") as raised:
        verify_one(event_summary=five)
    assert "quarterly revenue of 5 million" in str(raised.value)


@pytest.mark.parametrize(("summary", "invented"), [
    ("S0T0 Holdings reported revenue for Microsoft.", "microsoft"),
    ("S0T0 Holdings reported revenue alongside NVDA.", "nvda"),
    ("S0T0 Holdings reported revenue of $5 million, 31% higher.", "31"),
    ("S0T0 Holdings reported revenue of $9 million.", "9"),
    ("S0T0 Holdings reported revenue of $5 billion.", "billion"),
    ("S0T0 Holdings reported revenue of 5 million euros, 24% higher.", "eur"),
    ("S0T0 Holdings reported revenue of $5 million and 30 bps of margin.", "bps"),
])
def test_an_invented_fact_is_rejected(summary, invented):
    with pytest.raises(briefing.BriefingError, match="do not support") as raised:
        verify_one(event_summary=summary)
    assert invented in str(raised.value)


@pytest.mark.parametrize("summary", [
    "Microsoft reported S0T0 revenue of $5 million.",
    "Microsoft's S0T0 revenue was $5 million.",
    "Microsoft’s S0T0 revenue was $5 million.",      # noqa: RUF001 - typographic, on purpose
    "Microsoftʼs S0T0 revenue was $5 million.",      # noqa: RUF001 - typographic, on purpose
])
def test_an_invented_name_is_rejected_wherever_it_sits(summary):
    """A name is no less invented for opening the sentence or being possessive."""
    with pytest.raises(briefing.BriefingError, match="do not support") as raised:
        verify_one(event_summary=summary)
    assert "microsoft" in str(raised.value)


@pytest.mark.parametrize("summary", [
    "S0T0 Holdings revenue was $5 million.",           # a supported name, mid-sentence
    "Holdings revenue at S0T0 was $5 million.",        # the same name, opening
    "S0T0 Holdings' revenue was $5 million.",          # a supported possessive
    "The S0T0 revenue was $5 million.",                # a function word may open
    "Revenue at S0T0 was $5 million.",                 # a source noun may open
])
def test_a_supported_name_still_passes_at_any_position(summary):
    frame = briefing.verify_event_summaries(one_briefing().assign(event_summary=summary))
    assert len(frame) == 6


def test_the_sentence_opener_list_holds_only_function_words():
    """The exemption must never cover something that could be a company name."""
    assert "microsoft" not in briefing.SENTENCE_OPENERS
    assert {"the", "a", "this", "after"} <= briefing.SENTENCE_OPENERS
    assert all(word.islower() and word.isalpha() for word in briefing.SENTENCE_OPENERS)


@pytest.mark.parametrize("summary", [
    "S0T0 Holdings revenue USD 5 million, up 24 percent.",
    "S0T0 Holdings revenue $5m, up 24 per cent.",
    "S0T0 Holdings revenue reached 5 million dollars, 24 pct higher.",
    "S0T0 Holdings revenue $5m, up 24 percentage points on the year.",
])
def test_supported_equivalent_notation_is_accepted(summary):
    frame = briefing.verify_event_summaries(one_briefing().assign(event_summary=summary))
    assert len(frame) == 6


def test_equivalent_units_are_documented_both_ways():
    def folded(text):
        return sorted(briefing._canonical_tokens(text))

    assert folded("35 basis points") == folded("35bps") == ["35", "bps"]
    assert folded("$5m") == folded("5 million dollars") == ["$", "5", "million"]
    assert folded("24 percent") == folded("24%") == ["%", "24"]
    assert folded("EUR 5") == folded("5 euros")


@pytest.mark.parametrize("phrase", briefing.BANNED_SUMMARY_PHRASES)
def test_every_banned_phrase_is_rejected(phrase):
    summary = f"S0T0 Holdings revenue {phrase} in the quarter."
    with pytest.raises(briefing.BriefingError, match="causal, predictive or advisory"):
        verify_one(event_summary=summary)


@pytest.mark.parametrize("harmless", [
    "S0T0 Holdings revenue rose in droves across the quarter.",
    "S0T0 Holdings listed opportunities and predicted nothing.",
    "S0T0 Holdings triggering nothing, the revenue was reported.",
])
def test_a_word_containing_a_banned_substring_is_not_rejected(harmless):
    frame = briefing.verify_event_summaries(one_briefing().assign(event_summary=harmless))
    assert len(frame) == 6


# --- who verified, and when ------------------------------------------------

@pytest.mark.parametrize("name", [*briefing.AUTOMATED_VERIFIER_NAMES,
                                  "Claude Opus", "an AI assistant", "Automated Verifier"])
def test_an_automated_verifier_identity_is_rejected(name):
    with pytest.raises(briefing.BriefingError, match="automated identity"):
        verify_one(verified_by=name)


@pytest.mark.parametrize("name", [
    "AI", "AI reviewer", "GPT", "GPT-5", "LLM", "Claude", "ChatGPT",
    "gpt-5", "an LLM wrote this", "Reviewed by AI",
])
def test_the_named_automated_identities_are_rejected(name):
    with pytest.raises(briefing.BriefingError, match="automated identity"):
        verify_one(verified_by=name)


@pytest.mark.parametrize("name", [
    "Robert Abbott", "Bottomley Reviewer", "A. Codexter",
    "Aisha Rahman", "Gemma Laing", "Bailey Machin", "Maintainer of records",
])
def test_a_human_name_holding_a_banned_substring_is_accepted(name):
    frame = briefing.verify_event_summaries(one_briefing().assign(verified_by=name))
    assert (frame["verified_by"] == name).all()


@pytest.mark.parametrize("value", ["", None, np.nan])
def test_a_missing_verifier_is_rejected(value):
    with pytest.raises(briefing.BriefingError, match=r"verified_by is (empty|missing)"):
        verify_one(verified_by=value)


@pytest.mark.parametrize("value", ["", None, np.nan, pd.NaT])
def test_a_missing_verification_date_is_rejected(value):
    with pytest.raises(briefing.BriefingError, match="verified_on is missing"):
        verify_one(verified_on=value)


@pytest.mark.parametrize("value", ["09/03/2026", "2026-13-01", "9 March 2026", "2026-02-30"])
def test_an_invalid_verification_date_is_rejected(value):
    with pytest.raises(briefing.BriefingError, match="ISO calendar date"):
        verify_one(verified_on=value)


def test_the_verifier_never_defaults_the_human_fields():
    """A blank workspace must fail, not acquire an author."""
    blank = one_briefing().assign(event_summary="", verified_by="", verified_on="")
    with pytest.raises(briefing.BriefingError):
        briefing.verify_event_summaries(blank)
    assert "gates, not proof" in briefing.VERIFICATION_LIMIT_NOTE


# --- structural gates ------------------------------------------------------

def test_bad_ranks_and_tier_counts_are_rejected():
    wrong_rank = one_briefing()
    wrong_rank.loc[0, "event_rank"] = 7
    with pytest.raises(briefing.BriefingError, match="event ranks must be 1 to 6"):
        briefing.verify_event_summaries(wrong_rank)

    wrong_tier = one_briefing()
    wrong_tier.loc[0, "selection_tier"] = briefing.TIER_WINDOW
    with pytest.raises(briefing.BriefingError, match="sector-tier and 3 window-tier"):
        briefing.verify_event_summaries(wrong_tier)

    unknown = one_briefing()
    unknown.loc[0, "selection_tier"] = "headline"
    with pytest.raises(briefing.BriefingError, match="not a known tier"):
        briefing.verify_event_summaries(unknown)


def test_duplicate_keys_and_hashes_are_rejected():
    duplicate_rank = one_briefing()
    duplicate_rank.loc[1, "event_rank"] = 1
    with pytest.raises(briefing.BriefingError, match=r"repeat a \(briefing_date, event_rank\)"):
        briefing.verify_event_summaries(duplicate_rank)

    duplicate_hash = one_briefing()
    duplicate_hash.loc[1, "title"] = duplicate_hash.loc[0, "title"]
    duplicate_hash.loc[1, "source_headline_sha256"] = duplicate_hash.loc[0,
                                                                        "source_headline_sha256"]
    with pytest.raises(briefing.BriefingError, match="summarised twice"):
        briefing.verify_event_summaries(duplicate_hash)


@pytest.mark.parametrize("value", [0, 21, 2.5, np.nan])
def test_a_bad_window_position_is_rejected(value):
    with pytest.raises(briefing.BriefingError, match="window_position"):
        verify_one(window_position=value)


@pytest.mark.parametrize("column", ["contribution_c_h", "share_of_window_mood",
                                    "ticker_return_aligned_date",
                                    "ticker_return_next_trading_date"])
@pytest.mark.parametrize("value", [np.nan, np.inf, "loud"])
def test_a_non_finite_number_is_rejected(column, value):
    with pytest.raises(briefing.BriefingError, match="must be a finite number"):
        verify_one(**{column: value})


def test_a_headline_published_after_its_aligned_date_is_rejected():
    with pytest.raises(briefing.BriefingError, match="after its aligned trading date"):
        verify_one(source_publication_date=pd.Timestamp("2021-06-18", tz="UTC"))


def test_a_headline_published_on_its_aligned_date_is_accepted():
    frame = briefing.verify_event_summaries(one_briefing().assign(
        source_publication_date=pd.Timestamp("2021-06-17", tz="UTC")))
    assert len(frame) == 6


@pytest.mark.parametrize("url", [
    "", None, "news.test/S0T0", "ftp://news.test/S0T0", "javascript:alert(1)",
    "https://", "http:///story", "https:// example.com/story", "ftp://example.com/story",
    "https://exa\tmple.com/story", "https://example.com/sto\x01ry", "http://",
])
def test_a_missing_or_structurally_invalid_url_is_rejected(url):
    """Prefix matching alone would accept a link naming no host at all."""
    with pytest.raises(briefing.BriefingError, match="source_url"):
        verify_one(source_url=url)


@pytest.mark.parametrize("url", [
    "https://news.test/S0T0/20210616/0",
    "http://news.test/story",
    "HTTPS://News.Test/S0T0",
    "https://news.test:8443/S0T0?id=4#top",
])
def test_a_well_formed_http_url_still_passes(url):
    frame = briefing.verify_event_summaries(one_briefing().assign(source_url=url))
    assert (frame["source_url"] == url).all()


@pytest.mark.parametrize("value", [None, "", "   ", np.nan])
def test_a_missing_publisher_falls_back_to_the_fixed_label(value):
    frame = briefing.verify_event_summaries(one_briefing().assign(publisher=value))
    assert (frame["publisher_display"] == briefing.PUBLISHER_MISSING).all()
    assert (frame["publisher"] == "").all()
    assert briefing.PUBLISHER_MISSING == "Publisher not recorded"


def test_the_observation_note_refuses_to_claim_causation():
    note = briefing.OBSERVATION_NOTE.lower()
    assert "not proof" in note and "caused" in note
    frame = briefing.verify_event_summaries(one_briefing())
    assert frame["observation_note"].nunique() == 1


# --- programme mode --------------------------------------------------------

def complete_programme() -> pd.DataFrame:
    """Seventy-two synthetic rows across the twelve established dates."""
    frames = []
    for date in PRODUCTION_DATES:
        frame = one_briefing()
        frame["briefing_date"] = pd.Timestamp(date)
        frame["title"] = [f"{FIXTURE_TITLE} part {rank} on {date}" for rank in range(1, 7)]
        frame["source_headline_sha256"] = [briefing.headline_sha256(t) for t in frame["title"]]
        frame["source_publication_date"] = pd.Timestamp(date, tz="UTC") - pd.Timedelta(days=3)
        frame["aligned_trading_date"] = pd.Timestamp(date) - pd.Timedelta(days=1)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_a_complete_programme_of_seventy_two_summaries_passes():
    frame = briefing.verify_event_summaries(
        complete_programme(), complete_programme=True,
        briefing_dates=pd.to_datetime(PRODUCTION_DATES))
    assert len(frame) == 72
    assert frame["briefing_date"].nunique() == 12
    counts = frame["selection_tier"].value_counts().to_dict()
    assert counts == {briefing.TIER_SECTOR: 36, briefing.TIER_WINDOW: 36}
    assert not frame.duplicated(["briefing_date", "event_rank"]).any()


def test_the_established_dates_are_one_canonical_definition():
    assert len(briefing.ESTABLISHED_BRIEFING_DATES) == 12
    assert isinstance(briefing.ESTABLISHED_BRIEFING_DATES, tuple)   # immutable
    assert list(briefing.ESTABLISHED_BRIEFING_DATES) == sorted(
        briefing.ESTABLISHED_BRIEFING_DATES)
    if MOOD_STATES.exists():                                        # pragma: no branch
        selected = briefing.select_briefing_dates(
            pd.read_csv(MOOD_STATES, parse_dates=["date"]))
        assert [f"{d:%Y-%m-%d}" for d in selected["briefing_date"]] == list(
            briefing.ESTABLISHED_BRIEFING_DATES)


def test_twelve_arbitrary_dates_cannot_authorise_a_programme():
    """Twelve of anything is not the programme; only the established twelve are."""
    invented = [f"2024-{month:02d}-05" for month in range(1, 13)]
    workspace = complete_programme()
    replaced = []
    for original, substitute in zip(briefing.ESTABLISHED_BRIEFING_DATES, invented,
                                    strict=True):
        block = workspace[workspace["briefing_date"] == pd.Timestamp(original)].copy()
        block["briefing_date"] = pd.Timestamp(substitute)
        replaced.append(block)
    moved = pd.concat(replaced, ignore_index=True)
    assert moved["briefing_date"].nunique() == 12 and len(moved) == 72

    with pytest.raises(briefing.BriefingError, match="exactly the 12 established"):
        briefing.verify_event_summaries(moved, complete_programme=True)
    # Nor may the caller re-declare the programme to match its own dates.
    with pytest.raises(briefing.BriefingError, match="does not match the established"):
        briefing.verify_event_summaries(moved, complete_programme=True,
                                        briefing_dates=pd.to_datetime(invented))
    # The same rows still verify one date at a time in the smaller mode.
    assert len(briefing.verify_event_summaries(moved)) == 72


def test_one_swapped_date_is_enough_to_fail_the_programme():
    workspace = complete_programme()
    swapped = workspace["briefing_date"] == pd.Timestamp(
        briefing.ESTABLISHED_BRIEFING_DATES[0])
    workspace.loc[swapped, "briefing_date"] = pd.Timestamp("2021-01-08")
    with pytest.raises(briefing.BriefingError, match="exactly the 12 established") as raised:
        briefing.verify_event_summaries(workspace, complete_programme=True)
    assert "2021-01-07" in str(raised.value) and "2021-01-08" in str(raised.value)


def test_an_incomplete_programme_is_rejected():
    eleven = complete_programme()
    eleven = eleven[eleven["briefing_date"] != pd.Timestamp(PRODUCTION_DATES[-1])]
    for kwargs in ({"briefing_dates": pd.to_datetime(PRODUCTION_DATES)}, {}):
        with pytest.raises(briefing.BriefingError, match="exactly the 12 established"):
            briefing.verify_event_summaries(eleven, complete_programme=True, **kwargs)


def test_one_briefing_alone_is_fine_in_the_smaller_mode():
    """Unit tests must not have to build 72 rows to check one date."""
    frame = briefing.verify_event_summaries(one_briefing())
    assert len(frame) == 6
    with pytest.raises(briefing.BriefingError, match="exactly the 12 established"):
        briefing.verify_event_summaries(one_briefing(), complete_programme=True)


def test_an_empty_or_malformed_workspace_is_rejected():
    with pytest.raises(briefing.BriefingError, match="holds no row"):
        briefing.verify_event_summaries(one_briefing().iloc[0:0])
    with pytest.raises(briefing.BriefingError, match="missing column"):
        briefing.verify_event_summaries(one_briefing().drop(columns=["verified_on"]))


# --- the redistribution boundary -------------------------------------------

def test_no_headline_alias_column_survives_into_the_public_result():
    frame = briefing.verify_event_summaries(one_briefing())
    aliases = {"title", "headline", "headline_text", "source_title", "original_title",
               "body", "article", "article_text", "summary_source", "raw_title"}
    assert set(frame.columns) & aliases == set()
    assert list(frame.columns) == briefing.EVENT_SUMMARY_COLUMNS


def test_nothing_writes_a_verifier_identity_for_the_author(world, sector_evidence):
    """No path in the module may fill in who verified a summary."""
    events = briefing.select_events(world["contributions"], sector_evidence,
                                    world["briefing_date"])
    workspace = briefing.summary_workspace(events)
    assert (workspace["verified_by"] == "").all()
    assert (workspace["verified_on"] == "").all()
    with pytest.raises(briefing.BriefingError, match="verified_by is empty"):
        briefing.verify_event_summaries(one_briefing().assign(verified_by=""))

    source = (ROOT / "src" / "briefing.py").read_text(encoding="utf-8")
    assigned = re.findall(r'"verified_(?:by|on)":\s*([^,\n]+)', source)
    assert assigned == ["verified_by", "verified_on"], assigned


def test_the_public_output_carries_strictly_less_source_text_than_the_workspace():
    workspace = complete_programme()
    frame = briefing.verify_event_summaries(
        workspace, complete_programme=True, briefing_dates=pd.to_datetime(PRODUCTION_DATES))

    assert "title" not in frame.columns
    assert set(frame.columns) & {"headline", "headline_text", "body", "article"} == set()

    published = " ".join(
        str(value) for column in frame.columns for value in frame[column].tolist())
    for title in workspace["title"]:
        assert title not in published, "the headline must not survive in any column"
        words = briefing._word_tokens(title)
        printed = " ".join(briefing._word_tokens(published))
        for start in range(len(words) - briefing.MAX_VERBATIM_RUN):
            run = " ".join(words[start:start + briefing.MAX_VERBATIM_RUN + 1])
            assert run not in printed, run
    assert frame["source_headline_sha256"].is_unique


def test_the_verifier_does_not_mutate_its_workspace():
    workspace = one_briefing()
    before = workspace.copy(deep=True)
    briefing.verify_event_summaries(workspace)
    pd.testing.assert_frame_equal(workspace, before)


def test_the_summary_functions_stay_pure():
    source = (ROOT / "src" / "briefing.py").read_text(encoding="utf-8")
    assert banned_hits(source) == []
    for name in ("summary_workspace", "verify_event_summaries", "summary_word_count"):
        assert callable(getattr(briefing, name))
        assert name in briefing.__all__


# ---------------------------------------------------------------------------
# 8. The concise spoken transcript
# ---------------------------------------------------------------------------

# Six distinguishable synthetic summaries, and returns that exercise every way a
# figure can read: up, down and flat.
FIXTURE_RETURNS = [(0.004, -0.002), (-0.0125, 0.0), (0.0, 0.0),
                   (0.031, 0.0006), (-0.05, 0.004), (0.0009, -0.011)]


def verified_events(date: str = "2021-06-18") -> pd.DataFrame:
    """Six verified public summaries for one date, each one distinguishable."""
    frame = one_briefing()
    frame["briefing_date"] = pd.Timestamp(date)
    frame["title"] = [f"{FIXTURE_TITLE} part {rank} on {date}" for rank in range(1, 7)]
    frame["source_headline_sha256"] = [briefing.headline_sha256(t) for t in frame["title"]]
    frame["event_summary"] = [f"S0T0 revenue $5 million, part {rank}."
                              for rank in range(1, 7)]
    frame["source_publication_date"] = pd.Timestamp(date, tz="UTC") - pd.Timedelta(days=3)
    frame["aligned_trading_date"] = pd.Timestamp(date) - pd.Timedelta(days=1)
    frame["ticker_return_aligned_date"] = [same for same, _ in FIXTURE_RETURNS]
    frame["ticker_return_next_trading_date"] = [nxt for _, nxt in FIXTURE_RETURNS]
    return briefing.verify_event_summaries(frame)


def date_rows(date: str = "2021-06-18", mood: float = 0.100223,
              median: float = 0.078053) -> pd.DataFrame:
    return pd.DataFrame([{
        "briefing_date": pd.Timestamp(date), "quarter": "2021Q2",
        "aggregate_mood": mood, "expanding_median": median,
        "absolute_deviation": abs(mood - median), "selection_rule": briefing.SELECTION_RULE,
    }])


def sector_rows(date: str = "2021-06-18") -> pd.DataFrame:
    return pd.DataFrame([{
        "briefing_date": pd.Timestamp(date), "sector": f"S{index}",
        "window_mean_lagged_index": 0.05 - index * 0.004,
        "contribution_to_mood": 0.02 - index * 0.002, "contribution_share": 0.1,
        "sector_rank_in_window": index + 1, "n_headlines_in_window": 40 - index,
        "ticker_days_with_news": 80, "coverage_rate": 0.8,
        "sector_mean_return_window": 0.001,
    } for index in range(10)])


def transcript_inputs(date: str = "2021-06-18", **date_overrides):
    return date_rows(date, **date_overrides), sector_rows(date), verified_events(date)


def build_one(**overrides):
    dates, sectors, events = transcript_inputs()
    dates = overrides.get("briefing_dates", dates)
    sectors = overrides.get("sector_evidence", sectors)
    events = overrides.get("event_summaries", events)
    return briefing.build_briefing_transcripts(
        dates, sectors, events,
        complete_programme=overrides.get("complete_programme", False))


def test_one_briefing_date_gives_exactly_one_transcript():
    frame = build_one()
    assert len(frame) == 1
    assert list(frame.columns) == briefing.TRANSCRIPT_COLUMNS
    row = frame.iloc[0]
    assert row["target_seconds"] == 75
    assert row["words_per_minute"] == 150
    assert row["template_version"] == briefing.TRANSCRIPT_TEMPLATE_VERSION
    assert row["events_cited"] == 6
    assert row["banned_phrase_check_passed"] and row["entity_check_passed"]
    assert "length_variant" not in frame.columns          # one version, nothing to choose


def test_the_transcript_follows_the_fixed_structure():
    text = build_one().iloc[0]["transcript"]
    assert text.startswith("Market mood briefing for 18 June 2021, a look back at news")
    for required in ("not a live market update",
                     "twenty trading days",
                     "most associated with that reading",
                     "association, not causation",
                     "VADER scores the wording of headlines",
                     "does not measure what investors were thinking, feeling or doing",
                     "evidence ends on 29 December 2023",
                     "educational, not investment advice"):
        assert required in text, required
    assert "c_h" not in text and "mood_20d" not in text   # no developer terminology
    assert "compound" not in text and "expanding median" not in text


def test_all_six_summaries_appear_once_each_in_rank_order():
    text = build_one().iloc[0]["transcript"]
    positions = []
    for rank in range(1, 7):
        summary = f"S0T0 revenue $5 million, part {rank}."
        assert text.count(summary) == 1, summary
        positions.append(text.index(summary))
    assert positions == sorted(positions)
    for word in briefing.RANK_WORDS:
        assert text.count(f"{word}, S0T0 in ") == 1


def test_the_transcript_carries_no_title_or_headline_alias():
    dates, sectors, events = transcript_inputs()
    workspace_titles = one_briefing()["title"].tolist()
    frame = briefing.build_briefing_transcripts(dates, sectors, events)
    text = frame.iloc[0]["transcript"]
    for title in workspace_titles:
        assert title not in text
        words = briefing._word_tokens(title)
        spoken = " ".join(briefing._word_tokens(text))
        for start in range(len(words) - briefing.MAX_VERBATIM_RUN):
            run = " ".join(words[start:start + briefing.MAX_VERBATIM_RUN + 1])
            assert run not in spoken, run
    assert set(frame.columns) & set(briefing.FORBIDDEN_SOURCE_COLUMNS) == set()


def test_a_workspace_frame_is_refused_outright():
    """The private title must never even reach the builder."""
    dates, sectors, _ = transcript_inputs()
    workspace = one_briefing().assign(briefing_date=pd.Timestamp("2021-06-18"))
    with pytest.raises(briefing.BriefingError, match="private source text"):
        briefing.build_briefing_transcripts(dates, sectors, workspace)


def test_the_hash_is_the_utf8_sha256_of_the_exact_transcript():
    row = build_one().iloc[0]
    assert row["transcript_sha256"] == hashlib.sha256(
        row["transcript"].encode("utf-8")).hexdigest()
    assert row["transcript_sha256"] != hashlib.sha256(
        (row["transcript"] + " ").encode("utf-8")).hexdigest()


def test_the_word_count_and_estimate_describe_the_text():
    row = build_one().iloc[0]
    assert row["word_count"] == briefing.summary_word_count(row["transcript"])
    assert row["estimated_seconds"] == pytest.approx(
        round(row["word_count"] / 150 * 60, 1), abs=1e-9)
    low, high = briefing.TRANSCRIPT_WORD_RANGE
    assert low <= row["word_count"] <= high


# --- determinism -----------------------------------------------------------

def test_rebuilding_and_reversing_the_input_order_gives_identical_bytes():
    dates, sectors, events = transcript_inputs()
    first = briefing.build_briefing_transcripts(dates, sectors, events)
    again = briefing.build_briefing_transcripts(dates, sectors, events)
    reversed_inputs = briefing.build_briefing_transcripts(
        dates.iloc[::-1], sectors.iloc[::-1], events.iloc[::-1])
    pd.testing.assert_frame_equal(first, again)
    pd.testing.assert_frame_equal(first, reversed_inputs)
    assert first.iloc[0]["transcript"].encode("utf-8") == \
        reversed_inputs.iloc[0]["transcript"].encode("utf-8")


def test_the_builder_does_not_mutate_its_inputs():
    dates, sectors, events = transcript_inputs()
    before = (dates.copy(deep=True), sectors.copy(deep=True), events.copy(deep=True))
    briefing.build_briefing_transcripts(dates, sectors, events)
    for held, original in zip((dates, sectors, events), before, strict=True):
        pd.testing.assert_frame_equal(held, original)


@pytest.mark.parametrize(("mood", "median", "expected"), [
    (0.10, 0.07, "above its historical middle"),
    (0.05, 0.07, "below its historical middle"),
    (0.07, 0.07, "level with its historical middle"),
])
def test_the_reading_is_placed_against_its_own_history(mood, median, expected):
    frame = build_one(briefing_dates=date_rows(mood=mood, median=median))
    assert expected in frame.iloc[0]["transcript"]


def test_returns_read_the_same_way_every_time():
    text = build_one().iloc[0]["transcript"]
    assert "Its shares rose 0.4 percent that day." in text
    assert "Its shares fell 1.2 percent that day." in text
    assert "Its shares did not move that day." in text
    assert briefing._spoken_return(0.0) == "did not move"
    assert briefing._spoken_return(-0.00004) == "did not move"     # rounds to flat
    assert briefing._spoken_return(0.031) == "rose 3.1 percent"


def test_only_the_three_sector_tier_events_narrate_a_return():
    """The concise version reads three figures, not twelve."""
    events = verified_events()
    text = build_one(event_summaries=events).iloc[0]["transcript"]
    assert text.count("Its shares ") == 3
    assert "the next." not in text                      # no next-day narration
    narrated = events[events["selection_tier"] == briefing.TIER_SECTOR]
    assert sorted(narrated["event_rank"]) == [1, 2, 3]
    for _, event in narrated.iterrows():
        assert briefing._spoken_return(event["ticker_return_aligned_date"]) in text
    for _, event in events[events["selection_tier"] == briefing.TIER_WINDOW].iterrows():
        summary = str(event["event_summary"])
        after = text[text.index(summary) + len(summary):]
        assert not after.startswith(" Its shares")


def test_the_date_is_spoken_without_the_machine_locale():
    assert briefing._spoken_date(pd.Timestamp("2023-10-04")) == "4 October 2023"
    assert briefing._spoken_date("2021-01-07") == "7 January 2021"


# --- failing closed --------------------------------------------------------

def test_the_wrong_number_of_events_fails():
    dates, sectors, events = transcript_inputs()
    with pytest.raises(briefing.BriefingError, match="needs 6 verified events"):
        briefing.build_briefing_transcripts(dates, sectors, events.iloc[:5])


def test_broken_event_ranks_fail():
    dates, sectors, events = transcript_inputs()
    broken = events.copy()
    broken.loc[0, "event_rank"] = 6
    with pytest.raises(briefing.BriefingError, match=r"could not be resolved|ranks must be"):
        briefing.build_briefing_transcripts(dates, sectors, broken)


def test_disagreeing_briefing_dates_fail():
    dates, sectors, events = transcript_inputs()
    moved = events.assign(briefing_date=pd.Timestamp("2021-06-21"))
    with pytest.raises(briefing.BriefingError, match="disagree across the three inputs"):
        briefing.build_briefing_transcripts(dates, sectors, moved)
    with pytest.raises(briefing.BriefingError, match="disagree across the three inputs"):
        briefing.build_briefing_transcripts(
            dates, sectors.assign(briefing_date=pd.Timestamp("2021-06-21")), events)


@pytest.mark.parametrize("column", ["aggregate_mood", "expanding_median"])
@pytest.mark.parametrize("value", [np.nan, np.inf, "loud"])
def test_a_non_finite_reading_fails(column, value):
    dates = date_rows()
    dates[column] = dates[column].astype(object)
    dates.loc[0, column] = value
    with pytest.raises(briefing.BriefingError, match="must be a finite number"):
        build_one(briefing_dates=dates)


def test_a_non_finite_narrated_return_fails():
    events = verified_events()
    events["ticker_return_aligned_date"] = events["ticker_return_aligned_date"].astype(object)
    events.loc[0, "ticker_return_aligned_date"] = np.nan
    with pytest.raises(briefing.BriefingError, match="must be a finite number"):
        build_one(event_summaries=events)


def test_the_next_day_figure_is_still_validated_upstream():
    """It is not spoken, but a broken value never reaches the public frame."""
    workspace = one_briefing()
    workspace["ticker_return_next_trading_date"] = \
        workspace["ticker_return_next_trading_date"].astype(object)
    workspace.loc[0, "ticker_return_next_trading_date"] = np.inf
    with pytest.raises(briefing.BriefingError, match="must be a finite number"):
        briefing.verify_event_summaries(workspace)


@pytest.mark.parametrize(("frame_name", "column"), [
    ("briefing_dates", "aggregate_mood"), ("sector_evidence", "sector_rank_in_window"),
    ("event_summaries", "event_summary"),
])
def test_a_missing_input_column_fails(frame_name, column):
    dates, sectors, events = transcript_inputs()
    frames = {"briefing_dates": dates, "sector_evidence": sectors, "event_summaries": events}
    frames[frame_name] = frames[frame_name].drop(columns=[column])
    with pytest.raises(briefing.BriefingError, match="missing column"):
        briefing.build_briefing_transcripts(frames["briefing_dates"],
                                            frames["sector_evidence"],
                                            frames["event_summaries"])


def test_too_few_sector_rows_fail():
    dates, sectors, events = transcript_inputs()
    with pytest.raises(briefing.BriefingError, match=r"holds 2 row\(s\), expected 10"):
        briefing.build_briefing_transcripts(dates, sectors.head(2), events)


@pytest.mark.parametrize("smuggled", [
    "Microsoft revenue was reported.",
    "Revenue at Microsoft was reported.",
    "S0T0 and NVDA revenue was reported.",
    "S0T0 revenue was 42 million.",
])
def test_an_unsupported_entity_never_reaches_the_transcript(smuggled):
    """Entities are settled against the headline, in the private workspace."""
    workspace = one_briefing()
    workspace.loc[0, "event_summary"] = smuggled
    with pytest.raises(briefing.BriefingError, match="do not support"):
        briefing.verify_event_summaries(workspace)

    # And because the summary never passes verification, no public frame carrying
    # it can be assembled: the transcript layer is never asked to judge it.
    verified = verified_events()
    verified.loc[0, "event_summary"] = smuggled
    with pytest.raises(briefing.BriefingError, match="does not match the hash"):
        build_one(event_summaries=verified)


def test_a_source_supported_name_passes_both_layers():
    """A verified summary may name the company the headline named."""
    title = "Apple reports quarterly revenue of $5 million, up 24% on the year"
    workspace = one_briefing()
    workspace.loc[0, "title"] = title
    workspace.loc[0, "source_headline_sha256"] = briefing.headline_sha256(title)
    workspace.loc[0, "event_summary"] = "Apple: revenue $5 million, up 24%."
    workspace["briefing_date"] = pd.Timestamp("2021-06-18")

    verified = briefing.verify_event_summaries(workspace)
    assert verified.loc[0, "event_summary"] == "Apple: revenue $5 million, up 24%."
    assert "title" not in verified.columns

    text = build_one(event_summaries=verified).iloc[0]["transcript"]
    assert text.count("Apple: revenue $5 million, up 24%.") == 1
    assert title not in text                       # the headline itself never appears


def test_a_summary_changed_after_verification_is_refused():
    verified = verified_events()
    verified.loc[0, "event_summary"] = "S0T0 revenue $5 million, part 9."
    with pytest.raises(briefing.BriefingError, match="changed since verification"):
        build_one(event_summaries=verified)


def test_the_summary_hash_is_the_utf8_sha256_of_the_summary():
    verified = verified_events()
    for _, event in verified.iterrows():
        assert event["event_summary_sha256"] == hashlib.sha256(
            event["event_summary"].encode("utf-8")).hexdigest()
    assert "event_summary_sha256" in briefing.EVENT_SUMMARY_COLUMNS


def test_a_figure_the_template_introduces_fails_closed(monkeypatch):
    """The fixed wording may not grow a number that no verified row supports."""
    monkeypatch.setattr(briefing, "TRANSCRIPT_TONE_NOTE",
                        "The tone score rose 12 percent across the Nasdaq.")
    with pytest.raises(briefing.BriefingError, match="does not support") as raised:
        build_one()
    assert "12" in str(raised.value) and "nasdaq" in str(raised.value)


def test_a_summarys_own_figures_are_taken_from_the_verified_layer():
    """Numbers inside a summary were checked against the headline upstream."""
    text = build_one().iloc[0]["transcript"]
    assert "$5 million" in text          # supported by the headline, unreachable here
    assert briefing.verify_event_summaries is not None


@pytest.mark.parametrize("phrase", ["because", "drove", "should buy", "will rise",
                                    "bullish", "guaranteed"])
def test_causal_wording_is_stopped_in_the_workspace(phrase):
    workspace = one_briefing()
    workspace.loc[0, "event_summary"] = f"S0T0 revenue {phrase} in the quarter."
    with pytest.raises(briefing.BriefingError,
                       match="causal, predictive or advisory language"):
        briefing.verify_event_summaries(workspace)


@pytest.mark.parametrize("phrase", ["as a result", "on the back of", "sparked",
                                    "sent shares", "in response", "thanks to"])
def test_transcript_level_causal_wording_fails_closed(phrase):
    """Wording the summary gate does not list must still not be read aloud."""
    workspace = one_briefing()
    workspace["briefing_date"] = pd.Timestamp("2021-06-18")
    workspace.loc[0, "event_summary"] = f"S0T0 revenue rose {phrase} the quarter."
    verified = briefing.verify_event_summaries(workspace)     # passes the summary gate
    with pytest.raises(briefing.BriefingError,
                       match="causal, predictive or advisory language"):
        build_one(event_summaries=verified)


def test_an_empty_summary_or_input_fails():
    events = verified_events()
    events.loc[0, "event_summary"] = "   "
    with pytest.raises(briefing.BriefingError, match="no summary to read out"):
        build_one(event_summaries=events)
    with pytest.raises(briefing.BriefingError, match="hold no row"):
        build_one(briefing_dates=date_rows().iloc[0:0])


def test_a_transcript_outside_the_sixty_to_ninety_second_band_fails():
    assert briefing.TRANSCRIPT_WORD_RANGE == (150, 225)
    assert briefing.TRANSCRIPT_SECONDS_RANGE == (60.0, 90.0)
    assert briefing.TRANSCRIPT_WORD_RANGE[0] / 150 * 60 == 60.0
    assert briefing.TRANSCRIPT_WORD_RANGE[1] / 150 * 60 == 90.0

    for summary_template, title_template in (
            ("S0T0 revenue rose again, part {rank}, and rose again, and rose again, and "
             "rose again, and again.",
             "S0T0 Holdings reports quarterly revenue of $5 million, up 24% on the year, "
             "part {rank}, once more with feeling and then some"),
            ("Revenue rose.", "{fixture} part {rank}")):     # too short to be a briefing
        workspace = one_briefing()
        workspace["title"] = [title_template.format(rank=rank, fixture=FIXTURE_TITLE)
                              for rank in range(1, 7)]
        workspace["source_headline_sha256"] = [briefing.headline_sha256(title)
                                               for title in workspace["title"]]
        workspace["event_summary"] = [summary_template.format(rank=rank)
                                      for rank in range(1, 7)]
        workspace["briefing_date"] = pd.Timestamp("2021-06-18")
        events = briefing.verify_event_summaries(workspace)
        with pytest.raises(briefing.BriefingError, match="must be 150 to 225 words"):
            build_one(event_summaries=events)


def test_a_tampered_hash_is_caught(monkeypatch):
    """The recorded hash must describe the text that ships with it."""
    real = briefing._transcript_for_one_date

    def tampered(*args, **kwargs):
        row = real(*args, **kwargs)
        row["transcript_sha256"] = hashlib.sha256(b"a different transcript").hexdigest()
        return row

    monkeypatch.setattr(briefing, "_transcript_for_one_date", tampered)
    with pytest.raises(briefing.BriefingError, match="hash does not match"):
        build_one()


# --- programme mode --------------------------------------------------------

def programme_inputs():
    dates, sectors, events = [], [], []
    for date in briefing.ESTABLISHED_BRIEFING_DATES:
        dates.append(date_rows(date))
        sectors.append(sector_rows(date))
        events.append(verified_events(date))
    return (pd.concat(dates, ignore_index=True), pd.concat(sectors, ignore_index=True),
            pd.concat(events, ignore_index=True))


def test_every_transcript_is_a_sixty_to_ninety_second_read():
    """The product promise, checked on every fixture this file builds."""
    for frame in (build_one(),
                  briefing.build_briefing_transcripts(*programme_inputs(),
                                                      complete_programme=True)):
        assert (frame["target_seconds"] == 75).all()
        assert (frame["words_per_minute"] == 150).all()
        assert frame["word_count"].between(150, 225).all(), frame["word_count"].tolist()
        assert frame["estimated_seconds"].between(60.0, 90.0).all(), \
            frame["estimated_seconds"].tolist()


def test_every_transcript_names_vader():
    for frame in (build_one(),
                  briefing.build_briefing_transcripts(*programme_inputs())):
        assert frame["transcript"].str.count("VADER").eq(1).all()
        assert frame["transcript"].str.contains(
            "VADER scores the wording of headlines").all()
    assert "vader" in briefing.TEMPLATE_VOCABULARY     # never a stray acronym


# --- sector evidence structure ---------------------------------------------

def test_duplicate_sectors_fail():
    sectors = sector_rows()
    sectors.loc[9, "sector"] = "S0"
    with pytest.raises(briefing.BriefingError, match="repeats sector"):
        build_one(sector_evidence=sectors)


def test_a_blank_sector_name_fails():
    sectors = sector_rows()
    sectors.loc[3, "sector"] = "  "
    with pytest.raises(briefing.BriefingError, match="blank sector name"):
        build_one(sector_evidence=sectors)


def test_duplicate_ranks_fail():
    sectors = sector_rows()
    sectors.loc[9, "sector_rank_in_window"] = 1
    with pytest.raises(briefing.BriefingError, match="ranks must be 1 to 10"):
        build_one(sector_evidence=sectors)


@pytest.mark.parametrize("value", [np.nan, np.inf, "second"])
def test_a_missing_or_unreadable_rank_fails(value):
    sectors = sector_rows()
    sectors["sector_rank_in_window"] = sectors["sector_rank_in_window"].astype(object)
    sectors.loc[0, "sector_rank_in_window"] = value
    with pytest.raises(briefing.BriefingError, match="missing or not a finite number"):
        build_one(sector_evidence=sectors)


def test_a_non_integral_rank_fails():
    sectors = sector_rows()
    sectors["sector_rank_in_window"] = sectors["sector_rank_in_window"].astype(float)
    sectors.loc[0, "sector_rank_in_window"] = 1.5
    with pytest.raises(briefing.BriefingError, match="not a whole number"):
        build_one(sector_evidence=sectors)


def test_a_rank_outside_one_to_ten_fails():
    sectors = sector_rows()
    sectors.loc[0, "sector_rank_in_window"] = 11
    with pytest.raises(briefing.BriefingError, match="ranks must be 1 to 10"):
        build_one(sector_evidence=sectors)


def test_the_wrong_number_of_sector_rows_fails():
    sectors = pd.concat([sector_rows(), sector_rows().head(1)], ignore_index=True)
    with pytest.raises(briefing.BriefingError, match=r"holds 11 row\(s\), expected 10"):
        build_one(sector_evidence=sectors)


def test_an_event_sector_absent_from_the_sector_table_fails():
    events = verified_events()
    events["sector"] = events["sector"].astype(object)
    events.loc[0, "sector"] = "S99"
    with pytest.raises(briefing.BriefingError, match="do not appear in this date's sector"):
        build_one(event_summaries=events)


def test_sector_row_order_does_not_change_the_transcript():
    dates, sectors, events = transcript_inputs()
    straight = briefing.build_briefing_transcripts(dates, sectors, events)
    shuffled = briefing.build_briefing_transcripts(
        dates, sectors.sample(frac=1.0, random_state=7), events)
    pd.testing.assert_frame_equal(straight, shuffled)


def test_the_three_named_sectors_are_the_top_three_ranks():
    sectors = sector_rows()
    sectors["sector_rank_in_window"] = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
    text = build_one(sector_evidence=sectors).iloc[0]["transcript"]
    assert "were S9, S8 and S7." in text


def test_the_established_programme_gives_twelve_transcripts():
    dates, sectors, events = programme_inputs()
    frame = briefing.build_briefing_transcripts(dates, sectors, events,
                                                complete_programme=True)
    assert len(frame) == 12
    assert [f"{d:%Y-%m-%d}" for d in frame["briefing_date"]] == list(
        briefing.ESTABLISHED_BRIEFING_DATES)
    assert frame["transcript_sha256"].is_unique
    assert (frame["events_cited"] == 6).all()
    assert frame["transcript"].str.contains("18 June 2021").sum() == 1


def test_an_arbitrary_twelve_date_programme_fails():
    dates, sectors, events = programme_inputs()
    invented = [f"2024-{month:02d}-05" for month in range(1, 13)]
    swap = dict(zip(briefing.ESTABLISHED_BRIEFING_DATES,
                    pd.to_datetime(invented), strict=True))
    for frame in (dates, sectors, events):
        frame["briefing_date"] = frame["briefing_date"].map(
            lambda value: swap[f"{value:%Y-%m-%d}"])
    assert dates["briefing_date"].nunique() == 12
    with pytest.raises(briefing.BriefingError, match="exactly the 12 established"):
        briefing.build_briefing_transcripts(dates, sectors, events, complete_programme=True)
    # The same rows still build one transcript per date in the ordinary mode.
    assert len(briefing.build_briefing_transcripts(dates, sectors, events)) == 12


def test_an_incomplete_programme_fails():
    dates, sectors, events = programme_inputs()
    last = pd.Timestamp(briefing.ESTABLISHED_BRIEFING_DATES[-1])
    trimmed = [frame[frame["briefing_date"] != last] for frame in (dates, sectors, events)]
    with pytest.raises(briefing.BriefingError, match="exactly the 12 established"):
        briefing.build_briefing_transcripts(*trimmed, complete_programme=True)


def test_the_builder_writes_nothing_and_verifies_nobody():
    source = (ROOT / "src" / "briefing.py").read_text(encoding="utf-8")
    assert banned_hits(source) == []
    assert "build_briefing_transcripts" in briefing.__all__
    tree = ast.parse(source)
    builders = [node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef)
                and node.name in ("build_briefing_transcripts", "_transcript_for_one_date")]
    assert len(builders) == 2
    for node in builders:
        touched = names_used(node)
        assert touched & {"verified_by", "verified_on", "event_summary"} <= {"event_summary"}
        assert not touched & {"open", "urlopen", "requests", "to_csv", "randint", "now",
                              "today", "random", "shuffle"}


# ---------------------------------------------------------------------------
# Offline
# ---------------------------------------------------------------------------

# Reaching any of these means reaching for the downloaded source bundle.
DOWNLOAD_PATH_NAMES = frozenset({
    "foundation", "build_data_foundation", "data_access", "etl",
    "requests", "urllib", "urlopen", "urlretrieve",
})


def names_used(node: ast.AST) -> set:
    used = set()
    for inner in ast.walk(node):
        if isinstance(inner, ast.Name):
            used.add(inner.id)
        elif isinstance(inner, ast.Attribute):
            used.add(inner.attr)
        elif isinstance(inner, ast.Import):
            used.update(alias.name.split(".")[0] for alias in inner.names)
        elif isinstance(inner, ast.ImportFrom):
            used.update(alias.name for alias in inner.names)
            if inner.module:
                used.add(inner.module.split(".")[0])
    return used


def test_the_download_path_is_reachable_only_from_the_manual_diagnostic():
    """No collected test, fixture or helper may touch the source bundle."""
    tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    guilty = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found = names_used(node) & DOWNLOAD_PATH_NAMES
            if found:
                guilty[node.name] = sorted(found)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            assert not names_used(node) & DOWNLOAD_PATH_NAMES, ast.unparse(node)
    assert set(guilty) <= {"real_data_replay"}, guilty
    assert guilty.get("real_data_replay"), "the diagnostic should be the one place they appear"


def test_the_network_guard_is_really_on():
    """The guard is asserted, not assumed: the suite is offline by construction."""
    with pytest.raises(RuntimeError, match="network connection"):
        socket.create_connection(("example.invalid", 80))
    with pytest.raises(RuntimeError, match="network connection"):
        socket.socket().connect(("example.invalid", 80))


def test_the_offline_checks_cover_the_production_dates_and_windows():
    """The committed artifacts, not the bundle, carry the production evidence."""
    if not (MOOD_STATES.exists() and SECTOR_INDEX.exists()):        # pragma: no cover
        pytest.skip("derived artifacts not built")
    dates = briefing.select_briefing_dates(pd.read_csv(MOOD_STATES, parse_dates=["date"]))
    windows = briefing.briefing_windows(
        pd.read_csv(SECTOR_INDEX, parse_dates=["date"]), dates["briefing_date"])
    assert [f"{d:%Y-%m-%d}" for d in dates["briefing_date"]] == PRODUCTION_DATES
    assert (windows["n_observed_dates"] == 20).all()
    assert (windows["signal_window_end"] == windows["briefing_date"]).all()
    assert (windows["latest_raw_headline_date"] < windows["briefing_date"]).all()


# ---------------------------------------------------------------------------
# Manual read-only diagnostic - needs the source bundle, never collected
# ---------------------------------------------------------------------------

def real_data_replay() -> dict:
    """Replay all twelve briefings over the real headlines. Writes nothing.

    Run with `python tests/test_briefing.py --replay`. It is deliberately not a
    pytest test: it downloads and scores the source bundle, and the permanent
    suite must stay offline.
    """
    from src import foundation, sentiment

    data = foundation.build_data_foundation()
    panel = data.headline_panel
    scored = sentiment.score_headlines(panel)
    scored["url"] = panel["url"].to_numpy()          # score_headlines drops url
    returns = data.equity_returns_wide.stack().rename("daily_return").reset_index()
    returns.columns = ["date", "ticker", "daily_return"]
    index = pd.read_csv(SECTOR_INDEX, parse_dates=["date"])

    dates = briefing.select_briefing_dates(pd.read_csv(MOOD_STATES, parse_dates=["date"]))
    worst, sector_worst, events_seen = 0.0, 0.0, 0
    tiers = {briefing.TIER_SECTOR: 0, briefing.TIER_WINDOW: 0}
    for _, row in dates.iterrows():
        mood = float(row["aggregate_mood"])
        raw = briefing.window_raw_dates(index, row["briefing_date"])
        contributions = briefing.headline_contributions(scored, data.sector_map, raw)
        worst = max(worst, briefing.check_contribution_reconciliation(contributions, mood))
        evidence = briefing.sector_window_evidence(
            contributions, index, data.sector_map, row["briefing_date"], raw,
            expected_mood=mood, ticker_returns=returns)
        sector_worst = max(sector_worst,
                           abs(float(evidence["contribution_to_mood"].sum()) - mood))
        events = briefing.select_events(
            contributions, evidence, row["briefing_date"], ticker_returns=returns,
            trading_calendar=data.equity_trading_calendar)
        events_seen += len(events)
        for tier, count in events["selection_tier"].value_counts().items():
            tiers[tier] += int(count)
    return {
        "dates": [f"{d:%Y-%m-%d}" for d in dates["briefing_date"]],
        "events": events_seen, "tiers": tiers,
        "max_headline_error": worst, "max_sector_error": sector_worst,
    }


if __name__ == "__main__":
    if "--replay" in sys.argv:
        result = real_data_replay()
        print(f"dates ({len(result['dates'])}): {result['dates']}")
        print(f"events: {result['events']}  tiers: {result['tiers']}")
        print(f"max headline reconciliation error: {result['max_headline_error']:.3e}")
        print(f"max sector reconciliation error  : {result['max_sector_error']:.3e}")
        raise SystemExit(0)
    raise SystemExit(pytest.main([__file__, "-q"]))
