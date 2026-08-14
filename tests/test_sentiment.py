"""Sector sentiment index invariants.

The aggregation, grid, and lag tests use a stub analyser with hand-chosen
scores, so the expected index values are arithmetic rather than whatever VADER
happens to say. Two tests exercise the real lexicon (skipped if it is not
installed), and one runs the whole build on the hosted data.

    python -m pytest -q tests/test_sentiment.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import sentiment

SECTORS = {
    "AAA": "Tech", "BBB": "Tech", "CCC": "Tech", "DDD": "Tech", "EEE": "Tech",
    "FFF": "Energy", "GGG": "Energy", "HHH": "Energy", "III": "Energy", "JJJ": "Energy",
}
SECTOR_MAP = pd.Series(SECTORS, name="sector").rename_axis("ticker")
# Thu, Fri, (weekend), Mon, Tue - the calendar the lag tests rely on.
TRADING_DATES = pd.DatetimeIndex(
    pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
)


class StubAnalyser:
    """Scores by exact title lookup and records every string it was handed."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.seen: list[str] = []

    def polarity_scores(self, text: str) -> dict[str, float]:
        self.seen.append(text)
        return {"compound": self.scores[text]}


def headline_panel(rows: list[tuple]) -> pd.DataFrame:
    """rows: (trading_date, published_date, ticker, title)."""
    records = []
    for trading_date, published, ticker, title in rows:
        records.append({
            "date": pd.Timestamp(published),
            "date_published_utc": pd.Timestamp(published, tz="UTC"),
            "ticker": ticker,
            "sector": SECTORS[ticker],
            "title": title,
            "url": "http://example.test",
            "publisher": "Test Wire",
            "trading_date": pd.Timestamp(trading_date),
        })
    return pd.DataFrame(records)


def build(rows, scores, calendar=TRADING_DATES):
    panel = headline_panel(rows)
    analyser = StubAnalyser(scores)
    index, diagnostics = sentiment.build_sector_sentiment_index(
        panel, calendar, SECTOR_MAP, analyser=analyser
    )
    return index, diagnostics, analyser


# ---------------------------------------------------------------------------
# Scoring: raw text in, bounded scores out
# ---------------------------------------------------------------------------

RAW_TITLE = "NVDA's Q3 Beat: 'Stunning' Demand -- Shares SURGE 24%!"


def test_raw_casing_and_punctuation_reach_the_analyser_unchanged():
    panel = headline_panel([("2020-01-03", "2020-01-03", "AAA", RAW_TITLE)])
    analyser = StubAnalyser({RAW_TITLE: 0.5})
    scored = sentiment.score_headlines(panel, analyser=analyser)

    assert analyser.seen == [RAW_TITLE]          # not lowercased, not stripped
    assert scored["title"].iloc[0] == RAW_TITLE
    assert any(c.isupper() for c in analyser.seen[0])
    assert "!" in analyser.seen[0] and "'" in analyser.seen[0]
    assert scored[sentiment.COMPOUND_COLUMN].iloc[0] == 0.5
    # The input frame is untouched.
    assert panel["title"].iloc[0] == RAW_TITLE


def test_scored_output_keeps_the_identifying_fields():
    panel = headline_panel([("2020-01-03", "2020-01-02", "AAA", "t1")])
    scored = sentiment.score_headlines(panel, analyser=StubAnalyser({"t1": 0.1}))
    for column in ["trading_date", "ticker", "sector", "title", sentiment.COMPOUND_COLUMN]:
        assert column in scored.columns
    assert scored["trading_date"].iloc[0] == pd.Timestamp("2020-01-03")
    assert scored["date"].iloc[0] == pd.Timestamp("2020-01-02")   # original headline date


def test_out_of_range_or_non_finite_scores_are_rejected():
    panel = headline_panel([("2020-01-03", "2020-01-03", "AAA", "t1")])
    with pytest.raises(ValueError, match=r"must lie in \[-1"):
        sentiment.score_headlines(panel, analyser=StubAnalyser({"t1": 1.5}))
    with pytest.raises(ValueError, match="non-finite"):
        sentiment.score_headlines(panel, analyser=StubAnalyser({"t1": np.nan}))


def test_missing_lexicon_raises_with_the_exact_setup_command(monkeypatch):
    class Missing:
        def __init__(self):
            raise LookupError("vader_lexicon not found (simulated)")

    downloads = []
    monkeypatch.setattr("nltk.sentiment.vader.SentimentIntensityAnalyzer", Missing)
    monkeypatch.setattr("nltk.download", lambda *a, **k: downloads.append(a))

    with pytest.raises(RuntimeError) as excinfo:
        sentiment.load_vader_analyser()
    message = str(excinfo.value)
    assert sentiment.VADER_SETUP_COMMAND in message
    assert "nltk.download('vader_lexicon')" in message
    assert downloads == []          # scoring never downloads anything itself


# ---------------------------------------------------------------------------
# Real VADER (skipped when the lexicon is absent)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_analyser():
    try:
        return sentiment.load_vader_analyser()
    except RuntimeError as exc:                                   # pragma: no cover
        pytest.skip(f"VADER lexicon unavailable: {exc}")


def test_real_vader_scores_are_finite_and_inside_the_unit_interval(real_analyser):
    titles = [
        RAW_TITLE,
        "Company files quarterly report with the SEC",
        "Shares plunge after disastrous guidance cut and profit warning",
        "Analyst upgrades stock to buy on stunning demand",
    ]
    panel = headline_panel([("2020-01-03", "2020-01-03", "AAA", t) for t in titles])
    scored = sentiment.score_headlines(panel, analyser=real_analyser)
    scores = scored[sentiment.COMPOUND_COLUMN]

    assert np.isfinite(scores).all()
    assert scores.between(-1.0, 1.0).all()
    assert scores.iloc[2] < 0 < scores.iloc[3]          # direction is sane


def test_a_genuinely_neutral_real_headline_still_counts_as_news(real_analyser):
    neutral = "Company files quarterly report with the SEC"
    assert real_analyser.polarity_scores(neutral)["compound"] == 0.0

    panel = headline_panel([("2020-01-03", "2020-01-03", "AAA", neutral)])
    index, diagnostics = sentiment.build_sector_sentiment_index(
        panel, TRADING_DATES, SECTOR_MAP, analyser=real_analyser
    )
    tech_that_day = index[
        (index["sector"] == "Tech") & (index["date"] == pd.Timestamp("2020-01-03"))
    ].iloc[0]
    # One covered ticker scoring exactly 0 still counts towards coverage.
    assert tech_that_day["raw_sentiment_index"] == 0.0
    assert tech_that_day["tickers_with_news"] == 1
    assert tech_that_day["headline_count"] == 1

    grid_row = sentiment.complete_ticker_day_grid(
        sentiment.ticker_day_sentiment(
            sentiment.score_headlines(panel, analyser=real_analyser)
        ),
        TRADING_DATES, SECTOR_MAP,
    )
    aaa = grid_row[
        (grid_row["ticker"] == "AAA") & (grid_row["trading_date"] == pd.Timestamp("2020-01-03"))
    ].iloc[0]
    assert aaa["sentiment"] == 0.0
    assert bool(aaa["has_news"]) is True             # scored zero, not absent
    assert aaa["headline_count"] == 1
    assert diagnostics["headlines_scored_exactly_zero"] == 1
    assert diagnostics["ticker_days_with_news"] == 1


# ---------------------------------------------------------------------------
# Ticker-day averaging, then equal-weight sectors
# ---------------------------------------------------------------------------

def test_multiple_headlines_are_averaged_within_a_ticker_day():
    rows = [
        ("2020-01-03", "2020-01-03", "AAA", "a1"),
        ("2020-01-03", "2020-01-03", "AAA", "a2"),
        ("2020-01-03", "2020-01-03", "AAA", "a3"),
    ]
    scores = {"a1": 0.9, "a2": 0.3, "a3": -0.6}
    scored = sentiment.score_headlines(headline_panel(rows), analyser=StubAnalyser(scores))
    ticker_day = sentiment.ticker_day_sentiment(scored)

    assert len(ticker_day) == 1
    assert ticker_day["sentiment"].iloc[0] == pytest.approx((0.9 + 0.3 - 0.6) / 3)
    assert ticker_day["headline_count"].iloc[0] == 3
    assert bool(ticker_day["has_news"].iloc[0]) is True


def test_sector_index_equal_weights_tickers_not_headlines():
    # AAA: nine positive headlines. BBB: one negative headline. Tech has five
    # tickers, so CCC/DDD/EEE are neutral-filled.
    rows = [("2020-01-03", "2020-01-03", "AAA", f"pos{i}") for i in range(9)]
    rows.append(("2020-01-03", "2020-01-03", "BBB", "neg"))
    scores = {f"pos{i}": 0.9 for i in range(9)}
    scores["neg"] = -0.9

    index, _, _ = build(rows, scores)
    tech = index[(index["sector"] == "Tech") & (index["date"] == pd.Timestamp("2020-01-03"))]
    value = float(tech["raw_sentiment_index"].iloc[0])

    # Ticker equal weighting: (0.9 - 0.9 + 0 + 0 + 0) / 5 = 0.
    assert value == pytest.approx(0.0, abs=1e-12)
    # Headline weighting would have given (9*0.9 - 0.9) / 10 = +0.72.
    headline_weighted = (9 * 0.9 - 0.9) / 10
    assert not np.isclose(value, headline_weighted)
    # Coverage still records that only two of five tickers had news.
    assert tech["headline_count"].iloc[0] == 10
    assert tech["tickers_with_news"].iloc[0] == 2
    assert tech["total_tickers"].iloc[0] == 5
    assert tech["coverage_rate"].iloc[0] == pytest.approx(0.4)


def test_sector_index_is_not_weighted_by_sector_news_volume():
    # Tech gets 20 headlines at +0.5 spread over 5 tickers; Energy gets 1 at
    # +0.5 on one ticker. Each sector's index reflects only its own tickers.
    rows = [("2020-01-03", "2020-01-03", t, f"{t}-{i}")
            for t in ["AAA", "BBB", "CCC", "DDD", "EEE"] for i in range(4)]
    rows.append(("2020-01-03", "2020-01-03", "FFF", "energy"))
    scores = {f"{t}-{i}": 0.5 for t in ["AAA", "BBB", "CCC", "DDD", "EEE"] for i in range(4)}
    scores["energy"] = 0.5

    index, _, _ = build(rows, scores)
    day = index[index["date"] == pd.Timestamp("2020-01-03")].set_index("sector")
    assert day.loc["Tech", "raw_sentiment_index"] == pytest.approx(0.5)     # 5/5 covered
    assert day.loc["Energy", "raw_sentiment_index"] == pytest.approx(0.5 / 5)  # 1/5 covered


# ---------------------------------------------------------------------------
# The completed grid
# ---------------------------------------------------------------------------

def test_grid_covers_every_trading_date_and_ticker():
    rows = [("2020-01-03", "2020-01-03", "AAA", "a1")]
    scored = sentiment.score_headlines(headline_panel(rows), analyser=StubAnalyser({"a1": 0.4}))
    grid = sentiment.complete_ticker_day_grid(
        sentiment.ticker_day_sentiment(scored), TRADING_DATES, SECTOR_MAP
    )

    assert len(grid) == len(TRADING_DATES) * len(SECTOR_MAP)
    assert set(grid["trading_date"].unique()) == set(TRADING_DATES)
    assert set(grid["ticker"].unique()) == set(SECTOR_MAP.index)
    assert not grid.duplicated(["trading_date", "ticker"]).any()
    # Includes the FIRST calendar date even though no headline landed there.
    first = grid[grid["trading_date"] == TRADING_DATES[0]]
    assert len(first) == len(SECTOR_MAP)


def test_no_news_ticker_day_is_neutral_zero_with_has_news_false():
    rows = [("2020-01-03", "2020-01-03", "AAA", "a1")]
    scored = sentiment.score_headlines(headline_panel(rows), analyser=StubAnalyser({"a1": 0.4}))
    grid = sentiment.complete_ticker_day_grid(
        sentiment.ticker_day_sentiment(scored), TRADING_DATES, SECTOR_MAP
    )

    quiet = grid[(grid["ticker"] == "BBB") & (grid["trading_date"] == pd.Timestamp("2020-01-03"))]
    assert quiet["sentiment"].iloc[0] == 0.0
    assert quiet["headline_count"].iloc[0] == 0
    assert bool(quiet["has_news"].iloc[0]) is False

    covered = grid[(grid["ticker"] == "AAA") & (grid["trading_date"] == pd.Timestamp("2020-01-03"))]
    assert covered["sentiment"].iloc[0] == pytest.approx(0.4)
    assert bool(covered["has_news"].iloc[0]) is True
    # A scored 0 and a no-news 0 are only distinguishable via has_news.
    assert sentiment.NEUTRAL_FILL == 0.0
    assert "not evidence of 'no information'" in sentiment.NEUTRAL_FILL_NOTE


def test_sector_membership_is_fixed_and_correct():
    index, _, _ = build([("2020-01-03", "2020-01-03", "AAA", "a1")], {"a1": 0.2})
    assert set(index["sector"].unique()) == {"Tech", "Energy"}
    assert (index["total_tickers"] == 5).all()

    grid = sentiment.complete_ticker_day_grid(
        sentiment.ticker_day_sentiment(
            sentiment.score_headlines(
                headline_panel([("2020-01-03", "2020-01-03", "AAA", "a1")]),
                analyser=StubAnalyser({"a1": 0.2}),
            )
        ),
        TRADING_DATES, SECTOR_MAP,
    )
    mapping = grid.groupby("ticker")["sector"].unique()
    assert all(len(v) == 1 for v in mapping)                     # never varies by date
    assert grid.set_index("ticker")["sector"].to_dict() == SECTORS


def test_grid_rejects_unknown_tickers_and_off_calendar_dates():
    scored = sentiment.score_headlines(
        headline_panel([("2020-01-03", "2020-01-03", "AAA", "a1")]),
        analyser=StubAnalyser({"a1": 0.1}),
    )
    ticker_day = sentiment.ticker_day_sentiment(scored)

    stranger = ticker_day.assign(ticker="ZZZ")
    with pytest.raises(ValueError, match="outside sector_map"):
        sentiment.complete_ticker_day_grid(stranger, TRADING_DATES, SECTOR_MAP)

    off_calendar = ticker_day.assign(trading_date=pd.Timestamp("2020-02-14"))
    with pytest.raises(ValueError, match="absent from the equity trading calendar"):
        sentiment.complete_ticker_day_grid(off_calendar, TRADING_DATES, SECTOR_MAP)


# ---------------------------------------------------------------------------
# Bounds, keys, and ordering
# ---------------------------------------------------------------------------

def test_index_stays_in_bounds_and_keys_are_unique_and_sorted():
    rows = [
        ("2020-01-02", "2020-01-02", "AAA", "x1"),
        ("2020-01-03", "2020-01-03", "BBB", "x2"),
        ("2020-01-06", "2020-01-04", "FFF", "x3"),
        ("2020-01-07", "2020-01-07", "JJJ", "x4"),
    ]
    scores = {"x1": 1.0, "x2": -1.0, "x3": 0.25, "x4": -0.75}
    index, diagnostics, _ = build(rows, scores)

    assert list(index.columns) == sentiment.SECTOR_INDEX_COLUMNS
    assert len(index) == len(TRADING_DATES) * index["sector"].nunique()
    assert index["raw_sentiment_index"].between(-1.0, 1.0).all()
    assert index["coverage_rate"].between(0.0, 1.0).all()
    assert not index.duplicated(["date", "sector"]).any()
    assert diagnostics["duplicate_date_sector_rows"] == 0
    # Deterministic sort: date, then sector.
    expected_order = index.sort_values(["date", "sector"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(index, expected_order)


# ---------------------------------------------------------------------------
# The one-trading-day lag
# ---------------------------------------------------------------------------

def test_lagged_index_equals_the_previous_observed_trading_dates_raw_index():
    rows = [
        ("2020-01-02", "2020-01-02", "AAA", "d1"),
        ("2020-01-03", "2020-01-03", "AAA", "d2"),
        ("2020-01-06", "2020-01-06", "AAA", "d3"),
        ("2020-01-07", "2020-01-07", "AAA", "d4"),
    ]
    scores = {"d1": 0.5, "d2": -0.5, "d3": 1.0, "d4": 0.0}
    index, _, _ = build(rows, scores)
    tech = index[index["sector"] == "Tech"].set_index("date")

    raw = tech["raw_sentiment_index"]
    lagged = tech["lagged_sentiment_index"]
    assert pd.isna(lagged.iloc[0])                             # nothing precedes day one
    for position in range(1, len(tech)):
        assert lagged.iloc[position] == pytest.approx(raw.iloc[position - 1])
        # And it is never the same day's value (these raw values all differ).
        assert not np.isclose(lagged.iloc[position], raw.iloc[position])


def test_first_date_per_sector_has_a_missing_lag_not_a_substitute():
    index, diagnostics, _ = build(
        [("2020-01-02", "2020-01-02", "AAA", "d1")], {"d1": 0.8}
    )
    first_date = index["date"].min()
    first_rows = index[index["date"] == first_date]
    assert first_rows["lagged_sentiment_index"].isna().all()
    assert diagnostics["missing_lagged_values"] == index["sector"].nunique()

    audit = sentiment.lag_audit(index)
    assert audit["lag_mismatches"] == 0
    assert audit["missing_lagged_values"] == index["sector"].nunique()


def test_monday_aligned_news_is_first_usable_on_tuesday():
    # A Saturday headline and a Monday headline both align to Monday 2020-01-06.
    rows = [
        ("2020-01-06", "2020-01-04", "AAA", "saturday"),   # published Sat, aligned Mon
        ("2020-01-06", "2020-01-06", "BBB", "monday"),
    ]
    scores = {"saturday": 0.6, "monday": 0.4}
    index, _, _ = build(rows, scores)
    tech = index[index["sector"] == "Tech"].set_index("date")

    monday, tuesday = pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-07")
    friday = pd.Timestamp("2020-01-03")
    monday_raw = (0.6 + 0.4) / 5                     # two of five Tech tickers covered

    assert tech.loc[monday, "raw_sentiment_index"] == pytest.approx(monday_raw)
    # Monday's own lagged signal comes from Friday, which had no news at all.
    assert tech.loc[monday, "lagged_sentiment_index"] == pytest.approx(0.0)
    assert tech.loc[friday, "raw_sentiment_index"] == pytest.approx(0.0)
    # The Monday-aligned news first shows up in TUESDAY's tradable signal.
    assert tech.loc[tuesday, "lagged_sentiment_index"] == pytest.approx(monday_raw)
    # Tuesday itself had no headlines, so its raw index is neutral.
    assert tech.loc[tuesday, "raw_sentiment_index"] == pytest.approx(0.0)


def test_same_day_sentiment_is_never_used_as_the_lagged_signal():
    rows = [("2020-01-02", "2020-01-02", "AAA", "a"),
            ("2020-01-03", "2020-01-03", "AAA", "b"),
            ("2020-01-06", "2020-01-06", "AAA", "c"),
            ("2020-01-07", "2020-01-07", "AAA", "d")]
    scores = {"a": 0.2, "b": 0.4, "c": 0.6, "d": 0.8}
    index, _, _ = build(rows, scores)
    tech = index[index["sector"] == "Tech"]

    # Every raw value here is distinct and non-zero, so any same-day leak shows.
    assert tech["raw_sentiment_index"].nunique() == len(tech)
    overlap = np.isclose(
        tech["lagged_sentiment_index"].fillna(-99).to_numpy(),
        tech["raw_sentiment_index"].to_numpy(),
    )
    assert not overlap.any()

    audit = sentiment.lag_audit(index)
    assert audit["same_day_leaks"] == 0
    assert audit["lag_mismatches"] == 0
    # Energy had no news at all here, so its consecutive neutral days tie by
    # coincidence - a tie that also matches the previous date is not a leak.
    energy = index[index["sector"] == "Energy"]
    assert (energy["raw_sentiment_index"] == 0.0).all()
    assert audit["rows_where_lag_ties_same_day_raw"] == len(energy) - 1


# ---------------------------------------------------------------------------
# Hosted data
# ---------------------------------------------------------------------------

def test_real_data_sector_sentiment_index(real_analyser):
    from src import foundation

    data = foundation.build_data_foundation()
    index, diagnostics = sentiment.build_sector_sentiment_index(
        data.headline_panel, data.equity_trading_calendar, data.sector_map,
        analyser=real_analyser,
    )
    audit = sentiment.lag_audit(index)

    n_dates = len(data.equity_trading_calendar)
    assert diagnostics["sectors"] == 10
    assert diagnostics["tickers"] == 50
    assert diagnostics["tickers_per_sector"] == [5]
    assert len(index) == n_dates * 10
    assert diagnostics["ticker_days_total"] == n_dates * 50
    assert diagnostics["scored_headlines"] == len(data.headline_panel)

    assert index["raw_sentiment_index"].between(-1.0, 1.0).all()
    assert index["coverage_rate"].between(0.0, 1.0).all()
    assert not index.duplicated(["date", "sector"]).any()
    assert index["lagged_sentiment_index"].isna().sum() == 10       # one per sector
    assert audit["lag_mismatches"] == 0
    assert audit["same_day_leaks"] == 0
    assert diagnostics["headlines_scored_exactly_zero"] > 0
    assert 0 < diagnostics["ticker_day_coverage_rate"] < 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
