"""Pure functions behind the app views: no Streamlit, no I/O, no globals.

Everything here is deterministic and unit-testable. The views call these and
render the result; the charts module turns the same frames into figures.

The allocation studio deliberately computes only what the evidence supports:
dollar amounts and a look-through holdings exposure. It does not blend Sharpe
ratios or volatilities across funds, because a weighted average of those numbers
would imply a covariance assumption this project never estimated across funds -
and the crypto family is not even date-matched to the other two.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.app_data import ALLOCATION_TOLERANCE, CRYPTO_LABEL, ROLLING_WINDOW

# Investor-facing column labels. Nothing with an underscore reaches the screen.
METRIC_LABELS: dict[str, str] = {
    "fund_name": "Fund",
    "asset_family": "Family",
    "method": "Method",
    "annualised_return": "Annualised return",
    "annualised_volatility": "Annualised volatility",
    "sharpe_ratio": "Sharpe ratio",
    "max_drawdown": "Maximum drawdown",
    "final_growth_of_1": "Growth of $1",
    "average_turnover": "Average turnover",
    "max_turnover": "Maximum turnover",
    "number_of_current_holdings": "Current holdings",
    "periods_per_year": "Periods per year",
    "estimation_window_days": "Estimation window",
    "n_live_observations": "Live observations",
    "n_rebalances": "Rebalances",
    "live_start_date": "Live from",
    "live_end_date": "Live to",
    "latest_rebalance_date": "Latest rebalance",
    "maximum_current_weight": "Largest position",
    "ticker": "Holding",
    "sector_or_asset_class": "Sector / asset class",
    "target_weight": "Target weight",
    "holding_rank": "Rank",
    "sector": "Sector",
    "date": "Date",
    "coverage_rate": "Ticker coverage",
    "headline_count": "Headlines",
    "raw_sentiment_index": "Sentiment index",
    "lagged_sentiment_index": "Sentiment index (lagged one trading day)",
}

COMPARISON_METRICS = (
    "annualised_return", "annualised_volatility", "sharpe_ratio", "max_drawdown",
    "final_growth_of_1", "average_turnover", "number_of_current_holdings",
)
PERCENT_METRICS = frozenset({
    "annualised_return", "annualised_volatility", "max_drawdown", "average_turnover",
    "max_turnover", "maximum_current_weight", "target_weight", "coverage_rate",
})

# A plan may hold a single fund: one fund is a legitimate choice, and that fund
# still holds many underlying assets. The cap stays at five so the mix remains
# readable - not because more funds would be worse diversified.
MIN_ALLOCATION_FUNDS = 1
MAX_ALLOCATION_FUNDS = 5
# The investor types whole percentages, so the sum is checked to 0.01pp.
WEIGHT_SUM_TOLERANCE = 1e-6


def label_for(column: str) -> str:
    return METRIC_LABELS.get(column, column.replace("_", " ").capitalize())


def display_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename every column to its investor-facing label."""
    return frame.rename(columns={c: label_for(c) for c in frame.columns})


# ---------------------------------------------------------------------------
# Fund selection and comparison
# ---------------------------------------------------------------------------

def filter_funds(fact_sheet: pd.DataFrame, families: list[str] | None = None) -> pd.DataFrame:
    """Fact-sheet rows for the chosen families, in the app's canonical order.

    `None` means "no filter applied" and returns every fund. An empty list means
    "the investor deselected every family" and returns nothing - clearing the
    control must not silently show every fund again.
    """
    if families is None:
        return fact_sheet.reset_index(drop=True)
    return fact_sheet[fact_sheet["asset_family"].isin(families)].reset_index(drop=True)


def comparison_table(fact_sheet: pd.DataFrame, funds: list[str]) -> pd.DataFrame:
    """The comparison grid: one row per selected fund, numeric values retained."""
    if not funds:
        return pd.DataFrame(columns=["fund_name", *COMPARISON_METRICS])
    frame = fact_sheet[fact_sheet["fund_name"].isin(funds)]
    columns = ["fund_name", "asset_family", "method", *COMPARISON_METRICS, "periods_per_year"]
    return frame[columns].reset_index(drop=True)


def families_in(fact_sheet: pd.DataFrame, funds: list[str]) -> list[str]:
    return sorted(fact_sheet.loc[fact_sheet["fund_name"].isin(funds), "asset_family"].unique())


def mixes_annualisation(fact_sheet: pd.DataFrame, funds: list[str]) -> bool:
    """True when the selection spans both the 252-day and 365-day conventions."""
    selected = fact_sheet[fact_sheet["fund_name"].isin(funds)]
    return selected["periods_per_year"].nunique() > 1


def fact_sheet_row(fact_sheet: pd.DataFrame, fund: str) -> pd.Series:
    match = fact_sheet[fact_sheet["fund_name"] == fund]
    if len(match) != 1:
        raise KeyError(f"expected exactly one fact-sheet row for {fund!r}; found {len(match)}")
    return match.iloc[0]


def fund_returns(returns: pd.DataFrame, funds: list[str]) -> pd.DataFrame:
    """Daily series for the selected funds, sorted for plotting."""
    return (returns[returns["fund_name"].isin(funds)]
            .sort_values(["fund_name", "date"]).reset_index(drop=True))


def fund_holdings(holdings: pd.DataFrame, fund: str) -> pd.DataFrame:
    """Published current holdings for one fund, best position first."""
    return (holdings[holdings["fund_name"] == fund]
            .sort_values("holding_rank").reset_index(drop=True))


def fund_allocation(allocations: pd.DataFrame, fund: str) -> pd.DataFrame:
    """Latest sector / asset-class split for one fund, largest first."""
    return (allocations[allocations["fund_name"] == fund]
            .sort_values("target_weight", ascending=False).reset_index(drop=True))


def top_holdings(holdings: pd.DataFrame, fund: str, count: int = 5) -> pd.DataFrame:
    return fund_holdings(holdings, fund).head(count)


# ---------------------------------------------------------------------------
# Allocation studio
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AllocationCheck:
    """The verdict on a set of investor-entered fund weights."""

    valid: bool
    total_percent: float
    message: str
    problems: tuple[str, ...] = ()

    @property
    def shortfall_percent(self) -> float:
        return 100.0 - self.total_percent


def even_weights(funds: list[str], decimals: int = 2) -> dict[str, float]:
    """An even split that totals exactly 100% at the investor's typing precision.

    A naive `100 / n` rounded to two decimals leaves three funds at 33.33% each,
    a 99.99% total - so the studio would open already showing an error. The
    rounding residual goes to the first fund instead.
    """
    if not funds:
        return {}
    step = 10.0 ** -decimals
    share = round(100.0 / len(funds), decimals)
    weights = {fund: share for fund in funds}
    residual = round(100.0 - share * len(funds), decimals)
    if abs(residual) >= step / 2:
        weights[funds[0]] = round(share + residual, decimals)
    return weights


def validate_allocation(weights: dict[str, float]) -> AllocationCheck:
    """Check the investor's percentages without ever silently fixing them.

    Rejects an out-of-range fund count, negative or non-finite entries, and any
    total that is not 100%. The weights are never renormalised: an investor who
    typed 90% must see that they typed 90%.
    """
    problems: list[str] = []
    if not weights:
        return AllocationCheck(
            False, 0.0,
            f"Select between {MIN_ALLOCATION_FUNDS} and {MAX_ALLOCATION_FUNDS} funds "
            "to begin.",
        )

    if not (MIN_ALLOCATION_FUNDS <= len(weights) <= MAX_ALLOCATION_FUNDS):
        problems.append(
            f"Choose between {MIN_ALLOCATION_FUNDS} and {MAX_ALLOCATION_FUNDS} funds; "
            f"you have selected {len(weights)}."
        )

    values = np.array(list(weights.values()), dtype=float)
    if not np.isfinite(values).all():
        problems.append("Every weight must be a number.")
        return AllocationCheck(False, float("nan"), " ".join(problems), tuple(problems))
    negative = sorted(fund for fund, weight in weights.items() if weight < 0)
    if negative:
        problems.append(f"Weights cannot be negative: {', '.join(negative)}.")

    total = float(values.sum())
    if abs(total - 100.0) > WEIGHT_SUM_TOLERANCE:
        direction = "over" if total > 100.0 else "under"
        problems.append(
            f"Your weights total {total:.2f}%, which is {abs(total - 100.0):.2f} "
            f"percentage points {direction} 100%."
        )

    if problems:
        return AllocationCheck(False, total, " ".join(problems), tuple(problems))
    return AllocationCheck(True, total, "Weights total 100%. The plan below is ready.")


def dollar_allocation(weights: dict[str, float], amount: float) -> pd.DataFrame:
    """Split an illustrative amount across the selected funds.

    Requires weights that already passed `validate_allocation`; the caller must
    not reach here with an invalid plan.
    """
    check = validate_allocation(weights)
    if not check.valid:
        raise ValueError(f"cannot build a dollar plan from invalid weights: {check.message}")
    if not np.isfinite(amount) or amount <= 0:
        raise ValueError(f"the investment amount must be a positive number; got {amount!r}")

    rows = [
        {"fund_name": fund, "weight_percent": float(weight),
         "amount": amount * float(weight) / 100.0}
        for fund, weight in weights.items()
    ]
    frame = pd.DataFrame(rows).sort_values("amount", ascending=False).reset_index(drop=True)
    if not np.isclose(frame["amount"].sum(), amount, atol=1e-6, rtol=0.0):
        raise ValueError("dollar allocation does not reconstruct the requested amount")
    return frame


def look_through_exposure(
    weights: dict[str, float],
    allocations: pd.DataFrame,
    amount: float | None = None,
) -> pd.DataFrame:
    """Combine each fund's latest target allocation into one exposure view.

    exposure(sector) = sum over funds of
        investor fund weight x that fund's latest target weight in the sector

    These are the target weights set at each fund's most recent rebalance, not
    live drifted weights, and the funds' rebalance dates need not coincide.
    """
    check = validate_allocation(weights)
    if not check.valid:
        raise ValueError(f"cannot build a look-through from invalid weights: {check.message}")

    missing = sorted(set(weights) - set(allocations["fund_name"].unique()))
    if missing:
        raise ValueError(f"no published allocation for fund(s): {missing}")

    pieces = []
    for fund, percent in weights.items():
        rows = allocations[allocations["fund_name"] == fund]
        share = float(percent) / 100.0
        pieces.append(pd.DataFrame({
            "sector_or_asset_class": rows["sector_or_asset_class"].to_numpy(),
            "exposure_share": rows["target_weight"].to_numpy(dtype=float) * share,
        }))

    exposure = (
        pd.concat(pieces, ignore_index=True)
        .groupby("sector_or_asset_class", as_index=False)["exposure_share"].sum()
    )
    exposure["exposure_percent"] = exposure["exposure_share"] * 100.0
    if amount is not None:
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError(f"the investment amount must be positive; got {amount!r}")
        exposure["amount"] = exposure["exposure_share"] * amount

    # Crypto last, equity sectors by size, so the reading order is stable.
    exposure["_crypto"] = (exposure["sector_or_asset_class"] == CRYPTO_LABEL).astype(int)
    exposure = (exposure.sort_values(["_crypto", "exposure_share"], ascending=[True, False])
                .drop(columns="_crypto").reset_index(drop=True))

    total = float(exposure["exposure_share"].sum())
    if not np.isclose(total, 1.0, atol=ALLOCATION_TOLERANCE, rtol=0.0):
        raise ValueError(
            f"look-through exposure sums to {total!r}, not 1 within "
            f"{ALLOCATION_TOLERANCE:g}"
        )
    return exposure


def allocation_plan_csv(dollars: pd.DataFrame, exposure: pd.DataFrame) -> pd.DataFrame:
    """One tidy download combining the fund plan and the look-through exposure.

    The money column is named `amount_aud` so the denomination travels with the
    file, matching the A$ shown in the app.
    """
    plan = dollars.rename(columns={"fund_name": "item"}).assign(section="Fund allocation")
    plan = plan[["section", "item", "weight_percent", "amount"]]
    through = exposure.rename(
        columns={"sector_or_asset_class": "item", "exposure_percent": "weight_percent"}
    ).assign(section="Look-through exposure")
    columns = ["section", "item", "weight_percent"]
    if "amount" in through.columns:
        columns.append("amount")
    combined = pd.concat([plan, through[columns]], ignore_index=True)
    return combined.rename(columns={"amount": "amount_aud"})


# ---------------------------------------------------------------------------
# Sentiment
# ---------------------------------------------------------------------------

def sentiment_series(
    sentiment: pd.DataFrame,
    sectors: list[str],
    column: str = "raw_sentiment_index",
) -> pd.DataFrame:
    """Daily series plus its rolling mean for the chosen sectors."""
    if column not in {"raw_sentiment_index", "lagged_sentiment_index"}:
        raise ValueError(f"unknown sentiment column: {column!r}")
    if not sectors:
        return pd.DataFrame(columns=["date", "sector", "value", "rolling", "coverage_rate"])

    frame = (sentiment[sentiment["sector"].isin(sectors)]
             .sort_values(["sector", "date"]).reset_index(drop=True))
    frame = frame.rename(columns={column: "value"})
    frame["rolling"] = (
        frame.groupby("sector")["value"]
        .transform(lambda s: s.rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean())
    )
    return frame[["date", "sector", "value", "rolling", "coverage_rate", "headline_count"]]


def sentiment_summary(series: pd.DataFrame, sector: str) -> dict[str, object]:
    """Latest reading, rolling reading, and where that sits historically.

    The percentile compares the latest rolling value against the history of
    rolling values - not against daily values, which are far noisier and would
    make an ordinary reading look extreme.
    """
    rows = series[series["sector"] == sector].dropna(subset=["value"])
    if rows.empty:
        raise ValueError(f"no sentiment observations for sector {sector!r}")

    rolling = rows["rolling"].dropna()
    latest_rolling = float(rolling.iloc[-1]) if len(rolling) else float("nan")
    percentile = (
        float((rolling <= latest_rolling).mean() * 100.0) if len(rolling) else float("nan")
    )
    return {
        "sector": sector,
        "latest_date": rows["date"].iloc[-1],
        "latest_value": float(rows["value"].iloc[-1]),
        "latest_rolling": latest_rolling,
        "rolling_percentile": percentile,
        "rolling_observations": len(rolling),
        "mean_coverage": float(rows["coverage_rate"].mean()),
        "latest_coverage": float(rows["coverage_rate"].iloc[-1]),
        "total_headlines": int(rows["headline_count"].sum()),
    }


# ---------------------------------------------------------------------------
# Beginner-facing preferences, moods, and plain-English summaries
# ---------------------------------------------------------------------------
#
# These exist so the first screen can ask one understandable question instead of
# presenting thirteen funds and seven statistics. Everything below is a TRANSPARENT
# FILTER OVER REALISED HISTORY - it ranks the funds by what already happened
# in the 2021-2023 backtest. It is never a recommendation, never personalised,
# and never forward-looking, and the copy that renders it must say so.

# Plain-English names for the four measures a beginner is shown first. The
# technical name stays available in a tooltip, so nothing is hidden - only
# reordered.
BEGINNER_METRIC_LABELS = {
    "annualised_return": "Historical return",
    "annualised_volatility": "How much it moved",
    "max_drawdown": "Biggest historical fall",
    "average_turnover": "Trading activity",
}
BEGINNER_METRICS = tuple(BEGINNER_METRIC_LABELS)
SHARPE_IN_PLAIN_ENGLISH = "Return earned for the amount of risk taken."

# Preference bands, ordered from calmest to most volatile. `key` is what the URL
# and session state carry; `label` is the card the user actually clicks.
RISK_PREFERENCES: dict[str, dict[str, str]] = {
    "steady": {
        "label": "I prefer a steadier ride",
        "icon": "🌿",
        "blurb": "Smaller swings matter more to me than the highest return.",
    },
    "balanced": {
        "label": "I want a balance",
        "icon": "⚖️",
        "blurb": "Some movement is fine if the return is reasonable.",
    },
    "adventurous": {
        "label": "I can accept bigger ups and downs",
        "icon": "🚀",
        "blurb": "I would trade a rougher ride for a shot at more.",
    },
}
PREFERENCE_ORDER = tuple(RISK_PREFERENCES)
# Terciles of realised volatility. A fund in the calmest third is "steady".
PREFERENCE_BAND_EDGES = (1 / 3, 2 / 3)
SHORTLIST_SIZE = 3
MAX_COMPARE_FUNDS = 3
# Used only when the user reaches the allocation page without ever choosing funds -
# a bare `?view=allocate` link. Documented as a fallback so nobody reads it as a
# suggestion: it is simply the first three funds in the canonical display order.
DEFAULT_PLAN_SIZE = 3

NOT_A_RECOMMENDATION = (
    "This is a filter over what already happened in the 2021-2023 backtest, not a "
    "recommendation and not personal advice. It cannot tell you what suits you."
)


def preference_bands(fact_sheet: pd.DataFrame) -> pd.Series:
    """Map every fund to a preference band by its realised volatility tercile.

    Ranking is on `annualised_volatility` alone, ascending, so the band a fund
    lands in is reproducible from the published fact sheet and can be explained
    to the user in one sentence.
    """
    if fact_sheet.empty:
        return pd.Series(dtype=object)
    ranks = fact_sheet["annualised_volatility"].rank(method="first", pct=True)
    low, high = PREFERENCE_BAND_EDGES
    bands = pd.Series("balanced", index=fact_sheet.index, dtype=object)
    bands[ranks <= low] = "steady"
    bands[ranks > high] = "adventurous"
    return pd.Series(bands.to_numpy(), index=fact_sheet["fund_name"].to_numpy())


def match_reason(row: pd.Series, band: str) -> str:
    """One sentence saying why this fund appears, in the user's own terms."""
    descriptor = {
        "steady": "one of the calmer funds",
        "balanced": "in the middle of the range",
        "adventurous": "one of the more volatile funds",
    }[band]
    return (
        f"Historically {descriptor}: it moved about "
        f"{format_percent(row['annualised_volatility'], 1)} a year and its worst fall "
        f"was {format_percent(row['max_drawdown'], 1)}."
    )


def preference_shortlist(
    fact_sheet: pd.DataFrame, preference: str, limit: int = SHORTLIST_SIZE
) -> pd.DataFrame:
    """The funds whose realised volatility puts them in the chosen band.

    Returns at most `limit` rows with a `match_reason` column. If a band happens
    to be empty the frame comes back empty rather than silently borrowing funds
    from a neighbouring band - showing a calm-seeking user the most volatile
    funds would be worse than showing nothing.
    """
    if preference not in RISK_PREFERENCES:
        raise KeyError(
            f"unknown preference {preference!r}; expected one of {list(RISK_PREFERENCES)}"
        )
    bands = preference_bands(fact_sheet)
    chosen = fact_sheet[fact_sheet["fund_name"].map(bands) == preference].copy()
    if chosen.empty:
        return chosen.assign(match_reason=pd.Series(dtype=object))

    # Order WITHIN the band by how well each fund expresses that band's tolerance
    # for movement - never by return or Sharpe. Sorting every band ascending, as
    # an earlier version did, meant the "bigger ups and downs" card led with the
    # calmest of the volatile funds, which is the opposite of what it promises.
    volatility = chosen["annualised_volatility"]
    if preference == "adventurous":
        chosen = chosen.sort_values("annualised_volatility", ascending=False)
    elif preference == "balanced":
        # Closest to the band's median first, so the card is centred rather than
        # biased towards either edge.
        centre = float(volatility.median())
        chosen = chosen.assign(_distance=(volatility - centre).abs())
        chosen = chosen.sort_values(["_distance", "annualised_volatility"])
        chosen = chosen.drop(columns="_distance")
    else:                                   # steady
        chosen = chosen.sort_values("annualised_volatility")

    chosen = chosen.head(limit)
    chosen["match_reason"] = [match_reason(row, preference) for _, row in chosen.iterrows()]
    return chosen.reset_index(drop=True)


# Sentiment is mildly positive on almost every day of this sample, so a bare
# "positive/negative" read on the sign alone would say "positive" for four years
# and tell the user nothing. The band below reports the sign honestly AND the
# copy pairs it with where the reading sits in its own history.
MOOD_DEADBAND = 0.02
MOOD_BANDS = {
    "positive": ("Mostly positive", "🙂"),
    "neutral": ("Mostly neutral", "😐"),
    "negative": ("Mostly negative", "🙁"),
}


def mood_band(value: float) -> tuple[str, str, str]:
    """Turn a sentiment index reading into (key, label, icon)."""
    if value is None or not np.isfinite(value):
        return "neutral", "No reading", "❔"
    if value > MOOD_DEADBAND:
        key = "positive"
    elif value < -MOOD_DEADBAND:
        key = "negative"
    else:
        key = "neutral"
    label, icon = MOOD_BANDS[key]
    return key, label, icon


def relative_mood(percentile: float) -> str:
    """Where a reading sits against its own history.

    Scope-free wording on purpose: the same helper describes one sector and the
    average across every sector, and "for this sector" would be wrong in the
    second case.
    """
    if percentile is None or not np.isfinite(percentile):
        return "not enough history to compare"
    if percentile >= 66.0:
        return "higher than usual"
    if percentile <= 33.0:
        return "lower than usual"
    return "about usual"


def overall_mood(series: pd.DataFrame, sectors: list[str]) -> dict[str, object]:
    """One headline mood across the selected sectors, plus its date.

    Averages the sectors' latest rolling readings. Equal weight across sectors,
    matching how the index itself equal-weights tickers inside a sector.
    """
    summaries = [sentiment_summary(series, sector) for sector in sectors]
    readings = [s["latest_rolling"] for s in summaries if np.isfinite(s["latest_rolling"])]
    percentiles = [
        s["rolling_percentile"] for s in summaries if np.isfinite(s["rolling_percentile"])
    ]
    value = float(np.mean(readings)) if readings else float("nan")
    percentile = float(np.mean(percentiles)) if percentiles else float("nan")
    key, label, icon = mood_band(value)
    return {
        "value": value,
        "key": key,
        "label": label,
        "icon": icon,
        "percentile": percentile,
        "relative": relative_mood(percentile),
        "latest_date": max(s["latest_date"] for s in summaries),
        "sectors": len(summaries),
    }


# ---------------------------------------------------------------------------
# Plan hand-off between screens
# ---------------------------------------------------------------------------
#
# The funds a user picked on "Choose a fund", or opened on "Fund details", have to
# survive the jump to "Build my plan". These helpers are pure so the hand-off can
# be tested without a browser, and so a stale or hand-edited session value can
# never put an unknown fund name into the allocation.

def sanitise_plan(
    names, fund_names, limit: int = MAX_ALLOCATION_FUNDS
) -> list[str]:
    """Clean a stored plan: known funds only, original order, no duplicates.

    Anything not in `fund_names` is dropped rather than raising, because the
    value can come from a previous session whose fund list has since changed.
    The order the user chose is preserved - it is the order their weight inputs
    will appear in - and the list is capped at `limit`.
    """
    known = list(fund_names)
    seen: set[str] = set()
    cleaned: list[str] = []
    for name in names or []:
        if name in known and name not in seen:
            seen.add(name)
            cleaned.append(name)
        if len(cleaned) == limit:
            break
    return cleaned


def default_plan(fund_names, size: int = DEFAULT_PLAN_SIZE) -> list[str]:
    """The documented fallback for an allocation link with no stored choice."""
    return list(fund_names)[:size]


def add_to_plan(
    existing, fund: str, fund_names, limit: int = MAX_ALLOCATION_FUNDS
) -> list[str]:
    """Append one fund to a plan without duplicating it or dropping the rest.

    Returns the existing plan unchanged when the fund is already in it, so
    "Add to my plan" is idempotent. When the plan is already full the new fund
    replaces the last entry rather than being silently ignored - the user asked
    for it explicitly, and refusing without saying so would be worse.
    """
    if fund not in set(fund_names):
        raise KeyError(f"unknown fund {fund!r}")
    plan = sanitise_plan(existing, fund_names, limit=limit)
    if fund in plan:
        return plan
    if len(plan) >= limit:
        return [*plan[: limit - 1], fund]
    return [*plan, fund]


def plan_is_ready(plan) -> bool:
    """True when the plan has enough funds for the allocation maths to run."""
    return MIN_ALLOCATION_FUNDS <= len(plan) <= MAX_ALLOCATION_FUNDS


def plan_signature(plan, fund_names) -> str:
    """A short, stable id for one exact fund selection.

    Used to key the per-fund weight inputs. Two different selections must produce
    different ids so their weight boxes are different widgets; the same selection
    must always produce the same id so a user's typed weights survive a rerun.
    Positions in `fund_names` keep it short and readable, and order matters
    because the weight boxes are laid out in the order the user chose.
    """
    known = list(fund_names)
    return "-".join(str(known.index(f)) for f in plan if f in known) or "empty"


def plain_exposure_summary(exposure: pd.DataFrame, top: int = 2) -> str:
    """A one-sentence read of where the plan's money actually sits.

    Leads with the largest sector exposures because that is the question a
    beginner is really asking - "what am I actually holding?" - and adds the
    crypto share separately, since it is an asset class rather than a sector.
    """
    if exposure.empty:
        return "This plan has no exposure to summarise yet."
    ranked = exposure.sort_values("exposure_share", ascending=False)
    leaders = ranked.head(top)
    parts = [
        f"**{row['sector_or_asset_class']}** at "
        f"{format_percent(row['exposure_share'], 1)}"
        for _, row in leaders.iterrows()
    ]
    sentence = "Your biggest exposure is " + ", then ".join(parts) + "."

    crypto = ranked[ranked["sector_or_asset_class"].str.contains("crypto", case=False)]
    if not crypto.empty:
        share = float(crypto["exposure_share"].sum())
        sentence += (
            f" About {format_percent(share, 1)} of the plan sits in cryptocurrency, "
            "which moved far more than the equities in this sample."
        )
    return sentence


# ---------------------------------------------------------------------------
# Advanced lenses: three SEPARATE historical views, never one score
# ---------------------------------------------------------------------------
#
# An experienced investor may want to sort the shelf themselves. Higher return,
# higher Sharpe, and larger swings are three different questions with three
# different answers, and combining them into one "aggressive score" would invent
# a preference the user never expressed - and would hide that the three
# orderings genuinely disagree. Each lens therefore ranks on exactly one
# published column, and every explanation is phrased in the past tense.

ADVANCED_LENSES: dict[str, dict[str, object]] = {
    "return": {
        "label": "Higher historical return",
        "metric": "annualised_return",
        "ascending": False,
        "explains": (
            "Ranks funds by the annualised return they actually produced in this "
            "sample, highest first."
        ),
        "does_not_mean": (
            "It does not mean the fund will return more next year. A high past "
            "return can come from taking more risk, or from one lucky period."
        ),
    },
    "sharpe": {
        "label": "Higher historical Sharpe",
        "metric": "sharpe_ratio",
        "ascending": False,
        "explains": (
            "Ranks funds by return earned per unit of risk taken in this sample, "
            "highest first."
        ),
        "does_not_mean": (
            "It does not mean the fund is safer, or that this ranking will hold. "
            "Sharpe is measured here against a zero risk-free rate and before costs."
        ),
    },
    "volatility": {
        "label": "Larger historical swings",
        "metric": "annualised_volatility",
        "ascending": False,
        "explains": (
            "Ranks funds by how much they moved in this sample, largest first. "
            "This is a description of the ride, not a goal."
        ),
        "does_not_mean": (
            "It does not mean more movement earns more. Larger historical swings "
            "simply mean the value changed more from day to day."
        ),
    },
}
ADVANCED_LENS_ORDER = tuple(ADVANCED_LENSES)
ADVANCED_TABLE_COLUMNS = [
    "fund_name", "asset_family", "method", "annualised_return",
    "annualised_volatility", "sharpe_ratio", "max_drawdown", "average_turnover",
    "ranking_metric", "historical_rank",
]


def rank_by_lens(
    fact_sheet: pd.DataFrame,
    lens: str,
    families: list[str] | None = None,
    methods: list[str] | None = None,
) -> pd.DataFrame:
    """Rank the shelf by ONE lens, optionally filtered. Never a composite.

    `families` and `methods` are `None` for "no filter" and `[]` for "the user
    cleared it", matching `filter_funds`. Ties break on the fund name so the
    order is deterministic and reproducible from the published fact sheet.
    """
    if lens not in ADVANCED_LENSES:
        raise KeyError(
            f"unknown lens {lens!r}; expected one of {list(ADVANCED_LENSES)}"
        )
    spec = ADVANCED_LENSES[lens]
    metric = str(spec["metric"])

    frame = fact_sheet
    if families is not None:
        frame = frame[frame["asset_family"].isin(families)]
    if methods is not None:
        frame = frame[frame["method"].isin(methods)]

    ordered = frame.sort_values(
        [metric, "fund_name"], ascending=[bool(spec["ascending"]), True]
    ).reset_index(drop=True)
    ordered = ordered.assign(
        ranking_metric=ordered[metric],
        historical_rank=np.arange(1, len(ordered) + 1),
    )
    return ordered.reindex(columns=ADVANCED_TABLE_COLUMNS)


# ---------------------------------------------------------------------------
# Maximum Sharpe disclosure helpers
# ---------------------------------------------------------------------------
#
# Every number the app states about Maximum Sharpe is read out of the published
# diagnostics, allocations, holdings, and fact-sheet tables. Nothing here is a
# constant: if a rebuild changes the evidence, the copy changes with it.

def fallback_rebalances(diagnostics: pd.DataFrame, fund: str) -> int:
    """How many rebalances used the defensive minimum-variance fallback."""
    rows = diagnostics[diagnostics["fund_name"] == fund]
    return int(rows["used_defensive_fallback"].sum())


def normal_rebalances(diagnostics: pd.DataFrame, fund: str) -> int:
    """How many rebalances were solved as an actual maximum-Sharpe problem."""
    rows = diagnostics[diagnostics["fund_name"] == fund]
    return int((~rows["used_defensive_fallback"]).sum())


def total_rebalances(diagnostics: pd.DataFrame, fund: str) -> int:
    return len(diagnostics[diagnostics["fund_name"] == fund])


def latest_crypto_share(allocations: pd.DataFrame, fund: str) -> float:
    """Share of a fund's latest allocation sitting in cryptocurrency.

    Reads the published allocation table, where crypto arrives as an asset class
    rather than a sector, so a Combined fund's crypto sleeve is a single row.
    """
    rows = allocations[allocations["fund_name"] == fund]
    crypto = rows[rows["sector_or_asset_class"].str.contains(
        CRYPTO_LABEL, case=False, na=False
    )]
    return float(crypto["target_weight"].sum())


def holdings_overlap(holdings: pd.DataFrame, first: str, second: str) -> float:
    """1 - 0.5 * sum|w_a - w_b| over the two funds' latest published holdings.

    1.0 means identical portfolios, 0.0 means no shared exposure. Positions each
    fund does not hold count as zero, so a fund holding assets the other cannot
    reduces the overlap rather than being ignored.
    """
    a = holdings[holdings["fund_name"] == first].set_index("ticker")["target_weight"]
    b = holdings[holdings["fund_name"] == second].set_index("ticker")["target_weight"]
    universe = a.index.union(b.index)
    a = a.reindex(universe).fillna(0.0)
    b = b.reindex(universe).fillna(0.0)
    return float(1.0 - 0.5 * (a - b).abs().sum())


def turnover_comparison(fact_sheet: pd.DataFrame, fund: str, versus: str) -> dict:
    """Average turnover of two funds, and how many times larger the first is."""
    a = fact_sheet_row(fact_sheet, fund)
    b = fact_sheet_row(fact_sheet, versus)
    first = float(a["average_turnover"])
    second = float(b["average_turnover"])
    return {
        "fund": fund,
        "versus": versus,
        "fund_turnover": first,
        "versus_turnover": second,
        "difference": first - second,
        "ratio": first / second if second > 0 else float("inf"),
    }


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

def to_csv_bytes(frame: pd.DataFrame, *, rename: bool = True) -> bytes:
    """UTF-8 CSV for st.download_button, with investor-facing headers."""
    out = display_columns(frame) if rename else frame
    return out.to_csv(index=False).encode("utf-8")


def format_percent(value: float, decimals: int = 2) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value * 100:.{decimals}f}%"


CURRENCY_PREFIX = "A$"


def format_dollars(value: float, decimals: int = 2, *, currency: bool = True) -> str:
    """Format an investable amount.

    `currency=True` prefixes A$, the denomination of the allocation studio.
    Growth of $1 is a normalised wealth index rather than an Australian-dollar
    amount, so that figure is formatted with a plain $ elsewhere.
    """
    if value is None or not np.isfinite(value):
        return "n/a"
    prefix = CURRENCY_PREFIX if currency else "$"
    return f"{prefix}{value:,.{decimals}f}"


def format_ratio(value: float, decimals: int = 3) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.{decimals}f}"


# The FinVADER scenario table shows three metrics that do NOT share a unit: two are
# decimal fractions of a year and one is a unitless ratio. Streamlit applies
# column_config per column, not per row, so the units are resolved here instead and the
# table is rendered from strings.
SCENARIO_METRIC_UNITS = {
    "annualised_return": "percent",
    "annualised_volatility": "percent",
    "max_drawdown": "percent",
    "average_turnover": "percent",
    "max_turnover": "percent",
    "sharpe_ratio": "ratio",
    "final_growth_of_1": "ratio",
}
SCENARIO_TABLE_METRICS = (
    ("annualised_return", "Annualised return"),
    ("sharpe_ratio", "Sharpe ratio"),
    ("average_turnover", "Average turnover"),
)


def format_scenario_metric(metric: str, value: float) -> str:
    """Format one scenario-table cell in the unit its metric is measured in.

    `annualised_return` 0.099110 -> "9.91%"; `sharpe_ratio` 0.723161 -> "0.723".
    Raises on an unknown metric rather than guessing a unit, because silently
    defaulting is how a ratio ends up rendered as a percentage.
    """
    try:
        unit = SCENARIO_METRIC_UNITS[metric]
    except KeyError:
        raise KeyError(
            f"no unit declared for scenario metric {metric!r}; add it to "
            "SCENARIO_METRIC_UNITS rather than letting it default"
        ) from None
    return format_percent(value) if unit == "percent" else format_ratio(value)


# ---------------------------------------------------------------------------
# Fund-level sentiment evidence
# ---------------------------------------------------------------------------
#
# Pure readers over the seven validated sentiment-link tables. Everything here
# copies before it returns, so a view cannot reach back and edit the cached
# artifacts, and every ordering is explicit so two runs agree.
#
# Three meanings that must not blur into each other:
#
#   direct    sentiment takes part in building the fund's weights
#   exposure  the weights are return-only; the fund merely HOLDS equity sectors
#             the news index scores
#   none      the data supports no link at all - the news covers 50 equities, so
#             a cryptocurrency fund has nothing to connect to
#
# An exposure relationship never changes a weight, a research overlay name is
# never an offered fund, and none of this is a recommendation or a forecast.

CONNECTION_DIRECT = "direct"
CONNECTION_EXPOSURE = "exposure"
CONNECTION_NONE = "none"

CONNECTION_HEADLINES = {
    CONNECTION_DIRECT: "News sentiment helps set this fund's weights.",
    CONNECTION_EXPOSURE: "News sentiment does not set this fund's weights.",
    CONNECTION_NONE: "This fund has no supported news-sentiment link.",
}
# Read as position against this sector's own past readings, never as good news
# or bad news, and never as bullish or bearish.
MOOD_STATE_LABELS = {
    "low": "Low relative to prior history",
    "normal": "Typical relative to prior history",
    "high": "High relative to prior history",
}
MOOD_STATE_ORDER = ("low", "normal", "high")

COVERED_LABEL = "Covered by equity news"
UNCOVERED_LABEL = "Not covered by this news dataset"


def _one_row(frame: pd.DataFrame, fund: str, what: str) -> pd.Series:
    """Exactly one row for this fund, or a KeyError naming what was wrong."""
    rows = frame[frame["fund_name"] == fund]
    if len(rows) != 1:
        raise KeyError(
            f"expected exactly one {what} row for {fund!r}; found {len(rows)}"
        )
    return rows.iloc[0]


def fund_sentiment_connection(links: pd.DataFrame, fund: str) -> dict:
    """How one fund relates to the news-sentiment system, in plain English.

    Returns a copy of the validated link row plus a `relationship_headline`
    chosen by `connection_class`. The headline states whether sentiment sets
    weights; it never upgrades an exposure-only relationship into a construction
    one, and `overlay_scenario_name` stays what it is - the name a research
    scenario would carry, not a fund anyone can buy.
    """
    row = _one_row(links, fund, "sentiment link")
    record = row.to_dict()
    connection = str(record["connection_class"])
    if connection not in CONNECTION_HEADLINES:
        raise KeyError(
            f"{fund!r} carries an unknown connection class {connection!r}; expected one of "
            f"{sorted(CONNECTION_HEADLINES)}"
        )
    record["relationship_headline"] = CONNECTION_HEADLINES[connection]
    record["sets_weights"] = bool(record["sets_weights"])
    # An empty scenario name round-trips through CSV as NaN, and `str(nan)` is
    # the truthy "nan" - so test for missingness before touching the string.
    scenario = record.get("overlay_scenario_name")
    record["has_overlay_scenario"] = bool(
        scenario is not None and not pd.isna(scenario) and str(scenario).strip()
    )
    return record


def latest_fund_sentiment_exposure(
    latest_exposure: pd.DataFrame, fund: str, *, material_only: bool = True
) -> pd.DataFrame:
    """One fund's latest exposure, largest first, with a coverage label.

    `material_only` drops the categories the fund does not really hold - solver
    dust below the published threshold - but never drops a real crypto weight
    just because the news index cannot score it. A missing `sector_signal` or
    `sector_rank` stays missing: filling it with zero would read as "neutral
    news" for an asset the dataset says nothing about.
    """
    rows = latest_exposure[latest_exposure["fund_name"] == fund]
    if rows.empty:
        raise KeyError(f"no latest sentiment exposure for {fund!r}")

    selected = rows.copy()
    if material_only:
        selected = selected[selected["is_material"].astype(bool)]
    selected["coverage_label"] = np.where(
        selected["is_sentiment_mapped"].astype(bool), COVERED_LABEL, UNCOVERED_LABEL
    )
    return (selected.sort_values(["weight", "category"], ascending=[False, True],
                                 kind="mergesort")
            .reset_index(drop=True))


def latest_market_mood(mood_states: pd.DataFrame) -> dict:
    """The most recent classified mood date, with a relative label.

    "Low" means low against this series' own expanding prior-only thresholds. It
    is not a claim that the news was negative: the published latest reading is a
    positive `mood_20d` that still sits in the bottom third of everything
    observed before it. The label says where the reading sits in its own
    history, nothing more.
    """
    classified = mood_states[
        (~mood_states["is_warmup"].astype(bool)) & mood_states["mood_state"].notna()
    ]
    if classified.empty:
        raise KeyError("the mood table holds no classified, non-warm-up observation")

    row = classified.sort_values("date", kind="mergesort").iloc[-1]
    record = row.to_dict()
    state = str(record["mood_state"])
    if state not in MOOD_STATE_LABELS:
        raise KeyError(f"unknown mood state {state!r}; expected one of {MOOD_STATE_ORDER}")
    record["relative_state_label"] = MOOD_STATE_LABELS[state]
    record["is_warmup"] = bool(record["is_warmup"])
    return record


def fund_mood_period_summary(mood_summary: pd.DataFrame, fund: str) -> pd.DataFrame:
    """One fund's three mood-period rows, always ordered low, normal, high.

    The order is the mood scale, never the returns: sorting these three rows by
    performance would turn a description of three periods into a ranking of
    them, which the evidence does not support.
    """
    rows = mood_summary[mood_summary["fund_name"] == fund]
    if len(rows) != len(MOOD_STATE_ORDER):
        raise KeyError(
            f"expected {len(MOOD_STATE_ORDER)} mood-period rows for {fund!r}; "
            f"found {len(rows)}"
        )
    observed = set(rows["mood_state"])
    if observed != set(MOOD_STATE_ORDER):
        raise KeyError(
            f"{fund!r} covers mood states {sorted(observed)}, expected "
            f"{list(MOOD_STATE_ORDER)}"
        )

    summary = rows.copy()
    summary["relative_state_label"] = summary["mood_state"].map(MOOD_STATE_LABELS)
    order = pd.Categorical(summary["mood_state"], categories=MOOD_STATE_ORDER, ordered=True)
    return (summary.assign(_order=order)
            .sort_values("_order", kind="mergesort")
            .drop(columns="_order")
            .reset_index(drop=True))


def fund_mood_period_contrast(mood_contrast: pd.DataFrame, fund: str) -> dict:
    """One fund's high-minus-low contrast row, carried through unchanged.

    The estimate, the Newey-West standard error, the bootstrap interval and the
    research metadata are passed on exactly as validated. Nothing is added: no
    significance flag, no direction to act on, no causal claim and no forecast.
    Whether the interval happens to contain zero is left to the reader, because
    it is a result rather than a verdict.
    """
    row = _one_row(mood_contrast, fund, "mood-period contrast")
    return row.to_dict()


__all__ = [
    "ADVANCED_LENSES",
    "ADVANCED_LENS_ORDER",
    "ADVANCED_TABLE_COLUMNS",
    "BRIEFING_ASSOCIATION",
    "BRIEFING_HISTORICAL",
    "BRIEFING_SOURCE_FIRST",
    "BRIEFING_UNAVAILABLE",
    "CHALLENGE_BY_KEY",
    "COMPARISON_METRICS",
    "CONNECTION_DIRECT",
    "CONNECTION_EXPOSURE",
    "CONNECTION_HEADLINES",
    "CONNECTION_NONE",
    "COVERED_LABEL",
    "CURRENCY_PREFIX",
    "DEFAULT_PLAN_SIZE",
    "DISCOUNT_BANDS",
    "MAX_ALLOCATION_FUNDS",
    "MAX_REWARD_DISCOUNT",
    "MAX_REWARD_POINTS",
    "MIN_ALLOCATION_FUNDS",
    "MOOD_STATE_LABELS",
    "MOOD_STATE_ORDER",
    "NARRATION_NOTE",
    "PERCENT_METRICS",
    "POINTS_PER_MILESTONE",
    "REWARD_BENEFIT",
    "REWARD_CHALLENGES",
    "REWARD_EVIDENCE_NOTE",
    "REWARD_KEYS",
    "REWARD_MILESTONES",
    "REWARD_PROTOTYPE",
    "REWARD_WHY",
    "SCENARIO_METRIC_UNITS",
    "SCENARIO_TABLE_METRICS",
    "UNCOVERED_LABEL",
    "AllocationCheck",
    "add_to_plan",
    "allocation_plan_csv",
    "briefing_events",
    "briefing_for_label",
    "briefing_options",
    "briefing_transcript",
    "challenge_for",
    "comparison_table",
    "default_plan",
    "display_columns",
    "dollar_allocation",
    "earned_milestones",
    "even_weights",
    "fact_sheet_row",
    "fallback_rebalances",
    "families_in",
    "filter_funds",
    "format_dollars",
    "format_percent",
    "format_ratio",
    "format_scenario_metric",
    "fund_allocation",
    "fund_holdings",
    "fund_mood_period_contrast",
    "fund_mood_period_summary",
    "fund_returns",
    "fund_sentiment_connection",
    "holdings_overlap",
    "is_correct",
    "label_for",
    "latest_crypto_share",
    "latest_fund_sentiment_exposure",
    "latest_market_mood",
    "listening_label",
    "listening_seconds",
    "look_through_exposure",
    "milestone_state",
    "mixes_annualisation",
    "next_milestone",
    "normal_rebalances",
    "plan_is_ready",
    "plan_signature",
    "rank_by_lens",
    "reward_discount",
    "reward_points",
    "reward_progress",
    "sanitise_plan",
    "sentiment_series",
    "sentiment_summary",
    "spoken_move",
    "to_csv_bytes",
    "top_holdings",
    "total_rebalances",
    "turnover_comparison",
    "validate_allocation",
]


# ---------------------------------------------------------------------------
# Market Mood Briefing (prototype)
# ---------------------------------------------------------------------------

BRIEFING_UNAVAILABLE = "No briefing for this date"
BRIEFING_ASSOCIATION = (
    "A story and a price move happening around the same time does not show that one "
    "caused the other."
)
BRIEFING_HISTORICAL = (
    "This looks back at news that had already been published. It is not a live market "
    "update and it does not predict returns."
)
BRIEFING_SOURCE_FIRST = "Open the source story before you rely on anything here."
NARRATION_NOTE = (
    "Narration is generated by your browser, so the voice depends on your browser and "
    "device. The written transcript below always says the same thing."
)


def briefing_options(dates: pd.DataFrame) -> list[str]:
    """Every established briefing date, newest first, available or not."""
    ordered = dates.sort_values("briefing_date", ascending=False)
    return [f"{value:%d %b %Y}" for value in ordered["briefing_date"]]


def briefing_for_label(dates: pd.DataFrame, label: str) -> pd.Series:
    """The date row behind a picker label."""
    match = dates[dates["briefing_date"].dt.strftime("%d %b %Y") == label]
    if match.empty:
        raise KeyError(f"no briefing date matches {label!r}")
    return match.iloc[0]


def briefing_events(events: pd.DataFrame, briefing_date) -> pd.DataFrame:
    """The one to three published events for a date, in rank order."""
    block = events[events["briefing_date"] == pd.Timestamp(briefing_date)]
    return block.sort_values("event_rank").reset_index(drop=True)


def spoken_move(value: float) -> str:
    """A return read the way a person would say it."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "no movement recorded"
    percent = f"{abs(float(value)) * 100:.1f}"
    if float(percent) == 0.0:
        return "did not move"
    return f"{'rose' if value > 0 else 'fell'} {percent}%"


def briefing_transcript(date_row: pd.Series, events: pd.DataFrame) -> str:
    """The spoken script for one briefing, built from the published rows only."""
    spoken_date = f"{pd.Timestamp(date_row['briefing_date']):%d %B %Y}"
    if str(date_row["availability"]) != "available" or events.empty:
        return (f"Market mood briefing for {spoken_date}. "
                f"{str(date_row['unavailable_reason']).strip()} "
                f"{BRIEFING_HISTORICAL} This briefing is educational, not investment advice.")

    standing = str(date_row["mood_standing"])
    lines = [
        f"Market mood briefing for {spoken_date}, a look back at news already published, "
        "not a live market update.",
        f"Over the twenty trading days to that date, the average tone of company headlines "
        f"sat {standing} its historical middle.",
    ]
    for _, event in events.iterrows():
        move = spoken_move(event["ticker_return_aligned_date"])
        lines.append(f"{event['ticker']} in {event['sector']}. "
                     f"{str(event['event_summary']).strip()} "
                     f"On the trading day this was matched to, the share price {move}.")
    lines.append(BRIEFING_ASSOCIATION)
    lines.append("VADER scores the wording of headlines. It does not measure what investors "
                 "were thinking, feeling or doing.")
    lines.append("These summaries are AI-generated prototype content and have not been "
                 "checked by a person.")
    lines.append("The evidence ends on 29 December 2023. This briefing is educational, not "
                 "investment advice.")
    return " ".join(lines)


def listening_seconds(transcript: str, words_per_minute: int = 150) -> float:
    """How long the transcript takes to read aloud, to one decimal."""
    words = sum(1 for part in str(transcript).split() if any(c.isalnum() for c in part))
    return round(words / words_per_minute * 60, 1)


def listening_label(seconds: float) -> str:
    return f"about {round(seconds)} seconds to listen"


# ---------------------------------------------------------------------------
# Responsible Investor Rewards (prototype)
# ---------------------------------------------------------------------------

POINTS_PER_MILESTONE = 20
MAX_REWARD_POINTS = 100
MAX_REWARD_DISCOUNT = 10
# Points -> illustrative discount on a future subscription fee. Never cash, never
# a discount on buying an investment, and never tied to returns or trading.
# The top band needs a perfect score: every activity done AND every check passed.
DISCOUNT_BANDS = ((100, 10), (80, 6), (40, 3), (0, 0))

# Each milestone opens only when BOTH gates close: the app saw the activity
# happen, and the learner answered its check correctly. Clicking alone earns
# nothing, and a lucky answer without doing the work earns nothing either.
REWARD_CHALLENGES = (
    {
        "key": "risk_check",
        "label": "Risk preference",
        "activity": "Complete the risk-preference step",
        "activity_hint": "Choose how much ups and downs you are comfortable with on "
                         "the Start here page.",
        "question": "You choose the option with bigger ups and downs. What does that "
                    "actually mean?",
        "options": (
            "Accepting bigger swings and deeper falls along the way, with no promise "
            "of a higher return.",
            "A higher return, because taking more risk pays more over time.",
            "The same returns as a steadier plan, just with more excitement.",
        ),
        "answer": 0,
        "why": ("Accepting more risk means accepting more volatility and deeper "
                "drawdowns. Historically it has sometimes paid off and sometimes not - "
                "it is never a promise."),
        "wrong": ("Higher risk is not a guarantee of higher returns. It reliably buys "
                  "you bigger swings; the extra return is only ever a possibility."),
    },
    {
        "key": "compare_funds",
        "label": "Comparing funds",
        "activity": "Compare at least two different funds",
        "activity_hint": "Put two or more funds side by side on the Choose a fund page.",
        "question": "What does maximum drawdown tell you about a fund?",
        "options": (
            "The largest fall from a past peak to the low point that followed it.",
            "How much the fund is expected to fall next year.",
            "The average difference between its good and bad months.",
        ),
        "answer": 0,
        "why": ("Maximum drawdown is the worst peak-to-trough fall that actually "
                "happened in the history shown. It says what a holder lived through, "
                "not what comes next."),
        "wrong": ("Maximum drawdown is history, not a forecast, and it is a single "
                  "worst fall rather than an average."),
    },
    {
        "key": "plan_exposure",
        "label": "How your plan is spread",
        "activity": "Build a plan and see where the money sits",
        "activity_hint": "Pick your funds on the Build my plan page and scroll to the "
                         "exposure answer.",
        "question": "Does adding more funds to a plan guarantee you are diversified?",
        "options": (
            "No - different funds can still hold the same sectors or assets.",
            "Yes - more funds always means the risk is more spread out.",
            "Yes, as long as every fund uses a different method.",
        ),
        "answer": 0,
        "why": ("Diversification depends on what the funds hold, not how many you "
                "own. Look-through exposure is what shows whether they overlap."),
        "wrong": ("Counting funds is not the same as spreading risk. Two funds can "
                  "hold much the same thing, which is exactly why the exposure view "
                  "exists."),
    },
    {
        "key": "read_briefing",
        "label": "Reading a briefing",
        "activity": "Open an available Market Mood Briefing",
        "activity_hint": "Pick a date with a briefing on the Market mood page.",
        "question": "A briefing shows a news story and the share price moving the same "
                    "day. What does that show?",
        "options": (
            "They happened around the same time. It does not show one caused the other.",
            "The news caused the price move.",
            "The price move caused the news.",
        ),
        "answer": 0,
        "why": ("Two things happening together is timing, not cause. Something else "
                "entirely may have moved the price, and often does."),
        "wrong": ("Timing on its own never establishes cause in either direction - "
                  "that is why every briefing says so out loud."),
    },
    {
        "key": "mood_learning",
        "label": "Reading the market mood",
        "activity": "Visit the Market mood page",
        "activity_hint": "Open Market mood from the sidebar or the journey.",
        "question": "The mood score is positive but described as low. Can both be true?",
        "options": (
            "Yes - it is above zero, yet low against its own past readings. Neither "
            "tells you what returns come next.",
            "No - a positive score is always a high reading.",
            "Yes, and a low reading means returns are about to fall.",
        ),
        "answer": 0,
        "why": ("Positive means above zero. Low means below its own history. They "
                "answer different questions, and neither one is a forecast."),
        "wrong": ("Positive and high are different comparisons, and neither predicts "
                  "future returns."),
    },
)
REWARD_KEYS = tuple(item["key"] for item in REWARD_CHALLENGES)
CHALLENGE_BY_KEY = {item["key"]: item for item in REWARD_CHALLENGES}
# Kept for the summary list; the challenge tuple above is the source of truth.
REWARD_MILESTONES = tuple((item["key"], item["label"], item["activity"])
                          for item in REWARD_CHALLENGES)
REWARD_WHY = (
    "We reward learning habits - checking more than one option, looking at what a plan "
    "holds, and reading the evidence - never profit, trading or taking more risk."
)
REWARD_PROTOTYPE = (
    "Product prototype, not a real commercial offer. Progress lives in this browser "
    "session only and disappears when the session resets."
)
REWARD_BENEFIT = (
    "Illustrative discount on a future subscription fee. It is never cash, and never a "
    "discount on buying shares, funds or cryptocurrency."
)
REWARD_EVIDENCE_NOTE = (
    "This checks two things only: that the app saw you do the step, and that you picked "
    "the right answer. It cannot prove you learned anything."
)


def challenge_for(key: str) -> dict:
    """The challenge behind a milestone key."""
    try:
        return CHALLENGE_BY_KEY[key]
    except KeyError as error:
        raise KeyError(f"no reward challenge named {key!r}") from error


def is_correct(key: str, choice) -> bool:
    """True when `choice` is the one right option for this check."""
    if choice is None or key not in CHALLENGE_BY_KEY:
        return False
    challenge = CHALLENGE_BY_KEY[key]
    if isinstance(choice, str):
        options = list(challenge["options"])
        return choice in options and options.index(choice) == challenge["answer"]
    try:
        return int(choice) == challenge["answer"]
    except (TypeError, ValueError):
        return False


def earned_milestones(activities, quiz_passed) -> list:
    """Milestones where the activity was observed AND the check was passed."""
    done_activity = {key for key in activities if key in REWARD_KEYS}
    passed = {key for key in quiz_passed if key in REWARD_KEYS}
    return [key for key in REWARD_KEYS if key in done_activity and key in passed]


def reward_points(completed) -> int:
    """Points for the distinct milestones earned. Repeats never pay twice."""
    unique = {key for key in completed if key in REWARD_KEYS}
    return min(len(unique) * POINTS_PER_MILESTONE, MAX_REWARD_POINTS)


def reward_discount(points: int) -> int:
    """The illustrative subscription discount for a points total."""
    points = max(0, min(int(points), MAX_REWARD_POINTS))
    for threshold, discount in DISCOUNT_BANDS:
        if points >= threshold:
            return min(discount, MAX_REWARD_DISCOUNT)
    return 0


def next_milestone(completed):
    """The next milestone to earn, or None when every one is done."""
    done = {key for key in completed if key in REWARD_KEYS}
    for item in REWARD_CHALLENGES:
        if item["key"] not in done:
            return {"key": item["key"], "label": item["label"],
                    "why": item["activity"], "activity": item["activity"]}
    return None


def milestone_state(key: str, activities, quiz_passed) -> dict:
    """What is done, what is missing, and what it is worth."""
    activity_done = key in set(activities)
    quiz_done = key in set(quiz_passed)
    earned = activity_done and quiz_done
    if earned:
        missing = ""
    elif not activity_done and not quiz_done:
        missing = "Do the step in the app, then answer the check below."
    elif not activity_done:
        missing = "Answer is right - now do the step in the app."
    else:
        missing = "Step done - answer the check below to unlock it."
    return {
        "key": key, "activity_done": activity_done, "quiz_passed": quiz_done,
        "earned": earned, "points": POINTS_PER_MILESTONE if earned else 0,
        "missing": missing,
    }


def reward_progress(activities=(), quiz_passed=()) -> dict:
    """Everything the rewards page shows, from the two observed sets alone."""
    earned = earned_milestones(activities, quiz_passed)
    points = reward_points(earned)
    return {
        "completed": earned,
        "points": points,
        "discount": reward_discount(points),
        "next": next_milestone(earned),
        "remaining": len(REWARD_CHALLENGES) - len(earned),
        "activities": sorted(key for key in activities if key in REWARD_KEYS),
        "quiz_passed": sorted(key for key in quiz_passed if key in REWARD_KEYS),
        "milestones": [milestone_state(item["key"], activities, quiz_passed)
                       for item in REWARD_CHALLENGES],
    }
