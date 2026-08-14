"""Which funds the sentiment system actually touches, and how.

The published shelf holds thirteen funds, and exactly one of them - `Equity Risk
Parity + Sentiment` - lets sentiment set its weights. The other twelve are
return-only. That is easy to state and easy to get wrong, so this module derives
the relationship from the saved weights rather than from prose, and splits it
into three mutually exclusive classes:

    direct    sentiment changes the fund's weights                       (1 fund)
    exposure  weights are return-only, but the holdings sit in scored
              sectors, so a sentiment reading is *about* something the
              fund owns                                                  (8 funds)
    none      no supported link: the news data covers 50 equities only,
              so a cryptocurrency carries no sentiment signal at all     (4 funds)

Two boundaries are load-bearing.

**Crypto is a category, never a mapping.** `Crypto` is one of the eleven exposure
categories so a Combined fund's coin sleeve is visible, but it is never counted
as sentiment-mapped and never receives a sector signal or rank. Equity-sector
sentiment says nothing about Bitcoin, and the tables here must not imply it does.

**Research scenario names are metadata.** Seven exposure-linked funds carry a
`[Research] ... + Sentiment` scenario name so a later phase can build the
overlay. Naming one is not offering it: nothing in this module adds a fund to
the published shelf, and `Equity Risk Parity` deliberately has no scenario
because it is the control the published sentiment fund is compared against.

Everything here is a pure function over saved artifacts plus a caller-supplied,
validated ticker-to-sector map. No network, no scoring, no file writes.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from src import fusion, portfolios

# ---------------------------------------------------------------------------
# Shape of the world
# ---------------------------------------------------------------------------

CRYPTO_CATEGORY = "Crypto"
EXPECTED_EQUITY_SECTORS = 10
EXPECTED_CATEGORIES = EXPECTED_EQUITY_SECTORS + 1
EXPECTED_FUNDS = 13
EXPECTED_LATEST_EXPOSURE_ROWS = EXPECTED_FUNDS * EXPECTED_CATEGORIES

# The project's own "does this fund really hold this" threshold. A constrained
# optimiser can leave 1e-15 of solver dust in a sector it did not choose; that is
# arithmetic, not an exposure, and `is_material` is what callers should read.
MATERIAL_WEIGHT_THRESHOLD = portfolios.EFFECTIVE_HOLDING_THRESHOLD
WEIGHT_SUM_TOLERANCE = portfolios.WEIGHT_SUM_TOLERANCE
SHARE_TOLERANCE = portfolios.CONSTRAINT_TOLERANCE

CONNECTION_DIRECT = "direct"
CONNECTION_EXPOSURE = "exposure"
CONNECTION_NONE = "none"
CONNECTION_CLASSES = (CONNECTION_DIRECT, CONNECTION_EXPOSURE, CONNECTION_NONE)

DIRECT_FUND = "Equity Risk Parity + Sentiment"
CONTROL_FUND = "Equity Risk Parity"
CRYPTO_FAMILY = "Crypto"

RESEARCH_PREFIX = "[Research] "
RESEARCH_SUFFIX = " + Sentiment"

SIGNAL_NAME = (
    "VADER sector news tone, trailing 20 observed equity trading days of the "
    "one-day-lagged sector index, ranked across the 10 equity sectors"
)
NO_SIGNAL_NAME = ""

REASON_DIRECT = (
    "sentiment sets this fund's weights: the base risk-parity weights are multiplied by "
    "the lagged sector rank at every rebalance"
)
REASON_CONTROL = (
    "return-only, and the published control the sentiment fund is measured against, so it "
    "carries no research overlay of its own"
)
REASON_EXPOSURE_EQUITY = (
    "return-only construction, but every holding sits in a sector the news index scores"
)
REASON_EXPOSURE_COMBINED = (
    "return-only construction; the equity sleeve sits in scored sectors while the "
    "cryptocurrency sleeve carries no sentiment signal"
)
REASON_NONE = (
    "no supported link: the news data covers the 50 equities only, so no holding of this "
    "fund carries a sentiment signal and no sector score applies to it"
)

EXPOSURE_COLUMNS = [
    "fund_name", "asset_family", "method", "rebalance_date", "category",
    "weight", "is_sentiment_mapped", "is_material",
]
LATEST_EXPOSURE_COLUMNS = [
    "fund_name", "asset_family", "method", "as_of_date", "category",
    "weight", "is_sentiment_mapped", "is_material", "sector_signal", "sector_rank",
]
LINK_COLUMNS = [
    "fund_name", "asset_family", "method", "connection_class", "sets_weights",
    "signal_name", "as_of_date",
    "mapped_weight_share_latest", "mapped_weight_share_min",
    "mapped_weight_share_mean", "mapped_weight_share_max",
    "unmapped_weight_share_latest",
    "overlay_scenario_name", "control_pairing", "reason",
]

REQUIRED_WEIGHT_COLUMNS = (
    "fund_name", "asset_family", "method", "rebalance_date", "ticker",
    "target_weight", "is_latest_rebalance",
)


# ---------------------------------------------------------------------------
# 1. Validation
# ---------------------------------------------------------------------------

def validate_sector_map(
    sector_map: pd.Series, *, expected_sectors: int | None = EXPECTED_EQUITY_SECTORS
) -> pd.Series:
    """Check the supplied ticker-to-sector map before anything is joined to it.

    The map is supplied rather than built here: this module never touches the
    network. What it does insist on is that the map is unambiguous - one sector
    per ticker, no gaps, the expected number of sectors, and no ticker claiming
    to be in the `Crypto` category, which is an exposure bucket and not a sector.
    """
    mapping = pd.Series(sector_map).rename("sector")
    if mapping.empty:
        raise ValueError("sector_map is empty")
    if mapping.index.has_duplicates:
        repeated = sorted(mapping.index[mapping.index.duplicated()].unique())
        raise ValueError(f"sector_map maps ticker(s) to more than one sector: {repeated}")
    if mapping.isna().any():
        missing = sorted(mapping[mapping.isna()].index)
        raise ValueError(f"sector_map has no sector for ticker(s): {missing}")

    mapping = mapping.astype(str)
    if (mapping == CRYPTO_CATEGORY).any():
        offenders = sorted(mapping[mapping == CRYPTO_CATEGORY].index)
        raise ValueError(
            f"'{CRYPTO_CATEGORY}' is an exposure category, not an equity sector, but "
            f"sector_map assigns it to ticker(s): {offenders}"
        )
    sectors = sorted(mapping.unique())
    if expected_sectors is not None and len(sectors) != expected_sectors:
        raise ValueError(
            f"sector_map covers {len(sectors)} sector(s), expected {expected_sectors}: "
            f"{sectors}"
        )
    return mapping


def categories(
    sector_map: pd.Series, *, expected_sectors: int | None = EXPECTED_EQUITY_SECTORS
) -> list[str]:
    """The eleven exposure categories: the equity sectors, then Crypto last."""
    mapping = validate_sector_map(sector_map, expected_sectors=expected_sectors)
    return [*sorted(mapping.unique()), CRYPTO_CATEGORY]


def validate_fund_weights(
    weights: pd.DataFrame, *, expected_funds: int = EXPECTED_FUNDS
) -> pd.DataFrame:
    """Check the saved weights before deriving anything from them.

    Covers the failure modes that would silently corrupt an exposure table:
    missing columns, duplicate keys, non-finite or negative weights, a rebalance
    that does not sum to one, an incomplete shelf, and latest-rebalance flags
    that disagree with the dates they are supposed to mark.
    """
    missing_columns = sorted(set(REQUIRED_WEIGHT_COLUMNS) - set(weights.columns))
    if missing_columns:
        raise ValueError(f"fund weights are missing required column(s): {missing_columns}")

    frame = weights.copy()
    frame["rebalance_date"] = pd.to_datetime(frame["rebalance_date"])

    keys = ["fund_name", "rebalance_date", "ticker"]
    if frame.duplicated(keys).any():
        offenders = frame.loc[frame.duplicated(keys), keys].head(3).to_dict("records")
        raise ValueError(f"fund weights have duplicate (fund, rebalance, ticker) rows: {offenders}")

    values = frame["target_weight"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("fund weights contain non-finite target weights")
    if values.min() < -portfolios.NEGATIVE_WEIGHT_TOLERANCE:
        raise ValueError(f"fund weights contain a negative target weight: {values.min():.3e}")

    totals = frame.groupby(["fund_name", "rebalance_date"])["target_weight"].sum()
    off = totals[(totals - 1.0).abs() > WEIGHT_SUM_TOLERANCE]
    if len(off):
        fund, date = off.index[0]
        raise ValueError(
            f"{fund} weights at {date.date()} sum to {off.iloc[0]!r}, not 1"
        )

    funds = sorted(frame["fund_name"].unique())
    if len(funds) != expected_funds:
        raise ValueError(
            f"fund weights hold {len(funds)} fund(s), expected {expected_funds}: {funds}"
        )

    if not pd.api.types.is_bool_dtype(frame["is_latest_rebalance"]):
        raise ValueError(
            f"is_latest_rebalance must be boolean, not {frame['is_latest_rebalance'].dtype}"
        )
    flagged = frame[frame["is_latest_rebalance"]]
    if flagged.empty:
        raise ValueError("no row is flagged as the latest rebalance")
    per_fund = flagged.groupby("fund_name")["rebalance_date"].nunique()
    if (per_fund != 1).any():
        offenders = sorted(per_fund[per_fund != 1].index)
        raise ValueError(f"fund(s) flag more than one latest rebalance: {offenders}")
    if sorted(flagged["fund_name"].unique()) != funds:
        unflagged = sorted(set(funds) - set(flagged["fund_name"].unique()))
        raise ValueError(f"fund(s) have no latest-rebalance flag: {unflagged}")

    latest_by_fund = flagged.groupby("fund_name")["rebalance_date"].max()
    observed_max = frame.groupby("fund_name")["rebalance_date"].max()
    mismatched = sorted(latest_by_fund.index[latest_by_fund != observed_max[latest_by_fund.index]])
    if mismatched:
        raise ValueError(
            f"the latest-rebalance flag does not mark the last rebalance for: {mismatched}"
        )
    # The flag marks a REBALANCE, not a row: every ticker on the fund's last date
    # carries it, and nothing before that date does. A partially flagged
    # rebalance would silently shrink the snapshot by a holding or two.
    for fund, group in frame.groupby("fund_name", sort=True):
        latest = group["rebalance_date"].max()
        on_latest = group["rebalance_date"] == latest
        unflagged = int((~group.loc[on_latest, "is_latest_rebalance"]).sum())
        if unflagged:
            raise ValueError(
                f"{fund} flags only {int(on_latest.sum()) - unflagged} of "
                f"{int(on_latest.sum())} rows on its last rebalance {latest.date()}; a "
                "partially flagged latest rebalance is not a valid snapshot"
            )
        leaked = int(group.loc[~on_latest, "is_latest_rebalance"].sum())
        if leaked:
            raise ValueError(
                f"{fund} sets is_latest_rebalance on {leaked} row(s) dated before its last "
                f"rebalance {latest.date()}"
            )

    as_of = sorted(latest_by_fund.unique())
    if len(as_of) != 1:
        raise ValueError(
            f"funds disagree on the latest rebalance date, so there is no common as_of_date: "
            f"{[str(pd.Timestamp(d).date()) for d in as_of]}"
        )

    # 2. Identity must be a property of the fund, not of the row.
    identity = frame.groupby("fund_name")[["asset_family", "method"]].nunique()
    unstable = identity[(identity > 1).any(axis=1)]
    if len(unstable):
        fund = unstable.index[0]
        families = sorted(frame.loc[frame["fund_name"] == fund, "asset_family"].unique())
        methods = sorted(frame.loc[frame["fund_name"] == fund, "method"].unique())
        raise ValueError(
            f"{fund} does not carry one asset_family and method across its rows: "
            f"families {families}, methods {methods}"
        )
    return frame


def as_of_date(
    weights: pd.DataFrame, *, expected_funds: int = EXPECTED_FUNDS
) -> pd.Timestamp:
    """The single latest rebalance date shared by every fund."""
    frame = validate_fund_weights(weights, expected_funds=expected_funds)
    return pd.Timestamp(frame.loc[frame["is_latest_rebalance"], "rebalance_date"].max())


# ---------------------------------------------------------------------------
# 2. Exposure
# ---------------------------------------------------------------------------

def validate_crypto_universe(crypto_tickers, mapping: pd.Series) -> pd.Index:
    """Check the DECLARED crypto list against the sector map.

    Declared, never inferred. "Absent from the sector map" is not evidence that a
    ticker is a cryptocurrency - it is equally consistent with a typo or a gap in
    the map, and classifying either as crypto would quietly move real equity
    weight into the one category the sentiment system refuses to score.
    """
    if crypto_tickers is None:
        raise ValueError(
            "crypto_tickers must be declared explicitly; pass an empty collection for an "
            "equity-only shelf rather than leaving it unset"
        )
    crypto = pd.Index(crypto_tickers)
    if crypto.isna().any():
        raise ValueError("the declared crypto universe contains a missing ticker")
    if crypto.has_duplicates:
        repeated = sorted(crypto[crypto.duplicated()].unique())
        raise ValueError(f"the declared crypto universe repeats ticker(s): {repeated}")
    overlap = sorted(set(crypto) & set(mapping.index))
    if overlap:
        raise ValueError(
            f"ticker(s) declared as crypto also carry an equity sector: {overlap}"
        )
    return crypto


def _categorise(
    weights: pd.DataFrame, mapping: pd.Series, crypto_tickers
) -> pd.DataFrame:
    """Attach an exposure category to every weight row, rejecting unknowns."""
    crypto = validate_crypto_universe(crypto_tickers, mapping)
    frame = weights.copy()

    is_equity = frame["ticker"].isin(mapping.index)
    is_crypto = frame["ticker"].isin(crypto)
    unknown = sorted(frame.loc[~(is_equity | is_crypto), "ticker"].unique())
    if unknown:
        raise ValueError(
            f"ticker(s) belong to neither declared universe - not in sector_map and not "
            f"declared as crypto: {unknown}"
        )
    both = sorted(frame.loc[is_equity & is_crypto, "ticker"].unique())
    if both:                                                    # pragma: no cover
        raise ValueError(f"ticker(s) belong to both declared universes: {both}")

    frame["category"] = frame["ticker"].map(mapping).where(~is_crypto, CRYPTO_CATEGORY)
    frame["is_sentiment_mapped"] = frame["category"] != CRYPTO_CATEGORY
    return frame


def fund_exposure_history(
    weights: pd.DataFrame,
    sector_map: pd.Series,
    *,
    crypto_tickers,
    expected_funds: int = EXPECTED_FUNDS,
    expected_sectors: int | None = EXPECTED_EQUITY_SECTORS,
) -> pd.DataFrame:
    """Exposure by fund, rebalance date and category, dense over all eleven.

    Primary key: (fund_name, rebalance_date, category). Zero categories are kept
    - a fund holding nothing in Energy is a fact about the fund, and dropping the
    row would make the table ragged and the app's charts inconsistent.
    """
    mapping = validate_sector_map(sector_map, expected_sectors=expected_sectors)
    frame = validate_fund_weights(weights, expected_funds=expected_funds)
    frame = _categorise(frame, mapping, crypto_tickers)
    all_categories = [*sorted(mapping.unique()), CRYPTO_CATEGORY]

    grouped = (frame.groupby(
        ["fund_name", "asset_family", "method", "rebalance_date", "category"],
        as_index=False, observed=True)["target_weight"].sum()
        .rename(columns={"target_weight": "weight"}))

    spine = (frame[["fund_name", "asset_family", "method", "rebalance_date"]]
             .drop_duplicates()
             .merge(pd.DataFrame({"category": all_categories}), how="cross"))
    dense = spine.merge(
        grouped, on=["fund_name", "asset_family", "method", "rebalance_date", "category"],
        how="left",
    )
    dense["weight"] = dense["weight"].fillna(0.0)
    dense["is_sentiment_mapped"] = dense["category"] != CRYPTO_CATEGORY
    dense["is_material"] = dense["weight"] > MATERIAL_WEIGHT_THRESHOLD

    dense["category"] = pd.Categorical(dense["category"], categories=all_categories, ordered=True)
    dense = (dense.sort_values(["fund_name", "rebalance_date", "category"])
             .reset_index(drop=True))
    dense["category"] = dense["category"].astype(str)

    expected = (dense[["fund_name", "rebalance_date"]].drop_duplicates().shape[0]
                * len(all_categories))
    if len(dense) != expected:
        raise AssertionError(f"exposure history holds {len(dense)} rows, expected {expected}")
    return dense[EXPOSURE_COLUMNS]


def latest_fund_exposure(
    weights: pd.DataFrame,
    sector_map: pd.Series,
    *,
    crypto_tickers,
    signal_wide: pd.DataFrame | None = None,
    signal_window: int = fusion.SIGNAL_WINDOW,
    expected_funds: int = EXPECTED_FUNDS,
    expected_sectors: int | None = EXPECTED_EQUITY_SECTORS,
) -> pd.DataFrame:
    """The dense latest-rebalance exposure snapshot: 13 funds x 11 categories.

    Primary key: (fund_name, as_of_date, category). When `signal_wide` is
    supplied the ten equity-sector rows also carry the sector signal and its
    centred rank as at `as_of_date`, taken through `fusion.sector_signal_at`, so
    the no-look-ahead rule is the same one the published fund uses. Crypto keeps
    a null signal and a null rank: it is an exposure category, not a scored one.
    """
    history = fund_exposure_history(
        weights, sector_map, crypto_tickers=crypto_tickers,
        expected_funds=expected_funds, expected_sectors=expected_sectors,
    )
    stamp = as_of_date(weights, expected_funds=expected_funds)
    latest = history[history["rebalance_date"] == stamp].copy()
    latest = latest.rename(columns={"rebalance_date": "as_of_date"})

    latest["sector_signal"] = np.nan
    latest["sector_rank"] = np.nan
    if signal_wide is not None:
        signal, meta = fusion.sector_signal_at(signal_wide, stamp, window=signal_window)
        if meta["same_day_raw_sentiment_used"]:
            raise AssertionError(
                f"same-day raw sentiment reached the {stamp.date()} exposure snapshot"
            )
        latest_raw = meta["latest_raw_sentiment_date"]
        if pd.isna(latest_raw) or latest_raw >= stamp:
            raise AssertionError(
                f"the newest raw sentiment date {latest_raw} is not strictly before "
                f"{stamp.date()}"
            )
        # Exact set equality, checked BEFORE ranking: a centred rank is a
        # cross-sectional statistic, so an extra or missing column silently
        # rescales every other sector's rank rather than failing.
        declared = set(categories(sector_map, expected_sectors=expected_sectors))
        declared.discard(CRYPTO_CATEGORY)
        supplied = set(signal.index)
        missing = sorted(declared - supplied)
        unexpected = sorted(supplied - declared)
        if missing or unexpected:
            raise ValueError(
                f"the sentiment index must cover exactly the {len(declared)} declared equity "
                f"sectors before ranking; missing {missing}, unexpected {unexpected}"
            )
        ranks = fusion.centred_rank_scores(signal)
        scored = latest["is_sentiment_mapped"]
        latest.loc[scored, "sector_signal"] = latest.loc[scored, "category"].map(signal).to_numpy()
        latest.loc[scored, "sector_rank"] = latest.loc[scored, "category"].map(ranks).to_numpy()

    expected_rows = expected_funds * (len(categories(
        sector_map, expected_sectors=expected_sectors)))
    if len(latest) != expected_rows:
        raise AssertionError(
            f"latest exposure holds {len(latest)} rows, expected {expected_rows}"
        )
    return latest[LATEST_EXPOSURE_COLUMNS].reset_index(drop=True)


def mapped_share_history(exposure_history: pd.DataFrame) -> pd.DataFrame:
    """Per fund and rebalance, the share of weight sitting in scored sectors."""
    mapped = (exposure_history[exposure_history["is_sentiment_mapped"]]
              .groupby(["fund_name", "rebalance_date"], as_index=False)["weight"].sum()
              .rename(columns={"weight": "mapped_weight_share"}))
    mapped["unmapped_weight_share"] = 1.0 - mapped["mapped_weight_share"]
    return mapped


# ---------------------------------------------------------------------------
# 3. The link table
# ---------------------------------------------------------------------------

PRODUCTION_CLASS_COUNTS = {
    CONNECTION_DIRECT: 1, CONNECTION_EXPOSURE: 8, CONNECTION_NONE: 4,
}
PRODUCTION_SCENARIO_COUNT = 7


def validate_family_exposure(history: pd.DataFrame) -> None:
    """Check each fund's declared family against the exposure it actually holds.

    A name and a family label are claims; the weights are evidence. Relabelling a
    crypto-only fund as `Combined` would otherwise buy it an exposure
    classification and a research overlay it cannot support, so every family rule
    is checked against the fund's own panel and weights.
    """
    for fund, group in history.groupby("fund_name", sort=True):
        family = group["asset_family"].iloc[0]
        mapped = group[group["is_sentiment_mapped"]]
        crypto = group[~group["is_sentiment_mapped"]]
        material_equity = float(mapped["weight"].max()) > MATERIAL_WEIGHT_THRESHOLD
        material_crypto = float(crypto["weight"].max()) > MATERIAL_WEIGHT_THRESHOLD

        if family == "Equity":
            if material_crypto:
                raise ValueError(
                    f"{fund} is declared Equity but holds material cryptocurrency exposure "
                    f"({float(crypto['weight'].max()):.6f})"
                )
        elif family == CRYPTO_FAMILY:
            if material_equity:
                raise ValueError(
                    f"{fund} is declared Crypto but holds material equity-sector exposure "
                    f"({float(mapped['weight'].max()):.6f})"
                )
            share = mapped.groupby("rebalance_date")["weight"].sum().max()
            if float(share) > SHARE_TOLERANCE:
                raise ValueError(
                    f"{fund} is declared Crypto but reports a sentiment-mapped share of "
                    f"{float(share):.6f}"
                )
        elif family == "Combined":
            if not material_equity:
                raise ValueError(
                    f"{fund} is declared Combined but never holds material equity exposure, "
                    "so it cannot be classified as sentiment-exposed"
                )
            if not material_crypto:
                raise ValueError(
                    f"{fund} is declared Combined but never holds material cryptocurrency "
                    "exposure"
                )
        else:
            raise ValueError(f"{fund} carries an unrecognised asset_family: {family!r}")

        if fund == DIRECT_FUND:
            if family != "Equity":
                raise ValueError(f"{DIRECT_FUND} must be an Equity fund, not {family}")
            share = mapped.groupby("rebalance_date")["weight"].sum()
            if (abs(share - 1.0) > SHARE_TOLERANCE).any():
                raise ValueError(
                    f"{DIRECT_FUND} must be fully sentiment-mapped at every rebalance; "
                    f"observed minimum share {float(share.min()):.6f}"
                )
        if fund == CONTROL_FUND and family != "Equity":
            raise ValueError(f"{CONTROL_FUND} is the published Equity control, not {family}")


def classify_fund(fund_name: str, asset_family: str) -> str:
    """One of three mutually exclusive classes, decided by name and family."""
    if fund_name == DIRECT_FUND:
        return CONNECTION_DIRECT
    if asset_family == CRYPTO_FAMILY:
        return CONNECTION_NONE
    return CONNECTION_EXPOSURE


def research_scenario_name(fund_name: str, connection_class: str) -> str:
    """The overlay a later phase may build - metadata, never an offered fund.

    Empty for the direct fund (it already is the sentiment fund), for the
    published control, and for every fund with no supported link.
    """
    if connection_class != CONNECTION_EXPOSURE or fund_name == CONTROL_FUND:
        return ""
    return f"{RESEARCH_PREFIX}{fund_name}{RESEARCH_SUFFIX}"


def _reason_for(fund_name: str, asset_family: str, connection_class: str) -> str:
    if connection_class == CONNECTION_DIRECT:
        return REASON_DIRECT
    if connection_class == CONNECTION_NONE:
        return REASON_NONE
    if fund_name == CONTROL_FUND:
        return REASON_CONTROL
    return REASON_EXPOSURE_COMBINED if asset_family == "Combined" else REASON_EXPOSURE_EQUITY


def sentiment_link_table(
    weights: pd.DataFrame,
    sector_map: pd.Series,
    *,
    crypto_tickers,
    expected_funds: int = EXPECTED_FUNDS,
    expected_sectors: int | None = EXPECTED_EQUITY_SECTORS,
    expected_class_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """One row per published fund: what its relationship with sentiment is.

    Primary key: `fund_name`. The mapped-share statistics are computed from every
    historical rebalance, never hard-coded, so a fund whose crypto sleeve moves
    over time reports the range it actually held.
    """
    history = fund_exposure_history(
        weights, sector_map, crypto_tickers=crypto_tickers,
        expected_funds=expected_funds, expected_sectors=expected_sectors,
    )
    validate_family_exposure(history)
    shares = mapped_share_history(history)
    stamp = as_of_date(weights, expected_funds=expected_funds)
    if expected_class_counts is None and expected_funds == EXPECTED_FUNDS:
        expected_class_counts = PRODUCTION_CLASS_COUNTS

    identity = (history[["fund_name", "asset_family", "method"]]
                .drop_duplicates()
                .sort_values("fund_name")
                .reset_index(drop=True))
    if len(identity) != expected_funds:
        raise AssertionError(
            f"link table would hold {len(identity)} funds, expected {expected_funds}"
        )

    statistics = shares.groupby("fund_name")["mapped_weight_share"].agg(["min", "mean", "max"])
    latest = (shares[shares["rebalance_date"] == stamp]
              .set_index("fund_name")[["mapped_weight_share", "unmapped_weight_share"]])

    rows = []
    for record in identity.to_dict("records"):
        fund = record["fund_name"]
        connection = classify_fund(fund, record["asset_family"])
        mapped_latest = float(latest.loc[fund, "mapped_weight_share"])
        unmapped_latest = float(latest.loc[fund, "unmapped_weight_share"])
        if abs(mapped_latest + unmapped_latest - 1.0) > SHARE_TOLERANCE:
            raise AssertionError(
                f"{fund}: mapped and unmapped latest shares sum to "
                f"{mapped_latest + unmapped_latest!r}, not 1"
            )
        control = ""
        if fund == DIRECT_FUND:
            control = CONTROL_FUND
        elif fund == CONTROL_FUND:
            control = DIRECT_FUND
        rows.append({
            "fund_name": fund,
            "asset_family": record["asset_family"],
            "method": record["method"],
            "connection_class": connection,
            "sets_weights": fund == DIRECT_FUND,
            "signal_name": NO_SIGNAL_NAME if connection == CONNECTION_NONE else SIGNAL_NAME,
            "as_of_date": stamp,
            "mapped_weight_share_latest": mapped_latest,
            "mapped_weight_share_min": float(statistics.loc[fund, "min"]),
            "mapped_weight_share_mean": float(statistics.loc[fund, "mean"]),
            "mapped_weight_share_max": float(statistics.loc[fund, "max"]),
            "unmapped_weight_share_latest": unmapped_latest,
            "overlay_scenario_name": research_scenario_name(fund, connection),
            "control_pairing": control,
            "reason": _reason_for(fund, record["asset_family"], connection),
        })

    table = pd.DataFrame(rows)[LINK_COLUMNS]
    _check_link_invariants(table, expected_class_counts=expected_class_counts)
    return table


def _check_link_invariants(
    table: pd.DataFrame, *, expected_class_counts: dict[str, int] | None = None
) -> None:
    """The accounting must reconcile before anyone reads the table."""
    if table["fund_name"].duplicated().any():
        raise AssertionError("the link table repeats a fund")
    counts = table["connection_class"].value_counts()
    if int(counts.get(CONNECTION_DIRECT, 0)) != 1:
        raise AssertionError(f"expected exactly 1 direct fund, found {counts.to_dict()}")
    if int(table["sets_weights"].sum()) != 1:
        raise AssertionError("exactly one fund may set weights from sentiment")
    if table.loc[table["sets_weights"], "fund_name"].iloc[0] != DIRECT_FUND:
        raise AssertionError(f"only {DIRECT_FUND} may set weights from sentiment")
    if int(counts.get(CONNECTION_DIRECT, 0)) + int(counts.get(CONNECTION_EXPOSURE, 0)) + int(
            counts.get(CONNECTION_NONE, 0)) != len(table):
        raise AssertionError("connection classes do not partition the shelf")

    if expected_class_counts is not None:
        observed = {name: int(counts.get(name, 0)) for name in CONNECTION_CLASSES}
        if observed != {**{c: 0 for c in CONNECTION_CLASSES}, **expected_class_counts}:
            raise ValueError(
                f"connection classes are {observed}, expected {expected_class_counts}"
            )
        if expected_class_counts == PRODUCTION_CLASS_COUNTS:
            named = int((table["overlay_scenario_name"] != "").sum())
            if named != PRODUCTION_SCENARIO_COUNT:
                raise ValueError(
                    f"{named} research scenario name(s), expected {PRODUCTION_SCENARIO_COUNT}"
                )
            pairing = table.set_index("fund_name")["control_pairing"]
            if pairing.get(DIRECT_FUND) != CONTROL_FUND or pairing.get(CONTROL_FUND) != DIRECT_FUND:
                raise ValueError(
                    f"{DIRECT_FUND} and {CONTROL_FUND} must name each other in control_pairing"
                )

    scenarios = table.loc[table["overlay_scenario_name"] != "", "overlay_scenario_name"]
    if not scenarios.is_unique:
        raise AssertionError("a research scenario name is used twice")
    for name in scenarios:
        if not (name.startswith(RESEARCH_PREFIX) and name.endswith(RESEARCH_SUFFIX)):
            raise AssertionError(f"malformed research scenario name: {name!r}")
        if name in set(table["fund_name"]):
            raise AssertionError(f"research scenario {name!r} is also a published fund")
    if table.loc[table["fund_name"] == CONTROL_FUND, "overlay_scenario_name"].iloc[0] != "":
        raise AssertionError(f"{CONTROL_FUND} is the control and takes no research overlay")

    none_rows = table[table["connection_class"] == CONNECTION_NONE]
    if (none_rows["mapped_weight_share_latest"].abs() > SHARE_TOLERANCE).any():
        raise AssertionError("a fund with no supported link reports mapped exposure")
    if (none_rows["overlay_scenario_name"] != "").any():
        raise AssertionError("a fund with no supported link was given a research overlay")


# ---------------------------------------------------------------------------
# 4. Historical market-mood states, and the fund returns aligned to them
# ---------------------------------------------------------------------------
#
# The mood series is a DESCRIPTION of past news tone, not a signal: nothing here
# feeds a portfolio, and no return is recomputed. Two rules keep it honest.
#
# **Thresholds never see their own date.** The terciles that classify date t are
# computed from mood observations strictly before t, over an expanding window
# with a 120-observation warm-up. Full-sample terciles would label 2021 with
# information from 2023; here an early date is classified using only what a
# reader could have known then, and the first 120 dates are simply not
# classified at all.
#
# **Crypto never reads its own date.** The mood series lives on the equity
# calendar. A crypto fund trading on a Saturday - or on an equity trading day -
# takes the most recent CLASSIFIED equity mood date strictly earlier than its own
# return date, so the state can never be contemporaneous with the return it is
# lined up against.

MOOD_WINDOW = 20
MOOD_WARMUP_OBSERVATIONS = 120
MOOD_LOWER_QUANTILE = 1.0 / 3.0
MOOD_UPPER_QUANTILE = 2.0 / 3.0
QUANTILE_INTERPOLATION = "linear"

STATE_LOW = "low"
STATE_NORMAL = "normal"
STATE_HIGH = "high"
MOOD_STATES = (STATE_LOW, STATE_NORMAL, STATE_HIGH)

EQUITY_CALENDAR_FAMILIES = ("Equity", "Combined")
CRYPTO_CALENDAR_FAMILIES = (CRYPTO_FAMILY,)
KNOWN_FAMILIES = (*EQUITY_CALENDAR_FAMILIES, *CRYPTO_CALENDAR_FAMILIES)

ALIGNMENT_SAME_DATE = (
    "equity-calendar fund: the mood state classified on the same trading date"
)
ALIGNMENT_PRIOR_DATE = (
    "crypto-calendar fund: the most recent classified equity mood date strictly before "
    "the return date"
)

MOOD_COLUMNS = [
    "date", "cross_sector_mean", "mood_20d", "lower_threshold", "upper_threshold",
    "prior_mood_observations", "mood_state", "is_warmup",
]
ALIGNED_COLUMNS = [
    "fund_name", "asset_family", "method", "date", "daily_return",
    "mood_source_date", "mood_20d", "lower_threshold", "upper_threshold",
    "mood_state", "alignment_rule",
]
REQUIRED_RETURN_COLUMNS = (
    "fund_name", "asset_family", "method", "date", "daily_return",
)


def market_mood_states(
    sector_index: pd.DataFrame,
    *,
    expected_sectors: int = EXPECTED_EQUITY_SECTORS,
    window: int = MOOD_WINDOW,
    warmup: int = MOOD_WARMUP_OBSERVATIONS,
) -> pd.DataFrame:
    """Classify each equity trading date's news mood using only earlier dates.

    `fusion.prepare_signal_frame` does the panel validation - duplicate
    date-sector rows, mid-series gaps and non-finite values all raise there - and
    returns the LAGGED index only, so `raw_sentiment_index` never enters this
    calculation.

    The window is never shortened: a date with fewer than `window` observations
    behind it gets no `mood_20d` at all, and a date with fewer than `warmup`
    prior mood observations gets no state.
    """
    wide = fusion.prepare_signal_frame(sector_index)
    if wide.shape[1] != expected_sectors:
        raise ValueError(
            f"the sector index covers {wide.shape[1]} sector(s), expected {expected_sectors}: "
            f"{sorted(wide.columns)}"
        )

    cross_sector_mean = wide.mean(axis=1)
    mood = cross_sector_mean.rolling(window, min_periods=window).mean()

    # Built by the same helpers `validate_mood_table` uses to check the result,
    # so the producing and the checking path cannot drift apart. Equality with
    # either threshold reads as normal: a boundary value is not evidence of an
    # unusual mood.
    lower, upper, prior_count = _mood_thresholds(mood, warmup)
    state, classified = _classify_mood(mood, lower, upper, prior_count, warmup)

    table = pd.DataFrame({
        "date": mood.index,
        "cross_sector_mean": cross_sector_mean.to_numpy(),
        "mood_20d": mood.to_numpy(),
        "lower_threshold": lower.to_numpy(),
        "upper_threshold": upper.to_numpy(),
        "prior_mood_observations": prior_count.to_numpy().astype(int),
        "mood_state": state.to_numpy(),
        "is_warmup": (~classified).to_numpy(),
    }).reset_index(drop=True)

    unexpected = sorted(set(table["mood_state"].dropna()) - set(MOOD_STATES))
    if unexpected:                                              # pragma: no cover
        raise AssertionError(f"unexpected mood state label(s): {unexpected}")
    if table.loc[table["is_warmup"], "mood_state"].notna().any():
        raise AssertionError("a warm-up date carries a mood state")
    if table.loc[~table["is_warmup"], "mood_state"].isna().any():
        raise AssertionError("a classified date carries no mood state")
    return table[MOOD_COLUMNS]


# Reconstruction runs the same arithmetic on the same inputs, so an untouched
# in-memory table matches exactly; this tolerance only absorbs a CSV round trip.
MOOD_RECONSTRUCTION_TOLERANCE = 1e-12


def _mood_thresholds(mood: pd.Series, warmup: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Reconstruct the strictly-prior thresholds and the prior-observation count.

    `shift(1)` is what makes "strictly before t" structural: the expanding window
    that classifies date t starts from a series in which t's own value does not
    exist yet.
    """
    prior = mood.shift(1)
    lower = prior.expanding(warmup).quantile(
        MOOD_LOWER_QUANTILE, interpolation=QUANTILE_INTERPOLATION)
    upper = prior.expanding(warmup).quantile(
        MOOD_UPPER_QUANTILE, interpolation=QUANTILE_INTERPOLATION)
    return lower, upper, prior.notna().cumsum()


def _classify_mood(mood: pd.Series, lower: pd.Series, upper: pd.Series,
                   prior_count: pd.Series, warmup: int) -> tuple[pd.Series, pd.Series]:
    """The state rule: strict on both tails, inclusive in the middle."""
    classified = mood.notna() & (prior_count >= warmup) & lower.notna() & upper.notna()
    state = pd.Series(pd.NA, index=mood.index, dtype="object")
    state[classified & (mood < lower)] = STATE_LOW
    state[classified & (mood > upper)] = STATE_HIGH
    state[classified & mood.between(lower, upper, inclusive="both")] = STATE_NORMAL
    return state, classified


def _first_offender(mask: pd.Series, dates: pd.Series) -> str:
    return str(pd.Timestamp(dates[mask].iloc[0]).date())


def validate_mood_table(
    mood: pd.DataFrame, *, warmup: int = MOOD_WARMUP_OBSERVATIONS
) -> pd.DataFrame:
    """Check a mood table by rebuilding it, not by trusting the columns it carries.

    A table can be structurally perfect and still be wrong in the one way that
    matters: thresholds computed with hindsight. Full-sample terciles, or a
    threshold copied back from a later date, look exactly like honest numbers.
    So every derived field - `prior_mood_observations`, both thresholds,
    `is_warmup` and `mood_state` - is recomputed here from `mood_20d` alone and
    compared, and any disagreement names the field and the first date it appears.
    """
    missing = sorted(set(MOOD_COLUMNS) - set(mood.columns))
    if missing:
        raise ValueError(f"the mood table is missing required column(s): {missing}")
    frame = mood.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if frame["date"].duplicated().any():
        repeated = sorted(frame.loc[frame["date"].duplicated(), "date"].dt.date.unique())
        raise ValueError(f"the mood table repeats date(s): {repeated}")
    if not frame["date"].is_monotonic_increasing:
        raise ValueError("the mood table is not sorted by date")
    labels = sorted(set(frame["mood_state"].dropna()) - set(MOOD_STATES))
    if labels:
        raise ValueError(f"the mood table carries unknown state label(s): {labels}")

    dates = frame["date"].reset_index(drop=True)
    means = pd.to_numeric(frame["cross_sector_mean"], errors="coerce").reset_index(drop=True)
    if not np.isfinite(means.to_numpy(dtype=float)).all():
        bad = ~np.isfinite(means.to_numpy(dtype=float))
        raise ValueError(
            f"cross_sector_mean is not finite, first at {_first_offender(pd.Series(bad), dates)}"
        )

    observed = pd.to_numeric(frame["mood_20d"], errors="coerce").reset_index(drop=True)
    present = observed.notna()
    if not present.any():
        raise ValueError("the mood table holds no mood_20d observation")
    if not np.isfinite(observed[present].to_numpy(dtype=float)).all():
        bad = present & ~observed.map(lambda v: np.isfinite(v) if pd.notna(v) else True)
        raise ValueError(
            f"mood_20d is not finite, first at {_first_offender(bad, dates)}"
        )
    # A leading run of nulls is the incomplete rolling window; a null after the
    # series has started is a hole, and a hole would silently shorten every
    # expanding window that follows it.
    first_valid = int(present.idxmax())
    internal_gap = ~present & (present.index > first_valid)
    if internal_gap.any():
        raise ValueError(
            f"mood_20d has an internal gap after its first observation, first at "
            f"{_first_offender(internal_gap, dates)}"
        )

    lower, upper, prior_count = _mood_thresholds(observed, warmup)
    expected_state, classified = _classify_mood(observed, lower, upper, prior_count, warmup)

    # A count, checked as a count. Casting to int first would truncate 125.5 to
    # 125 and accept it against an expected 125, so the fractional part is
    # inspected BEFORE any comparison and integer-valued floats (125.0) pass.
    stated_prior = pd.to_numeric(
        frame["prior_mood_observations"], errors="coerce"
    ).reset_index(drop=True)
    unparsed = stated_prior.isna()
    if unparsed.any():
        raise ValueError(
            f"prior_mood_observations is not a number, first at "
            f"{_first_offender(unparsed, dates)}"
        )
    counted = stated_prior.to_numpy(dtype=float)
    not_finite = ~np.isfinite(counted)
    if not_finite.any():
        raise ValueError(
            f"prior_mood_observations is not finite, first at "
            f"{_first_offender(pd.Series(not_finite), dates)}"
        )
    negative = counted < 0
    if negative.any():
        raise ValueError(
            f"prior_mood_observations is negative, first at "
            f"{_first_offender(pd.Series(negative), dates)}"
        )
    fractional = counted != np.floor(counted)
    if fractional.any():
        first = int(np.argmax(fractional))
        raise ValueError(
            f"prior_mood_observations is not a whole number ({float(counted[first])!r}), first at "
            f"{_first_offender(pd.Series(fractional), dates)}"
        )
    mismatch = pd.Series(counted != prior_count.to_numpy(dtype=float))
    if mismatch.any():
        raise ValueError(
            f"prior_mood_observations does not match the shifted non-null count, first at "
            f"{_first_offender(mismatch, dates)}"
        )

    for field, rebuilt in (("lower_threshold", lower), ("upper_threshold", upper)):
        stated = pd.to_numeric(frame[field], errors="coerce").reset_index(drop=True)
        if (stated.isna() != rebuilt.isna()).any():
            wrong = stated.isna() != rebuilt.isna()
            raise ValueError(
                f"{field} is null where the strictly-prior calculation is available (or the "
                f"reverse), first at {_first_offender(wrong, dates)}"
            )
        both = stated.notna()
        gap = (stated[both] - rebuilt[both]).abs()
        if (gap > MOOD_RECONSTRUCTION_TOLERANCE).any():
            wrong = pd.Series(False, index=stated.index)
            wrong[both] = gap > MOOD_RECONSTRUCTION_TOLERANCE
            raise ValueError(
                f"{field} does not match the value rebuilt from mood_20d.shift(1)."
                f"expanding({warmup}) - a threshold that used date t itself, or the full "
                f"sample, would look like this - first at {_first_offender(wrong, dates)}"
            )

    stated_lower = pd.to_numeric(frame["lower_threshold"], errors="coerce").reset_index(drop=True)
    stated_upper = pd.to_numeric(frame["upper_threshold"], errors="coerce").reset_index(drop=True)
    inverted = stated_lower.notna() & stated_upper.notna() & (stated_lower > stated_upper)
    if inverted.any():
        raise ValueError(
            f"lower_threshold exceeds upper_threshold, first at "
            f"{_first_offender(inverted, dates)}"
        )

    stated_warmup = frame["is_warmup"].reset_index(drop=True)
    if not pd.api.types.is_bool_dtype(stated_warmup):
        raise ValueError(f"is_warmup must be boolean, not {stated_warmup.dtype}")
    wrong_warmup = stated_warmup != ~classified
    if wrong_warmup.any():
        raise ValueError(
            f"is_warmup does not match whether a state could be assigned, first at "
            f"{_first_offender(wrong_warmup, dates)}"
        )

    stated_state = frame["mood_state"].reset_index(drop=True)
    sentinel = "<none>"
    wrong_state = stated_state.fillna(sentinel) != expected_state.fillna(sentinel)
    if wrong_state.any():
        first = int(wrong_state.idxmax())
        raise ValueError(
            f"mood_state does not match the low/high/normal rule applied to mood_20d and its "
            f"strictly-prior thresholds: {stated_state[first]!r} where "
            f"{expected_state[first]!r} is required, first at "
            f"{_first_offender(wrong_state, dates)}"
        )
    return frame


def validate_fund_returns(fund_returns: pd.DataFrame) -> pd.DataFrame:
    """Check the saved return series before anything is joined to it."""
    missing = sorted(set(REQUIRED_RETURN_COLUMNS) - set(fund_returns.columns))
    if missing:
        raise ValueError(f"fund returns are missing required column(s): {missing}")

    frame = fund_returns.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.duplicated(["fund_name", "date"]).any():
        offenders = (frame.loc[frame.duplicated(["fund_name", "date"]), ["fund_name", "date"]]
                     .head(3).to_dict("records"))
        raise ValueError(f"fund returns have duplicate (fund, date) rows: {offenders}")
    values = frame["daily_return"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("fund returns contain non-finite daily returns")
    unknown = sorted(set(frame["asset_family"]) - set(KNOWN_FAMILIES))
    if unknown:
        raise ValueError(
            f"fund returns carry unknown asset family/families {unknown}; expected one of "
            f"{list(KNOWN_FAMILIES)}"
        )
    return frame


def align_returns_to_mood(
    fund_returns: pd.DataFrame, mood: pd.DataFrame
) -> pd.DataFrame:
    """Line every saved fund-return row up with a mood state it could have known.

    Returns are preserved exactly - this is a left join, never a recomputation -
    and each family uses its own calendar rule: equity-calendar funds read the
    same trading date, crypto funds read the most recent classified equity date
    strictly before their own.
    """
    returns = validate_fund_returns(fund_returns)
    table = validate_mood_table(mood)
    classified = table[table["mood_state"].notna()].copy()
    carried = ["date", "mood_20d", "lower_threshold", "upper_threshold", "mood_state"]

    equity_side = returns[returns["asset_family"].isin(EQUITY_CALENDAR_FAMILIES)].copy()
    unmatched = sorted(set(equity_side["date"]) - set(table["date"]))
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} equity-calendar return date(s) have no mood observation, "
            f"e.g. {[str(pd.Timestamp(d).date()) for d in unmatched[:3]]}"
        )
    equity_side = equity_side.merge(
        table[carried].rename(columns={"date": "mood_source_date"}),
        left_on="date", right_on="mood_source_date", how="left",
    )
    equity_side["alignment_rule"] = ALIGNMENT_SAME_DATE

    crypto_side = returns[returns["asset_family"].isin(CRYPTO_CALENDAR_FAMILIES)].copy()
    if len(crypto_side):
        crypto_side = pd.merge_asof(
            crypto_side.sort_values("date"),
            classified[carried].rename(columns={"date": "mood_source_date"})
            .sort_values("mood_source_date"),
            left_on="date", right_on="mood_source_date",
            direction="backward", allow_exact_matches=False,
        )
    else:                                                       # pragma: no cover
        for column in ("mood_source_date", "mood_20d", "lower_threshold",
                       "upper_threshold", "mood_state"):
            crypto_side[column] = pd.NA
    crypto_side["alignment_rule"] = ALIGNMENT_PRIOR_DATE

    aligned = pd.concat([equity_side, crypto_side], ignore_index=True)
    aligned = aligned.sort_values(["fund_name", "date"]).reset_index(drop=True)

    _check_alignment(aligned, returns)
    return aligned[ALIGNED_COLUMNS]


def _check_alignment(aligned: pd.DataFrame, returns: pd.DataFrame) -> None:
    """No row invented, none lost, no return altered, no future mood used."""
    if len(aligned) != len(returns):
        raise AssertionError(
            f"alignment produced {len(aligned)} rows from {len(returns)} return rows"
        )
    keys = ["fund_name", "date"]
    left = aligned.set_index(keys)["daily_return"].sort_index()
    right = returns.set_index(keys)["daily_return"].sort_index()
    if not left.index.equals(right.index):
        raise AssertionError("alignment changed the set of (fund, date) rows")
    if not (left.to_numpy() == right.to_numpy()).all():
        raise AssertionError("alignment altered a daily return")

    dated = aligned[aligned["mood_source_date"].notna()]
    future = dated[dated["mood_source_date"] > dated["date"]]
    if len(future):
        row = future.iloc[0]
        raise AssertionError(
            f"{row['fund_name']} on {row['date'].date()} reads a mood dated "
            f"{pd.Timestamp(row['mood_source_date']).date()}"
        )
    equity_rows = dated[dated["asset_family"].isin(EQUITY_CALENDAR_FAMILIES)]
    if (equity_rows["mood_source_date"] != equity_rows["date"]).any():
        raise AssertionError("an equity-calendar fund did not read its own trading date")
    crypto_rows = dated[dated["asset_family"].isin(CRYPTO_CALENDAR_FAMILIES)]
    if (crypto_rows["mood_source_date"] >= crypto_rows["date"]).any():
        offender = crypto_rows[crypto_rows["mood_source_date"] >= crypto_rows["date"]].iloc[0]
        raise AssertionError(
            f"{offender['fund_name']} on {offender['date'].date()} reads a same-date or later "
            "mood observation"
        )


# ---------------------------------------------------------------------------
# 5. Descriptive summaries by mood period
# ---------------------------------------------------------------------------
#
# What this is: a description of what each fund DID during periods the news tone
# was unusually low, ordinary, or unusually high. What it is not: a ranking, a
# recommendation, a claim that news tone moved any price, or a forecast. The
# mood states are highly persistent, so a state is closer to a stretch of
# calendar than to an independent draw - `n_episodes` and `year_composition` are
# reported next to `n_days` precisely so a reader can see that for themselves.

PERIODS_PER_YEAR_BY_FAMILY = {
    "Equity": portfolios.EQUITY_PERIODS_PER_YEAR,
    "Combined": portfolios.COMBINED_PERIODS_PER_YEAR,
    CRYPTO_FAMILY: portfolios.CRYPTO_PERIODS_PER_YEAR,
}
MINIMUM_OBSERVATIONS_FOR_VOLATILITY = 2

MOOD_SUMMARY_COLUMNS = [
    "fund_name", "mood_state", "n_days", "n_episodes",
    "median_daily_return", "mean_daily_return", "annualised_mean_return",
    "periods_per_year", "volatility", "share_positive_days",
    "year_composition", "first_date", "last_date",
]
MOOD_SUMMARY_NOTE = (
    "descriptive historical conditional performance: what each fund did during periods "
    "already classified by news tone, not a forecast, not a ranking, and not evidence that "
    "news tone moved any price"
)


def _year_composition(dates: pd.Series) -> str:
    """Observation count by calendar year as a compact, sorted JSON string."""
    counts = dates.dt.year.value_counts().sort_index()
    return json.dumps({str(year): int(n) for year, n in counts.items()},
                      sort_keys=True, separators=(",", ":"))


def _episode_starts(group: pd.DataFrame) -> pd.Series:
    """True where an observation begins a new run of the same mood state.

    A run is broken by a CHANGE OF STATE, never by a gap in the calendar, so a
    weekend or a holiday inside an unbroken stretch of `high` stays one episode.
    """
    state = group["mood_state"]
    return state.ne(state.shift())


def summarise_mood_periods(aligned: pd.DataFrame) -> pd.DataFrame:
    """Describe each fund's realised returns inside each historical mood state.

    Takes the validated output of `align_returns_to_mood` and reports, per fund
    and state, how many days and how many separate episodes it covers, the
    middle and average daily return, an annualised mean on the fund's own
    calendar, realised volatility, the share of up days, and which calendar years
    the observations came from.

    The annualised mean is the arithmetic daily mean scaled by the fund's
    periods per year - a description of the average day inside those periods, not
    a compounded return an investor earned and not a return anyone should expect.
    The median deliberately stays daily: annualising a median is not meaningful.

    The frame is never mutated; every statistic is returned at full precision.
    """
    frame = _validated_summary_input(aligned)

    rows = []
    for fund, group in frame.groupby("fund_name", sort=True):
        group = group.sort_values("date", kind="mergesort")
        family = group["asset_family"].iloc[0]
        periods = PERIODS_PER_YEAR_BY_FAMILY[family]
        starts = _episode_starts(group)

        for state in MOOD_STATES:
            in_state = group[group["mood_state"] == state]
            returns = in_state["daily_return"].astype(float)
            if len(returns) < MINIMUM_OBSERVATIONS_FOR_VOLATILITY:
                raise ValueError(
                    f"{fund} has {len(returns)} observation(s) in the '{state}' state; at "
                    f"least {MINIMUM_OBSERVATIONS_FOR_VOLATILITY} are needed for a sample "
                    "standard deviation"
                )
            mean = float(returns.mean())
            rows.append({
                "fund_name": fund,
                "mood_state": state,
                "n_days": len(returns),
                "n_episodes": int(starts[group["mood_state"] == state].sum()),
                "median_daily_return": float(returns.median()),
                "mean_daily_return": mean,
                "annualised_mean_return": mean * periods,
                "periods_per_year": int(periods),
                "volatility": float(returns.std(ddof=1) * np.sqrt(periods)),
                "share_positive_days": float((returns > 0).mean()),
                "year_composition": _year_composition(in_state["date"]),
                "first_date": pd.Timestamp(in_state["date"].min()),
                "last_date": pd.Timestamp(in_state["date"].max()),
            })

    summary = pd.DataFrame(rows)[MOOD_SUMMARY_COLUMNS]
    order = pd.Categorical(summary["mood_state"], categories=MOOD_STATES, ordered=True)
    summary = (summary.assign(_state_order=order)
               .sort_values(["fund_name", "_state_order"], kind="mergesort")
               .drop(columns="_state_order")
               .reset_index(drop=True))
    _check_summary(summary, frame)
    return summary


SUMMARY_IDENTITY_COLUMNS = ("fund_name", "asset_family", "method", "mood_state")


def _require_identity(frame: pd.DataFrame, column: str) -> None:
    """A label must be a real, non-blank string before anything is grouped by it.

    Blank and missing labels are rejected, never repaired: filling or stripping
    them would invent a fund, a family or a state that the caller never claimed,
    and every later error message would then point at the wrong row.
    """
    values = frame[column]
    missing = values.isna()
    if missing.any():
        position = int(np.argmax(missing.to_numpy()))
        raise ValueError(f"{column} is missing at row {position}")
    wrong_type = ~values.map(lambda value: isinstance(value, str))
    if wrong_type.any():
        position = int(np.argmax(wrong_type.to_numpy()))
        raise ValueError(
            f"{column} must be a string; row {position} holds {values.iloc[position]!r}"
        )
    blank = values.str.strip() == ""
    if blank.any():
        position = int(np.argmax(blank.to_numpy()))
        raise ValueError(f"{column} is empty or whitespace-only at row {position}")


def _validated_summary_input(aligned: pd.DataFrame) -> pd.DataFrame:
    """Every precondition the summary depends on, checked on a copy.

    Order matters: columns, then emptiness, then the identity labels the grouping
    relies on, then the dates, and only then the values. A malformed label or
    date checked late surfaces as a confusing group-size error or an internal
    assertion instead of a statement about the row that is actually wrong.
    """
    required = ("fund_name", "asset_family", "method", "date", "daily_return", "mood_state")
    missing = sorted(set(required) - set(aligned.columns))
    if missing:
        raise ValueError(f"the aligned frame is missing required column(s): {missing}")
    if len(aligned) == 0:
        raise ValueError("the aligned frame is empty; there is nothing to summarise")

    frame = aligned.copy().reset_index(drop=True)
    for column in SUMMARY_IDENTITY_COLUMNS:
        _require_identity(frame, column)

    # `errors="coerce"` turns anything unparseable into NaT rather than raising a
    # pandas-internal error, so the row can be named here instead. A mixed-type
    # date column makes pandas warn about falling back to per-element parsing;
    # that is precisely the input about to be rejected, so the warning would only
    # arrive ahead of a clearer message.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Could not infer format",
                                category=UserWarning)
        parsed = pd.to_datetime(frame["date"], errors="coerce")
    unparsed = parsed.isna()
    if unparsed.any():
        position = int(np.argmax(unparsed.to_numpy()))
        raise ValueError(
            f"date is missing or cannot be parsed at row {position} "
            f"({frame['fund_name'].iloc[position]}, {frame['date'].iloc[position]!r})"
        )
    frame["date"] = parsed
    if frame.duplicated(["fund_name", "date"]).any():
        offenders = (frame.loc[frame.duplicated(["fund_name", "date"]),
                               ["fund_name", "date"]].head(3).to_dict("records"))
        raise ValueError(f"the aligned frame has duplicate (fund, date) rows: {offenders}")

    returns = pd.to_numeric(frame["daily_return"], errors="coerce")
    if returns.isna().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        first = frame.loc[returns.isna() | ~np.isfinite(returns.fillna(np.inf)), :].iloc[0]
        raise ValueError(
            f"daily_return is missing or not finite, first at {first['fund_name']} on "
            f"{pd.Timestamp(first['date']).date()}"
        )
    frame["daily_return"] = returns

    unknown_states = sorted(set(frame["mood_state"]) - set(MOOD_STATES))
    if unknown_states:
        raise ValueError(f"the aligned frame carries unknown mood state(s): {unknown_states}")

    unknown_families = sorted(set(frame["asset_family"]) - set(PERIODS_PER_YEAR_BY_FAMILY))
    if unknown_families:
        raise ValueError(
            f"the aligned frame carries unknown asset family/families {unknown_families}; "
            f"expected one of {sorted(PERIODS_PER_YEAR_BY_FAMILY)}"
        )

    identity = frame.groupby("fund_name")[["asset_family", "method"]].nunique()
    unstable = identity[(identity > 1).any(axis=1)]
    if len(unstable):
        raise ValueError(
            f"{unstable.index[0]} does not carry one asset_family and method across its rows"
        )

    states_per_fund = frame.groupby("fund_name")["mood_state"].nunique()
    incomplete = states_per_fund[states_per_fund != len(MOOD_STATES)]
    if len(incomplete):
        fund = incomplete.index[0]
        present = sorted(frame.loc[frame["fund_name"] == fund, "mood_state"].unique())
        raise ValueError(
            f"{fund} covers {present} rather than all {len(MOOD_STATES)} mood states, so its "
            "states cannot be compared on equal terms"
        )
    return frame


def _check_summary(summary: pd.DataFrame, frame: pd.DataFrame) -> None:
    """The summary must reconcile to the rows it was built from."""
    if summary.duplicated(["fund_name", "mood_state"]).any():
        raise AssertionError("the summary repeats a (fund, state) pair")
    expected_rows = frame["fund_name"].nunique() * len(MOOD_STATES)
    if len(summary) != expected_rows:
        raise AssertionError(f"the summary holds {len(summary)} rows, expected {expected_rows}")
    counted = summary.groupby("fund_name")["n_days"].sum()
    observed = frame.groupby("fund_name").size()
    if not counted.sort_index().equals(observed.sort_index()):
        raise AssertionError("summary day counts do not reconcile to the aligned rows")
    for _, row in summary.iterrows():
        parts = json.loads(row["year_composition"])
        if sum(parts.values()) != row["n_days"]:
            raise AssertionError(
                f"{row['fund_name']} / {row['mood_state']}: year_composition sums to "
                f"{sum(parts.values())}, not {row['n_days']}"
            )
    numeric = ["median_daily_return", "mean_daily_return", "annualised_mean_return",
               "volatility", "share_positive_days"]
    if not np.isfinite(summary[numeric].to_numpy(dtype=float)).all():
        raise AssertionError("the summary holds a non-finite statistic")


# ---------------------------------------------------------------------------
# 6. Newey-West HAC contrast between the high and low mood periods
# ---------------------------------------------------------------------------
#
# The question this answers is narrow and backward-looking: across the sample,
# how different was the average day inside a `high` news-tone period from the
# average day inside a `low` one, and how much of that difference survives an
# error structure that is neither independent nor identically distributed?
#
# It is NOT a test of predictive power. The mood states are long, persistent
# stretches of calendar - each fund's 753 or 1,095 observations resolve into
# roughly 80 episodes - so a difference here mostly compares periods, not
# treatments. Nothing here ranks funds, and no p-value or significance label is
# produced, because a standard error alone does not license either.

# Three regressors and the small-sample correction need more than three rows:
# with n == k the correction divides by (n - k) and the fit is degenerate anyway.
MINIMUM_OBSERVATIONS_PER_STATE = 2
N_MOOD_REGRESSORS = 3

CONTRAST_VECTOR = (0.0, 1.0, -1.0)          # constant, high indicator, low indicator
HAC_KERNEL = "bartlett"
HAC_USE_CORRECTION = True
HAC_LAG_RULE = "floor(4 * (n / 100) ** (2 / 9)), bounded above by n - 1"
CONTRAST_ANALYSIS_STATUS = "exploratory description, not a test of predictive power"
REFERENCE_STATE = STATE_NORMAL

CONTRAST_COLUMNS = [
    "fund_name", "asset_family", "method", "n_days", "n_low", "n_normal", "n_high",
    "periods_per_year", "high_minus_low_daily", "high_minus_low_annualised",
    "newey_west_se_daily", "newey_west_se", "newey_west_lag", "analysis_status",
]


def newey_west_lag(n_observations: int) -> int:
    """The declared, deterministic bandwidth: no data-driven bandwidth search.

    `floor(4 * (n / 100) ** (2 / 9))`, bounded above by `n - 1` so the kernel
    cannot reach past the sample. Fixed in advance, so the lag is a property of
    the sample size rather than of the result it produces.
    """
    if n_observations < 2:
        raise ValueError(
            f"a HAC lag needs at least 2 observations; got {n_observations}"
        )
    lag = int(np.floor(4.0 * (n_observations / 100.0) ** (2.0 / 9.0)))
    return int(min(lag, n_observations - 1))


def _load_statsmodels():
    """Imported lazily so the deployed app never needs the estimation stack.

    `src.sentiment_link` is read by build-time analysis, and this is the only
    function in it that needs statsmodels. Importing at module scope would make
    the whole module - and anything that later imports it - fail on a runtime
    environment that ships without it.
    """
    try:
        import statsmodels.api as sm
    except ImportError as error:                                # pragma: no cover
        raise ImportError(
            "newey_west_mood_contrasts needs statsmodels, which is a build-time "
            "requirement for this analysis; install it before running the study"
        ) from error
    return sm


def _hac_contrast(returns: np.ndarray, design: np.ndarray, lag: int) -> tuple[float, float]:
    """OLS with a Bartlett HAC covariance, then the [0, 1, -1] contrast.

    Returns the daily high-minus-low estimate and its HAC standard error. The
    design is [constant, high, low], so `normal` is the omitted reference state
    and each coefficient is that state's mean gap from it.

    Every shape and rank precondition is checked here rather than left to the
    estimator: a degenerate sample reaching statsmodels surfaces as a division by
    zero inside the small-sample correction, which says nothing about the data.
    """
    returns = np.asarray(returns, dtype=float)
    design = np.asarray(design, dtype=float)
    if design.ndim != 2:
        raise ValueError(f"the mood design matrix must be 2-dimensional; got {design.ndim}")
    if len(returns) != design.shape[0]:
        raise ValueError(
            f"returns and design disagree on length: {len(returns)} against "
            f"{design.shape[0]} row(s)"
        )
    n_observations, n_regressors = design.shape
    if HAC_USE_CORRECTION and n_observations <= n_regressors:
        raise ValueError(
            f"the small-sample correction needs more observations than regressors; got "
            f"{n_observations} observation(s) for {n_regressors} regressor(s)"
        )
    if np.linalg.matrix_rank(design) < n_regressors:
        raise ValueError(
            "the mood design matrix is rank deficient: a fund needs observations in the "
            "reference state and in both compared states"
        )

    sm = _load_statsmodels()

    model = sm.OLS(returns, design)
    fitted = model.fit(cov_type="HAC", cov_kwds={
        "maxlags": lag, "kernel": HAC_KERNEL, "use_correction": HAC_USE_CORRECTION,
    })
    covariance = np.asarray(fitted.cov_params(), dtype=float)
    if not np.isfinite(covariance).all():
        raise ValueError("the Newey-West covariance matrix is not finite")

    contrast = np.array(CONTRAST_VECTOR, dtype=float)
    estimate = float(contrast @ np.asarray(fitted.params, dtype=float))
    variance = float(contrast @ covariance @ contrast)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(
            f"the contrast variance is {variance!r}; a Newey-West variance must be finite "
            "and strictly positive to give a usable standard error"
        )
    return estimate, float(np.sqrt(variance))


def newey_west_mood_contrasts(aligned: pd.DataFrame) -> pd.DataFrame:
    """Estimate each fund's historical high-minus-low daily return difference.

    For every fund, `daily_return` is regressed on a constant and two indicators,
    `high` and `low`, with `normal` omitted as the reference state; the reported
    contrast is `beta_high - beta_low`, which for this dummy-only design equals
    `mean(return | high) - mean(return | low)` exactly. The standard error comes
    from a Newey-West HAC covariance with Bartlett weights, the small-sample
    correction, and a lag fixed in advance by sample size.

    Annualisation scales the daily figures by the fund's own periods per year and
    does not compound them - the result describes an average day inside those
    periods, expressed per year for comparability.

    Descriptive only. No p-value, no significance label, no ranking, and no claim
    that news tone caused any return: the mood states are persistent stretches of
    calendar, so this compares periods rather than treatments.
    """
    frame = _validated_summary_input(aligned)

    rows = []
    for fund, group in frame.groupby("fund_name", sort=True):
        group = group.sort_values("date", kind="mergesort")
        family = group["asset_family"].iloc[0]
        periods = PERIODS_PER_YEAR_BY_FAMILY[family]
        state = group["mood_state"].to_numpy()
        returns = group["daily_return"].to_numpy(dtype=float)
        for label in MOOD_STATES:
            observed = int((state == label).sum())
            if observed < MINIMUM_OBSERVATIONS_PER_STATE:
                raise ValueError(
                    f"{fund} has {observed} observation(s) in the '{label}' state; at least "
                    f"{MINIMUM_OBSERVATIONS_PER_STATE} are required in each of "
                    f"{list(MOOD_STATES)} before a Newey-West contrast can be estimated"
                )

        high = (state == STATE_HIGH).astype(float)
        low = (state == STATE_LOW).astype(float)
        design = np.column_stack([np.ones(len(returns)), high, low])
        lag = newey_west_lag(len(returns))
        estimate, standard_error = _hac_contrast(returns, design, lag)

        rows.append({
            "fund_name": fund,
            "asset_family": family,
            "method": group["method"].iloc[0],
            "n_days": len(returns),
            "n_low": int(low.sum()),
            "n_normal": int((state == REFERENCE_STATE).sum()),
            "n_high": int(high.sum()),
            "periods_per_year": int(periods),
            "high_minus_low_daily": estimate,
            "high_minus_low_annualised": estimate * periods,
            "newey_west_se_daily": standard_error,
            "newey_west_se": standard_error * periods,
            "newey_west_lag": int(lag),
            "analysis_status": CONTRAST_ANALYSIS_STATUS,
        })

    contrasts = pd.DataFrame(rows)[CONTRAST_COLUMNS]
    contrasts = contrasts.sort_values("fund_name", kind="mergesort").reset_index(drop=True)
    _check_contrasts(contrasts, frame)
    return contrasts


def _check_contrasts(contrasts: pd.DataFrame, frame: pd.DataFrame) -> None:
    """One row per fund, counts reconciling, every estimate usable."""
    if contrasts["fund_name"].duplicated().any():
        raise AssertionError("the contrast table repeats a fund")
    if len(contrasts) != frame["fund_name"].nunique():
        raise AssertionError(
            f"the contrast table holds {len(contrasts)} rows for "
            f"{frame['fund_name'].nunique()} fund(s)"
        )
    counted = contrasts[["n_low", "n_normal", "n_high"]].sum(axis=1)
    if not (counted.to_numpy() == contrasts["n_days"].to_numpy()).all():
        raise AssertionError("state counts do not sum to n_days")
    observed = frame.groupby("fund_name").size().sort_index()
    reported = contrasts.set_index("fund_name")["n_days"].sort_index()
    if not (observed.to_numpy() == reported.to_numpy()).all():
        raise AssertionError("contrast day counts do not reconcile to the aligned rows")
    numeric = ["high_minus_low_daily", "high_minus_low_annualised",
               "newey_west_se_daily", "newey_west_se"]
    if not np.isfinite(contrasts[numeric].to_numpy(dtype=float)).all():
        raise AssertionError("the contrast table holds a non-finite estimate")
    if (contrasts["newey_west_se_daily"] <= 0).any() or (contrasts["newey_west_se"] <= 0).any():
        raise AssertionError("a Newey-West standard error is not strictly positive")


# ---------------------------------------------------------------------------
# 7. Stationary-bootstrap engine for the high-minus-low contrast
# ---------------------------------------------------------------------------
#
# The mood states are long, persistent stretches of calendar, so an ordinary
# bootstrap that resamples single days would break exactly the dependence that
# makes the contrast hard to judge. The stationary bootstrap (Politis and Romano)
# resamples CONTIGUOUS stretches of random length instead: at each position it
# either continues the previous stretch or restarts somewhere new, with a fixed
# restart probability, wrapping at the end of the sample.
#
# What it does: resamples historical paired return-and-state stretches, keeping
# short-range temporal dependence intact through random-length blocks.
#
# What it does not do: prove causality, test predictive power, or make this
# sample representative of the future. It describes how much the observed
# high-minus-low gap moves when the same history is re-drawn in blocks - nothing
# about why the gap exists, and nothing about tomorrow.
#
# The block length and the seed are study-design choices, fixed here in advance
# and never re-chosen after seeing a fund's result.

BOOTSTRAP_REPLICATIONS = 10_000
BOOTSTRAP_EXPECTED_BLOCK_LENGTH = 51
BOOTSTRAP_RESTART_PROBABILITY = 1 / 51
BOOTSTRAP_RANDOM_SEED = 20260811
BOOTSTRAP_BATCH_SIZE = 256
# A draw is rejected only when it contains no high or no low observation. Ten
# attempts per requested replicate is generous for any sample the study can
# legitimately use, and turns a pathological input into an error, not a hang.
BOOTSTRAP_MAX_ATTEMPT_FACTOR = 10

BOOTSTRAP_METHOD_NOTE = (
    "stationary bootstrap (Politis-Romano) on paired return-and-state rows, expected block "
    f"length {BOOTSTRAP_EXPECTED_BLOCK_LENGTH} observations, seed {BOOTSTRAP_RANDOM_SEED}, "
    f"{BOOTSTRAP_REPLICATIONS:,} valid replications; descriptive resampling of the observed "
    "history, not a test of predictive power"
)


def _bootstrap_batch_indices(
    n_observations: int, rows: int, generator: np.random.Generator,
    restart_probability: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Source indices for one bounded batch of replicates, plus the restart mask.

    Each row is one replicate of exactly `n_observations` positions. Position 0
    always restarts. Every later position restarts with `restart_probability`,
    and otherwise continues from the previous index plus one, wrapping from
    `n - 1` back to 0.

    The recursion is resolved without a Python loop: for each position, the most
    recent restart is found by a running maximum, and the index is that restart's
    fresh draw advanced by the distance travelled since it.
    """
    positions = np.arange(n_observations)
    restart = generator.random((rows, n_observations)) < restart_probability
    restart[:, 0] = True
    fresh = generator.integers(0, n_observations, size=(rows, n_observations))

    last_restart = np.maximum.accumulate(np.where(restart, positions, -1), axis=1)
    start = np.take_along_axis(fresh, last_restart, axis=1)
    indices = (start + (positions - last_restart)) % n_observations
    return indices, restart


def _validate_bootstrap_inputs(
    returns, mood_states, replications, expected_block_length, random_seed, batch_size,
) -> tuple[np.ndarray, np.ndarray]:
    """Every precondition, checked before a single draw is made."""
    values = np.asarray(returns)
    states = np.asarray(mood_states, dtype=object)
    if values.ndim != 1 or states.ndim != 1:
        raise ValueError(
            f"returns and mood_states must be 1-dimensional; got {values.ndim} and "
            f"{states.ndim}"
        )
    if len(values) != len(states):
        raise ValueError(
            f"returns and mood_states disagree on length: {len(values)} against {len(states)}"
        )
    if len(values) == 0:
        raise ValueError("the bootstrap needs at least one observation; the input is empty")

    # Converted one position at a time: `np.asarray(..., dtype=float)` raises a
    # bare TypeError on pandas.NA or a string, which names neither the column nor
    # the row. Anything that cannot become a finite float is reported here.
    numeric = np.empty(len(values), dtype=float)
    for position, value in enumerate(values):
        try:
            if value is None or pd.isna(value):
                raise ValueError(f"returns are missing at position {position}")
        except (TypeError, ValueError) as error:
            if isinstance(error, ValueError) and "missing at position" in str(error):
                raise
            raise ValueError(
                f"returns hold a value at position {position} that cannot be tested for "
                f"missingness: {value!r}"
            ) from error
        try:
            converted = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"returns hold a value at position {position} that is not a finite number: "
                f"{value!r}"
            ) from error
        if not np.isfinite(converted):
            raise ValueError(
                f"returns are not finite at position {position}: {value!r}"
            )
        numeric[position] = converted

    for position, label in enumerate(states):
        missing = label is None
        if not missing and not isinstance(label, str):
            try:
                missing = bool(pd.isna(label))
            except (TypeError, ValueError):                     # pragma: no cover
                missing = False
        if missing:
            raise ValueError(f"mood_states is missing at position {position}")
        if not isinstance(label, str):
            raise ValueError(
                f"mood_states must hold strings; position {position} holds {label!r}"
            )
        if label.strip() == "":
            raise ValueError(f"mood_states is empty or whitespace-only at position {position}")
    unknown = sorted(set(states) - set(MOOD_STATES))
    if unknown:
        raise ValueError(f"mood_states carries unknown label(s): {unknown}")
    for label in MOOD_STATES:
        observed = int((states == label).sum())
        if observed < MINIMUM_OBSERVATIONS_PER_STATE:
            raise ValueError(
                f"the '{label}' state holds {observed} observation(s); at least "
                f"{MINIMUM_OBSERVATIONS_PER_STATE} are required in each of "
                f"{list(MOOD_STATES)} before resampling"
            )

    if not isinstance(replications, int | np.integer) or isinstance(replications, bool):
        raise ValueError(f"replications must be an integer; got {replications!r}")
    if replications < 1:
        raise ValueError(f"replications must be positive; got {replications}")
    if isinstance(expected_block_length, bool) or not isinstance(
        expected_block_length, int | float | np.integer | np.floating
    ):
        raise ValueError(
            f"expected_block_length must be a real number; got "
            f"{expected_block_length!r}"
        )
    if not np.isfinite(float(expected_block_length)) or float(expected_block_length) < 1:
        raise ValueError(
            f"expected_block_length must be finite and at least 1; got "
            f"{expected_block_length!r}"
        )
    if not isinstance(random_seed, int | np.integer) or isinstance(random_seed, bool):
        raise ValueError(f"random_seed must be an integer; got {random_seed!r}")
    if random_seed < 0:
        raise ValueError(f"random_seed must be non-negative; got {random_seed}")
    if not isinstance(batch_size, int | np.integer) or isinstance(batch_size, bool):
        raise ValueError(f"batch_size must be an integer; got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive; got {batch_size}")
    return numeric, states


def stationary_bootstrap_high_low(
    returns,
    mood_states,
    *,
    replications: int = BOOTSTRAP_REPLICATIONS,
    expected_block_length: float = BOOTSTRAP_EXPECTED_BLOCK_LENGTH,
    random_seed: int = BOOTSTRAP_RANDOM_SEED,
    batch_size: int = BOOTSTRAP_BATCH_SIZE,
) -> tuple[np.ndarray, int]:
    """Resample the high-minus-low contrast in blocks, preserving dependence.

    Returns the collected daily contrasts - exactly `replications` of them - and
    the number of draws rejected along the way. A draw is rejected only when it
    happens to contain no `high` or no `low` observation, which makes the
    statistic undefined; `normal` rows travel with the resampled sequence but are
    not required in any single replicate, because the statistic compares the high
    and low means only.

    Returns and states are resampled as PAIRED rows: the same index vector reads
    both, so a resampled day keeps the state it actually had.

    Memory is bounded by `batch_size` replicates at a time. No
    `replications x n` matrix of indices, returns or states is ever allocated,
    and each batch is reduced to its contrast values before the next is drawn.

    The procedure describes how the observed gap moves when this history is
    re-drawn in random-length blocks. It does not prove causality, does not test
    predictive power, and does not make the sample representative of the future.
    """
    values, states = _validate_bootstrap_inputs(
        returns, mood_states, replications, expected_block_length, random_seed, batch_size,
    )
    n_observations = len(values)
    restart_probability = 1.0 / float(expected_block_length)
    generator = np.random.default_rng(random_seed)      # never the global state

    is_high = states == STATE_HIGH
    is_low = states == STATE_LOW
    collected: list[np.ndarray] = []
    n_collected = 0
    rejected = 0
    attempts = 0
    max_attempts = replications * BOOTSTRAP_MAX_ATTEMPT_FACTOR + batch_size

    while n_collected < replications:
        remaining_attempts = max_attempts - attempts
        if remaining_attempts <= 0:
            raise ValueError(
                f"the stationary bootstrap could not collect {replications} valid "
                f"replication(s) within a maximum of {max_attempts} draw(s): "
                f"{attempts} attempted, {n_collected} collected, {rejected} rejected for "
                "holding no high or no low observation"
            )
        # The final batch is trimmed to what the ceiling still allows, so the
        # engine can never generate more draws than it declared it would.
        rows = int(min(batch_size, replications - n_collected, remaining_attempts))
        indices, _ = _bootstrap_batch_indices(
            n_observations, rows, generator, restart_probability
        )
        attempts += rows

        sampled_high = is_high[indices]
        sampled_low = is_low[indices]
        high_count = sampled_high.sum(axis=1)
        low_count = sampled_low.sum(axis=1)
        usable = (high_count > 0) & (low_count > 0)
        rejected += int((~usable).sum())
        if usable.any():
            sampled_returns = values[indices]
            high_total = np.where(sampled_high, sampled_returns, 0.0).sum(axis=1)
            low_total = np.where(sampled_low, sampled_returns, 0.0).sum(axis=1)
            contrasts = (high_total[usable] / high_count[usable]
                         - low_total[usable] / low_count[usable])
            collected.append(contrasts)
            n_collected += int(usable.sum())
        # The batch arrays go out of scope here; only the contrasts are kept.
        del indices, sampled_high, sampled_low
        if attempts > max_attempts:                             # pragma: no cover
            raise AssertionError(
                f"the engine generated {attempts} draw(s) against a ceiling of {max_attempts}"
            )
        if n_collected + rejected != attempts:                  # pragma: no cover
            raise AssertionError(
                f"{n_collected} collected plus {rejected} rejected does not equal "
                f"{attempts} attempted"
            )

    distribution = np.concatenate(collected)[:replications]
    if len(distribution) != replications:                       # pragma: no cover
        raise AssertionError(
            f"collected {len(distribution)} contrast(s), expected {replications}"
        )
    if not np.isfinite(distribution).all():                     # pragma: no cover
        raise ValueError("the bootstrap produced a non-finite contrast")
    return distribution, rejected


# ---------------------------------------------------------------------------
# 8. The final mood-period contrast table
# ---------------------------------------------------------------------------
#
# One row per fund, carrying the Newey-West point estimate and standard error
# unchanged alongside a stationary-bootstrap percentile interval. The two
# uncertainty measures answer slightly different questions - one corrects the
# standard error for serial correlation, the other re-draws the history in
# blocks - and neither is a significance test. No p-value, no label, no ranking.

BOOTSTRAP_CI_LOWER_QUANTILE = 0.025
BOOTSTRAP_CI_UPPER_QUANTILE = 0.975
BOOTSTRAP_QUANTILE_METHOD = "linear"

MOOD_THRESHOLD_RULE = (
    "expanding prior-only 1/3 and 2/3 quantiles after 120 prior mood observations; "
    "current date excluded"
)

FINAL_CONTRAST_COLUMNS = [
    "fund_name", "high_minus_low_annualised", "newey_west_se", "newey_west_lag",
    "bootstrap_ci_low", "bootstrap_ci_high", "bootstrap_replications",
    "bootstrap_block_length", "random_seed", "warmup_mood_dates_excluded",
    "live_dates_excluded", "threshold_rule", "alignment_rule", "analysis_status",
]


def _fund_alignment_rule(fund: str, rules: pd.Series) -> str:
    """The single alignment rule a fund's rows all agree on."""
    if rules.isna().any():
        raise ValueError(f"{fund}: alignment_rule is missing on at least one row")
    if not rules.map(lambda value: isinstance(value, str)).all():
        offender = rules[~rules.map(lambda value: isinstance(value, str))].iloc[0]
        raise ValueError(f"{fund}: alignment_rule must be a string; found {offender!r}")
    if (rules.str.strip() == "").any():
        raise ValueError(f"{fund}: alignment_rule is empty or whitespace-only")
    distinct = sorted(rules.unique())
    if len(distinct) != 1:
        raise ValueError(
            f"{fund}: rows carry {len(distinct)} different alignment rules {distinct}; a fund "
            "reads one calendar, not several"
        )
    return distinct[0]


def mood_period_contrast_table(
    aligned: pd.DataFrame,
    *,
    bootstrap_replications: int = BOOTSTRAP_REPLICATIONS,
    expected_block_length: float = BOOTSTRAP_EXPECTED_BLOCK_LENGTH,
    random_seed: int = BOOTSTRAP_RANDOM_SEED,
    batch_size: int = BOOTSTRAP_BATCH_SIZE,
) -> pd.DataFrame:
    """Each fund's high-minus-low contrast with both uncertainty measures.

    The Newey-West estimate, standard error and lag are copied through from
    `newey_west_mood_contrasts` untouched. The interval is the 2.5th and 97.5th
    percentiles of a paired stationary-block resampling of that fund's own
    ordered history, annualised on the fund's calendar without compounding.

    Every fund is resampled from the SAME fixed seed, deliberately: the result
    then cannot depend on the order funds happen to be processed in, and funds
    sharing a mood calendar share their resampling draws. The seed and the block
    length are declared study-design choices, never chosen after seeing a result.

    The table compares historical high-mood and low-mood periods. It does not
    prove that mood caused returns, does not test predictive power, and is
    neither a forecast nor a recommendation. The mood states remain concentrated
    in particular stretches of calendar, which is a limitation of the comparison
    rather than a detail of it - and whether an interval happens to contain zero
    is not reported as significance here, because it is not one.
    """
    if "alignment_rule" not in aligned.columns:
        raise ValueError("the aligned frame is missing the required 'alignment_rule' column")
    frame = _validated_summary_input(aligned)
    frame["alignment_rule"] = aligned["alignment_rule"].to_numpy()
    contrasts = newey_west_mood_contrasts(aligned).set_index("fund_name")

    rows = []
    for fund, group in frame.groupby("fund_name", sort=True):
        group = group.sort_values("date", kind="mergesort")
        rule = _fund_alignment_rule(fund, group["alignment_rule"])
        estimate = contrasts.loc[fund]

        distribution, rejected = stationary_bootstrap_high_low(
            group["daily_return"].to_numpy(dtype=float),
            group["mood_state"].to_numpy(dtype=object),
            replications=bootstrap_replications,
            expected_block_length=expected_block_length,
            random_seed=random_seed,
            batch_size=batch_size,
        )
        if not isinstance(rejected, int | np.integer) or isinstance(rejected, bool):
            raise ValueError(f"{fund}: the rejected-draw count is not an integer: {rejected!r}")
        if rejected < 0:
            raise ValueError(f"{fund}: the rejected-draw count is negative: {rejected}")
        if len(distribution) != bootstrap_replications:
            raise ValueError(
                f"{fund}: the bootstrap returned {len(distribution)} contrast(s), not the "
                f"{bootstrap_replications} valid replication(s) requested"
            )

        periods = int(estimate["periods_per_year"])
        lower_daily, upper_daily = np.quantile(
            distribution,
            [BOOTSTRAP_CI_LOWER_QUANTILE, BOOTSTRAP_CI_UPPER_QUANTILE],
            method=BOOTSTRAP_QUANTILE_METHOD,
        )
        rows.append({
            "fund_name": fund,
            "high_minus_low_annualised": float(estimate["high_minus_low_annualised"]),
            "newey_west_se": float(estimate["newey_west_se"]),
            "newey_west_lag": int(estimate["newey_west_lag"]),
            "bootstrap_ci_low": float(lower_daily) * periods,
            "bootstrap_ci_high": float(upper_daily) * periods,
            "bootstrap_replications": len(distribution),
            "bootstrap_block_length": float(expected_block_length),
            "random_seed": int(random_seed),
            "warmup_mood_dates_excluded": int(MOOD_WARMUP_OBSERVATIONS),
            "live_dates_excluded": int(frame["mood_state"].isna().sum()),
            "threshold_rule": MOOD_THRESHOLD_RULE,
            "alignment_rule": rule,
            "analysis_status": CONTRAST_ANALYSIS_STATUS,
        })

    table = pd.DataFrame(rows)[FINAL_CONTRAST_COLUMNS]
    table = table.sort_values("fund_name", kind="mergesort").reset_index(drop=True)
    _check_final_contrasts(table, contrasts, expected_block_length, random_seed,
                           bootstrap_replications)
    return table


def _check_final_contrasts(table, contrasts, expected_block_length, random_seed,
                           replications) -> None:
    """Intervals usable, metadata declared, Newey-West values untouched."""
    if table["fund_name"].duplicated().any():
        raise AssertionError("the final contrast table repeats a fund")
    if len(table) != len(contrasts):
        raise AssertionError(
            f"the final table holds {len(table)} rows for {len(contrasts)} fund(s)"
        )
    endpoints = table[["bootstrap_ci_low", "bootstrap_ci_high"]].to_numpy(dtype=float)
    if not np.isfinite(endpoints).all():
        offender = table.loc[~np.isfinite(endpoints).all(axis=1), "fund_name"].iloc[0]
        raise ValueError(f"{offender}: a bootstrap interval endpoint is not finite")
    unordered = table["bootstrap_ci_low"] > table["bootstrap_ci_high"]
    if unordered.any():
        offender = table.loc[unordered, "fund_name"].iloc[0]
        raise ValueError(
            f"{offender}: the bootstrap interval is reversed "
            f"({table.loc[unordered, 'bootstrap_ci_low'].iloc[0]!r} > "
            f"{table.loc[unordered, 'bootstrap_ci_high'].iloc[0]!r})"
        )
    for column, expected in (
        ("bootstrap_replications", replications),
        ("bootstrap_block_length", float(expected_block_length)),
        ("random_seed", int(random_seed)),
        ("warmup_mood_dates_excluded", int(MOOD_WARMUP_OBSERVATIONS)),
        ("threshold_rule", MOOD_THRESHOLD_RULE),
        ("analysis_status", CONTRAST_ANALYSIS_STATUS),
    ):
        if not (table[column] == expected).all():
            raise AssertionError(f"{column} does not match the declared value {expected!r}")
    for field in ("high_minus_low_annualised", "newey_west_se", "newey_west_lag"):
        carried = table.set_index("fund_name")[field]
        source = contrasts[field].reindex(carried.index)
        if not (carried.to_numpy() == source.to_numpy()).all():
            raise AssertionError(f"{field} was not carried through unchanged")


__all__ = [
    "ALIGNED_COLUMNS",
    "ALIGNMENT_PRIOR_DATE",
    "ALIGNMENT_SAME_DATE",
    "BOOTSTRAP_BATCH_SIZE",
    "BOOTSTRAP_CI_LOWER_QUANTILE",
    "BOOTSTRAP_CI_UPPER_QUANTILE",
    "BOOTSTRAP_EXPECTED_BLOCK_LENGTH",
    "BOOTSTRAP_MAX_ATTEMPT_FACTOR",
    "BOOTSTRAP_METHOD_NOTE",
    "BOOTSTRAP_QUANTILE_METHOD",
    "BOOTSTRAP_RANDOM_SEED",
    "BOOTSTRAP_REPLICATIONS",
    "BOOTSTRAP_RESTART_PROBABILITY",
    "CONNECTION_CLASSES",
    "CONNECTION_DIRECT",
    "CONNECTION_EXPOSURE",
    "CONNECTION_NONE",
    "CONTRAST_ANALYSIS_STATUS",
    "CONTRAST_COLUMNS",
    "CONTRAST_VECTOR",
    "CONTROL_FUND",
    "CRYPTO_CALENDAR_FAMILIES",
    "CRYPTO_CATEGORY",
    "DIRECT_FUND",
    "EQUITY_CALENDAR_FAMILIES",
    "EXPECTED_CATEGORIES",
    "EXPECTED_EQUITY_SECTORS",
    "EXPECTED_FUNDS",
    "EXPECTED_LATEST_EXPOSURE_ROWS",
    "EXPOSURE_COLUMNS",
    "FINAL_CONTRAST_COLUMNS",
    "HAC_KERNEL",
    "HAC_LAG_RULE",
    "HAC_USE_CORRECTION",
    "KNOWN_FAMILIES",
    "LATEST_EXPOSURE_COLUMNS",
    "LINK_COLUMNS",
    "MATERIAL_WEIGHT_THRESHOLD",
    "MINIMUM_OBSERVATIONS_FOR_VOLATILITY",
    "MINIMUM_OBSERVATIONS_PER_STATE",
    "MOOD_COLUMNS",
    "MOOD_LOWER_QUANTILE",
    "MOOD_RECONSTRUCTION_TOLERANCE",
    "MOOD_STATES",
    "MOOD_SUMMARY_COLUMNS",
    "MOOD_SUMMARY_NOTE",
    "MOOD_THRESHOLD_RULE",
    "MOOD_UPPER_QUANTILE",
    "MOOD_WARMUP_OBSERVATIONS",
    "MOOD_WINDOW",
    "N_MOOD_REGRESSORS",
    "PERIODS_PER_YEAR_BY_FAMILY",
    "PRODUCTION_CLASS_COUNTS",
    "PRODUCTION_SCENARIO_COUNT",
    "QUANTILE_INTERPOLATION",
    "REASON_CONTROL",
    "REASON_DIRECT",
    "REASON_EXPOSURE_COMBINED",
    "REASON_EXPOSURE_EQUITY",
    "REASON_NONE",
    "REFERENCE_STATE",
    "REQUIRED_RETURN_COLUMNS",
    "RESEARCH_PREFIX",
    "RESEARCH_SUFFIX",
    "SIGNAL_NAME",
    "STATE_HIGH",
    "STATE_LOW",
    "STATE_NORMAL",
    "SUMMARY_IDENTITY_COLUMNS",
    "align_returns_to_mood",
    "as_of_date",
    "categories",
    "classify_fund",
    "fund_exposure_history",
    "latest_fund_exposure",
    "mapped_share_history",
    "market_mood_states",
    "mood_period_contrast_table",
    "newey_west_lag",
    "newey_west_mood_contrasts",
    "research_scenario_name",
    "sentiment_link_table",
    "stationary_bootstrap_high_low",
    "summarise_mood_periods",
    "validate_crypto_universe",
    "validate_family_exposure",
    "validate_fund_returns",
    "validate_fund_weights",
    "validate_mood_table",
    "validate_sector_map",
]
