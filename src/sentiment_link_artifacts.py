"""Build the sentiment-link CSV artifacts from the saved Part B outputs.

Build-time only. This module reads the artifacts `scripts/run_part_b.py` already
wrote, derives the sentiment-link tables from them, and writes seven new files.
It never downloads data, never calls `foundation.build_data_foundation()`, never
re-runs an optimiser or a backtest, and the deployed app never imports it.

Two properties matter more than speed here.

**All or nothing.** Every frame is built and validated in memory before a single
byte is written; the write step then goes through temporary files in the target
directory and `os.replace`, so a failed validation cannot leave half a set of
artifacts behind for the next reader to trust.

**Byte-identical on a second run.** Dates are written ISO `YYYY-MM-DD`, row order
is fixed by explicit sorts inside `src/sentiment_link.py`, and the bootstrap runs
from a declared seed, so re-running the builder reproduces the same files exactly.

The tables describe how thirteen published funds relate to the news-sentiment
system and how they behaved during historical high- and low-mood periods. Nothing
here ranks funds, predicts returns, or reads an interval that contains zero as a
significance test.
"""
from __future__ import annotations

import os
import pathlib
import tempfile
from dataclasses import dataclass

import pandas as pd

from src import fusion
from src import sentiment_link as link

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "results" / "data"
TABLES_DIR = ROOT / "results" / "tables"
ISO_DATE = "%Y-%m-%d"

# The saved inputs. Every one is read; not one is rewritten.
FUND_WEIGHTS = DATA_DIR / "fund_weights.csv"
FUND_RETURNS = DATA_DIR / "fund_returns.csv"
SECTOR_INDEX = DATA_DIR / "sector_sentiment_index.csv"
CURRENT_HOLDINGS = TABLES_DIR / "current_fund_holdings.csv"
REQUIRED_INPUTS = (FUND_WEIGHTS, FUND_RETURNS, SECTOR_INDEX, CURRENT_HOLDINGS)

# The seven outputs, with the shape each must have before anything is written.
LINKS_PATH = TABLES_DIR / "sentiment_fund_links.csv"
EXPOSURE_HISTORY_PATH = DATA_DIR / "sentiment_fund_exposure_history.csv"
LATEST_EXPOSURE_PATH = TABLES_DIR / "sentiment_latest_fund_exposure.csv"
MOOD_STATES_PATH = DATA_DIR / "sentiment_market_mood_states.csv"
MOOD_ALIGNMENT_PATH = DATA_DIR / "sentiment_fund_mood_alignment.csv"
MOOD_SUMMARY_PATH = TABLES_DIR / "sentiment_mood_period_summary.csv"
MOOD_CONTRAST_PATH = TABLES_DIR / "sentiment_mood_period_contrast.csv"

EXPECTED_REBALANCES = 36
EXPECTED_MOOD_ROWS = 1_005
EXPECTED_ALIGNED_ROWS = 11_157
EXPECTED_SHAPES = {
    LINKS_PATH.name: (13, 15),
    EXPOSURE_HISTORY_PATH.name: (5_148, 8),
    LATEST_EXPOSURE_PATH.name: (143, 10),
    MOOD_STATES_PATH.name: (EXPECTED_MOOD_ROWS, 8),
    MOOD_ALIGNMENT_PATH.name: (EXPECTED_ALIGNED_ROWS, 11),
    MOOD_SUMMARY_PATH.name: (39, 13),
    MOOD_CONTRAST_PATH.name: (13, 14),
}
EQUITY_MAP_FUND = "Equity Equal Weight"
CRYPTO_MAP_FUND = "Crypto Equal Weight"


@dataclass(frozen=True)
class SentimentLinkArtifacts:
    """The seven frames, built and validated together before any write."""

    links: pd.DataFrame
    exposure_history: pd.DataFrame
    latest_exposure: pd.DataFrame
    mood_states: pd.DataFrame
    mood_alignment: pd.DataFrame
    mood_summary: pd.DataFrame
    mood_contrast: pd.DataFrame

    def as_mapping(self) -> dict[pathlib.Path, pd.DataFrame]:
        """Target path to frame, in the order the builder produces them."""
        return {
            LINKS_PATH: self.links,
            EXPOSURE_HISTORY_PATH: self.exposure_history,
            LATEST_EXPOSURE_PATH: self.latest_exposure,
            MOOD_STATES_PATH: self.mood_states,
            MOOD_ALIGNMENT_PATH: self.mood_alignment,
            MOOD_SUMMARY_PATH: self.mood_summary,
            MOOD_CONTRAST_PATH: self.mood_contrast,
        }


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _require_inputs(root: pathlib.Path) -> None:
    missing = [path.name for path in _input_paths(root) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"the sentiment-link builder needs saved Part B artifacts that are absent: "
            f"{missing}; run `python scripts/run_part_b.py` first"
        )


def _input_paths(root: pathlib.Path) -> tuple[pathlib.Path, ...]:
    return (
        root / "results" / "data" / "fund_weights.csv",
        root / "results" / "data" / "fund_returns.csv",
        root / "results" / "data" / "sector_sentiment_index.csv",
        root / "results" / "tables" / "current_fund_holdings.csv",
    )


def load_universe(holdings: pd.DataFrame) -> tuple[pd.Series, tuple[str, ...]]:
    """Rebuild the equity sector map and the crypto list from saved holdings.

    The sector map comes from `Equity Equal Weight`, the one fund that holds
    every equity ticker at every rebalance, and the crypto list from every row
    the holdings table files under the `Crypto` asset class. Both are validated
    before they are used: an incomplete map would silently reclassify real
    exposure, which is the failure this whole module exists to prevent.
    """
    required = {"fund_name", "ticker", "sector_or_asset_class"}
    missing = sorted(required - set(holdings.columns))
    if missing:
        raise ValueError(f"current_fund_holdings.csv is missing column(s): {missing}")

    equity_rows = holdings[holdings["fund_name"] == EQUITY_MAP_FUND]
    if equity_rows.empty:
        raise ValueError(
            f"current_fund_holdings.csv holds no '{EQUITY_MAP_FUND}' rows, so the equity "
            "sector map cannot be reconstructed"
        )
    sector_map = equity_rows.set_index("ticker")["sector_or_asset_class"]
    sector_map = link.validate_sector_map(sector_map)

    crypto = tuple(sorted(
        holdings.loc[holdings["sector_or_asset_class"] == link.CRYPTO_CATEGORY, "ticker"]
        .unique()
    ))
    if not crypto:
        raise ValueError(
            f"current_fund_holdings.csv lists no '{link.CRYPTO_CATEGORY}' tickers, so the "
            "crypto universe cannot be reconstructed"
        )
    overlap = sorted(set(crypto) & set(sector_map.index))
    if overlap:
        raise ValueError(f"ticker(s) appear as both equity and crypto: {overlap}")
    return sector_map, crypto


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_artifacts(root: pathlib.Path = ROOT) -> SentimentLinkArtifacts:
    """Build all seven frames in memory, then validate them as a set."""
    _require_inputs(root)
    weights_path, returns_path, index_path, holdings_path = _input_paths(root)

    weights = pd.read_csv(weights_path, parse_dates=["rebalance_date"])
    returns = pd.read_csv(returns_path, parse_dates=["date"])
    sector_index = pd.read_csv(index_path, parse_dates=["date"])
    holdings = pd.read_csv(holdings_path)

    sector_map, crypto = load_universe(holdings)
    signal = fusion.prepare_signal_frame(sector_index)

    links = link.sentiment_link_table(weights, sector_map, crypto_tickers=crypto)
    exposure_history = link.fund_exposure_history(
        weights, sector_map, crypto_tickers=crypto)
    latest_exposure = link.latest_fund_exposure(
        weights, sector_map, crypto_tickers=crypto, signal_wide=signal)
    mood_states = link.market_mood_states(sector_index)
    mood_alignment = link.align_returns_to_mood(returns, mood_states)
    mood_summary = link.summarise_mood_periods(mood_alignment)
    mood_contrast = link.mood_period_contrast_table(mood_alignment)

    artifacts = SentimentLinkArtifacts(
        links=links,
        exposure_history=exposure_history,
        latest_exposure=latest_exposure,
        mood_states=mood_states,
        mood_alignment=mood_alignment,
        mood_summary=mood_summary,
        mood_contrast=mood_contrast,
    )
    validate_artifacts(artifacts, returns=returns)
    return artifacts


def validate_artifacts(
    artifacts: SentimentLinkArtifacts, *, returns: pd.DataFrame | None = None
) -> None:
    """Every shape, key and cross-table reconciliation, before anything is written."""
    for path, frame in artifacts.as_mapping().items():
        expected = EXPECTED_SHAPES[path.name]
        if frame.shape != expected:
            raise ValueError(
                f"{path.name} has shape {frame.shape}, expected {expected}"
            )

    _check_keys(artifacts)
    _check_exposure(artifacts)
    _check_mood(artifacts, returns)
    _check_contrast(artifacts)


def _check_keys(artifacts: SentimentLinkArtifacts) -> None:
    funds = set(artifacts.links["fund_name"])
    if len(funds) != link.EXPECTED_FUNDS:
        raise ValueError(f"the link table names {len(funds)} funds, expected 13")
    for name, frame, keys in (
        ("sentiment_fund_links.csv", artifacts.links, ["fund_name"]),
        ("sentiment_fund_exposure_history.csv", artifacts.exposure_history,
         ["fund_name", "rebalance_date", "category"]),
        ("sentiment_latest_fund_exposure.csv", artifacts.latest_exposure,
         ["fund_name", "as_of_date", "category"]),
        ("sentiment_market_mood_states.csv", artifacts.mood_states, ["date"]),
        ("sentiment_fund_mood_alignment.csv", artifacts.mood_alignment,
         ["fund_name", "date"]),
        ("sentiment_mood_period_summary.csv", artifacts.mood_summary,
         ["fund_name", "mood_state"]),
        ("sentiment_mood_period_contrast.csv", artifacts.mood_contrast, ["fund_name"]),
    ):
        if frame.duplicated(keys).any():
            raise ValueError(f"{name} repeats its primary key {keys}")
    for name, frame in (
        ("sentiment_fund_exposure_history.csv", artifacts.exposure_history),
        ("sentiment_latest_fund_exposure.csv", artifacts.latest_exposure),
        ("sentiment_fund_mood_alignment.csv", artifacts.mood_alignment),
        ("sentiment_mood_period_summary.csv", artifacts.mood_summary),
        ("sentiment_mood_period_contrast.csv", artifacts.mood_contrast),
    ):
        named = set(frame["fund_name"])
        if named != funds:
            raise ValueError(
                f"{name} covers {len(named)} fund(s), not the same 13 as the link table"
            )


def _check_exposure(artifacts: SentimentLinkArtifacts) -> None:
    history = artifacts.exposure_history
    # Per FUND, not overall: crypto funds rebalance on their own 7-day calendar,
    # so the union of dates across the shelf is larger than any one fund's 36.
    per_fund = history.groupby("fund_name")["rebalance_date"].nunique()
    off = per_fund[per_fund != EXPECTED_REBALANCES]
    if len(off):
        raise ValueError(
            f"{off.index[0]} covers {int(off.iloc[0])} rebalances, expected "
            f"{EXPECTED_REBALANCES}"
        )
    totals = history.groupby(["fund_name", "rebalance_date"])["weight"].sum()
    off = totals[(totals - 1.0).abs() > link.WEIGHT_SUM_TOLERANCE]
    if len(off):
        fund, date = off.index[0]
        raise ValueError(
            f"{fund} exposure at {pd.Timestamp(date).date()} sums to {off.iloc[0]!r}, not 1"
        )
    per_fund = artifacts.latest_exposure.groupby("fund_name").size()
    if not (per_fund == link.EXPECTED_CATEGORIES).all():
        raise ValueError("a fund does not carry all 11 exposure categories")
    crypto_rows = artifacts.latest_exposure[
        artifacts.latest_exposure["category"] == link.CRYPTO_CATEGORY
    ]
    if crypto_rows[["sector_signal", "sector_rank"]].notna().to_numpy().any():
        raise ValueError("a Crypto exposure row carries a sector signal or rank")


def _check_mood(artifacts: SentimentLinkArtifacts, returns: pd.DataFrame | None) -> None:
    mood = artifacts.mood_states
    scored = mood[mood["mood_20d"].notna()]
    warmup = int(scored["is_warmup"].sum())
    if warmup != link.MOOD_WARMUP_OBSERVATIONS:
        raise ValueError(
            f"{warmup} warm-up mood date(s), expected {link.MOOD_WARMUP_OBSERVATIONS}"
        )
    link.validate_mood_table(mood)          # rebuilds the strictly-prior thresholds

    aligned = artifacts.mood_alignment
    if aligned["mood_state"].isna().any():
        raise ValueError("an aligned row carries no mood state")
    dated = aligned[aligned["mood_source_date"].notna()]
    if (dated["mood_source_date"] > dated["date"]).any():
        raise ValueError("an aligned row reads a mood dated after its own return date")
    equity = dated[dated["asset_family"].isin(link.EQUITY_CALENDAR_FAMILIES)]
    if (equity["mood_source_date"] != equity["date"]).any():
        raise ValueError("an equity-calendar row does not read its own trading date")
    crypto = dated[dated["asset_family"] == link.CRYPTO_FAMILY]
    if (crypto["mood_source_date"] >= crypto["date"]).any():
        raise ValueError("a crypto row reads a same-date or later mood observation")

    if returns is not None:
        if len(aligned) != len(returns):
            raise ValueError(
                f"the alignment holds {len(aligned)} rows against {len(returns)} saved "
                "fund-return rows"
            )
        keys = ["fund_name", "date"]
        left = aligned.set_index(keys)["daily_return"].sort_index()
        right = returns.set_index(keys)["daily_return"].sort_index()
        if not left.index.equals(right.index):
            raise ValueError("the alignment changed the set of (fund, date) rows")
        if not (left.to_numpy() == right.to_numpy()).all():
            raise ValueError("the alignment altered a saved daily return")

    counted = artifacts.mood_summary.groupby("fund_name")["n_days"].sum().sort_index()
    observed = aligned.groupby("fund_name").size().sort_index()
    if not counted.equals(observed):
        raise ValueError("summary day counts do not reconcile to the aligned rows")


def _check_contrast(artifacts: SentimentLinkArtifacts) -> None:
    contrast = artifacts.mood_contrast
    endpoints = contrast[["bootstrap_ci_low", "bootstrap_ci_high"]]
    if not endpoints.map(pd.notna).to_numpy().all():
        raise ValueError("a bootstrap interval endpoint is missing")
    if (contrast["bootstrap_ci_low"] > contrast["bootstrap_ci_high"]).any():
        raise ValueError("a bootstrap interval is reversed")
    if not (contrast["bootstrap_replications"] == link.BOOTSTRAP_REPLICATIONS).all():
        raise ValueError("a contrast row does not use the declared replication count")
    if not (contrast["random_seed"] == link.BOOTSTRAP_RANDOM_SEED).all():
        raise ValueError("a contrast row does not use the declared seed")
    if not (contrast["analysis_status"] == link.CONTRAST_ANALYSIS_STATUS).all():
        raise ValueError("a contrast row does not carry the declared analysis status")


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def _write_atomically(frame: pd.DataFrame, path: pathlib.Path) -> None:
    """Write through a temporary file in the same directory, then replace.

    A crash or a failed validation therefore leaves the previous file intact
    rather than a half-written one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    os.close(handle)
    temporary_path = pathlib.Path(temporary)
    try:
        frame.to_csv(temporary_path, index=False, date_format=ISO_DATE)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():                             # pragma: no cover
            temporary_path.unlink()


def write_artifacts(
    artifacts: SentimentLinkArtifacts, *, root: pathlib.Path = ROOT
) -> list[pathlib.Path]:
    """Write all seven files, only after the whole set has validated."""
    validate_artifacts(artifacts)
    written = []
    for path, frame in artifacts.as_mapping().items():
        target = root / path.relative_to(ROOT)
        _write_atomically(frame, target)
        written.append(target)
    return written


def build_and_write(root: pathlib.Path = ROOT) -> list[pathlib.Path]:
    """The whole job: build, validate as a set, then write atomically."""
    return write_artifacts(build_artifacts(root), root=root)


__all__ = [
    "CURRENT_HOLDINGS",
    "DATA_DIR",
    "EXPECTED_ALIGNED_ROWS",
    "EXPECTED_MOOD_ROWS",
    "EXPECTED_REBALANCES",
    "EXPECTED_SHAPES",
    "EXPOSURE_HISTORY_PATH",
    "FUND_RETURNS",
    "FUND_WEIGHTS",
    "ISO_DATE",
    "LATEST_EXPOSURE_PATH",
    "LINKS_PATH",
    "MOOD_ALIGNMENT_PATH",
    "MOOD_CONTRAST_PATH",
    "MOOD_STATES_PATH",
    "MOOD_SUMMARY_PATH",
    "REQUIRED_INPUTS",
    "ROOT",
    "SECTOR_INDEX",
    "TABLES_DIR",
    "SentimentLinkArtifacts",
    "build_and_write",
    "build_artifacts",
    "load_universe",
    "validate_artifacts",
    "write_artifacts",
]
