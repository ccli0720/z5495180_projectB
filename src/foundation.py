"""The Part B data foundation: one reproducible call, one object.

`build_data_foundation()` runs Station 1 (src/etl.py) and Station 2
(src/features.py) in the only order that is methodologically valid, and hands
Station 3 a single object instead of ten loose frames. Every later module -
portfolios, sentiment, fusion - reads from here, so the cleaning window, the
calendar rules, and the headline alignment cannot drift apart between them.

Order enforced here:
  1. load + clean each dataset, restricted to 2020-01-01 .. 2023-12-31;
  2. compute returns within ticker, per asset class, on its OWN calendar;
  3. only then left-align crypto returns onto the equity return calendar;
  4. align headlines to the equity PRICE calendar (not the return calendar).

Nothing in this module scores sentiment or forms portfolio weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src import etl, features

EQUITY = "equity"
CRYPTO = "crypto"


@dataclass(frozen=True)
class DataFoundation:
    """Clean panels, returns, and the aligned headline panel for Station 3.

    Attributes
    ----------
    equity_prices, crypto_prices
        Clean long price panels. Crypto keeps its full 7-day calendar.
    equity_returns, crypto_returns
        Long [ticker, date, return], computed within ticker before any merge.
    equity_returns_wide
        date x ticker on the equity RETURN calendar.
    crypto_returns_wide
        date x ticker on the full 7-day crypto calendar - the crypto-only
        fund's input, kept separate from the combined panel on purpose.
    combined_returns
        date x ticker on the equity return calendar, crypto left-aligned.
    asset_class
        Column -> "equity" | "crypto", so the two calendars (and their 252 vs
        365 annualisation factors) stay distinguishable downstream.
    equity_trading_calendar
        Observed equity PRICE dates; the target calendar for headlines.
    sector_map
        ticker -> sector for the 50 equities.
    headline_panel
        One row per cleaned headline with raw `title`, `date` (calendar day),
        `date_published_utc` (original timestamp), and `trading_date`.
    reports
        Per-dataset integrity findings plus the headline alignment report.
    """

    equity_prices: pd.DataFrame
    crypto_prices: pd.DataFrame
    equity_returns: pd.DataFrame
    crypto_returns: pd.DataFrame
    equity_returns_wide: pd.DataFrame
    crypto_returns_wide: pd.DataFrame
    combined_returns: pd.DataFrame
    asset_class: dict[str, str]
    equity_trading_calendar: pd.DatetimeIndex
    sector_map: pd.Series
    headline_panel: pd.DataFrame
    reports: dict[str, dict] = field(default_factory=dict)

    @property
    def equity_tickers(self) -> list[str]:
        return [c for c, cls in self.asset_class.items() if cls == EQUITY]

    @property
    def crypto_tickers(self) -> list[str]:
        return [c for c, cls in self.asset_class.items() if cls == CRYPTO]

    def annualisation_factor(self, asset_class: str) -> int:
        """252 for equities, 365 for crypto - never guess this at the call site."""
        if asset_class == EQUITY:
            return features.EQUITY_ANN_FACTOR
        if asset_class == CRYPTO:
            return features.CRYPTO_ANN_FACTOR
        raise ValueError(f"unknown asset class: {asset_class!r}")


def build_data_foundation() -> DataFoundation:
    """Load, clean, and assemble the whole Part B data foundation."""
    equity_prices, equity_report = etl.load_clean_equities()
    crypto_prices, crypto_report = etl.load_clean_crypto()
    headlines, news_report = etl.load_clean_headlines()

    # Step 2: returns within ticker, each on its own calendar. Must precede
    # any calendar combination.
    equity_returns = features.daily_returns(equity_prices, price_col="adjClose")
    crypto_returns = features.daily_returns(crypto_prices, price_col="adjClose")
    equity_returns_wide = features.to_wide(equity_returns)
    crypto_returns_wide = features.to_wide(crypto_returns)

    # Step 3: only now align the two calendars.
    combined_returns = features.build_combined_panel(equity_returns, crypto_returns)

    # The combined panel must sit on the equity RETURN calendar - one date
    # shorter than the equity price calendar, because the first return needs
    # two prices. Verified, not assumed.
    equity_return_calendar = pd.DatetimeIndex(equity_returns["date"].unique()).sort_values()
    if not equity_return_calendar.equals(pd.DatetimeIndex(combined_returns.index)):
        raise AssertionError(
            "combined_returns is not on the equity return calendar - crypto dates "
            "have leaked into the panel"
        )

    asset_class = {t: EQUITY for t in equity_returns_wide.columns}
    asset_class.update({t: CRYPTO for t in crypto_returns_wide.columns})
    overlap = set(equity_returns_wide.columns) & set(crypto_returns_wide.columns)
    if overlap:
        raise AssertionError(f"ticker(s) claimed by both asset classes: {sorted(overlap)}")

    # Step 4: headlines align to the equity PRICE calendar, so a headline
    # published before the first return date still has a valid target.
    equity_trading_calendar = features.trading_calendar(equity_prices)
    headline_panel, alignment_report = features.assemble_headline_panel(
        headlines, equity_trading_calendar
    )

    return DataFoundation(
        equity_prices=equity_prices,
        crypto_prices=crypto_prices,
        equity_returns=equity_returns,
        crypto_returns=crypto_returns,
        equity_returns_wide=equity_returns_wide,
        crypto_returns_wide=crypto_returns_wide,
        combined_returns=combined_returns,
        asset_class=asset_class,
        equity_trading_calendar=equity_trading_calendar,
        sector_map=etl.sector_map(equity_prices),
        headline_panel=headline_panel,
        reports={
            "equity_prices": equity_report,
            "crypto_prices": crypto_report,
            "news_headlines": news_report,
            "headline_alignment": alignment_report,
        },
    )


__all__ = ["CRYPTO", "EQUITY", "DataFoundation", "build_data_foundation"]
