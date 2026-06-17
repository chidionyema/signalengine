"""Macro/fundamental indicator data ingestion (yfinance).

Fetches key macro indicators that are table-stakes for any multi-asset trading book:
  - ^VIX    — CBOE Volatility Index (fear gauge, regime indicator)
  - DX-Y.NYB — US Dollar Index (DXY, risk-on/off anchor)
  - ^TNX    — 10-Year Treasury Yield (rate environment)
  - ^GSPC   — S&P 500 (equity benchmark, cross-asset correlation)

These are ingested into the local OHLCV store under asset_class="macro_indicators" so the
worldview builder can reference them for regime detection, the dashboard can display them,
and strategies can condition on macro context.

Design:
  - Idempotent: re-running appends only new bars (upsert by symbol/timestamp).
  - Uses the same ingest_yfinance_ohlcv core as equities/forex/commodities.
  - Network calls are permitted here (data/ingest/ is excluded from T-BND).

Usage:
  from signal_engine.data.ingest.yfinance_indicators import ingest_macro_indicators
  ingest_macro_indicators()  # fetches all indicators
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Canonical macro indicators — the minimal set needed for regime awareness.
_MACRO_INDICATORS: dict[str, str] = {
    "^VIX": "CBOE Volatility Index — fear gauge, spikes signal risk-off",
    "DX-Y.NYB": "US Dollar Index — strong dollar = risk-off, weak = risk-on",
    "^TNX": "10-Year Treasury Yield — rising = hawkish/tightening, falling = dovish",
    "^GSPC": "S&P 500 — equity benchmark for cross-asset correlation",
    "GC=F": "Gold Futures — safe haven, inverse to real yields",
    "CL=F": "Crude Oil Futures — inflation/geopolitics proxy",
}


def ingest_macro_indicators(
    start_date: str = "2020-01-01",
    bar: str = "1d",
    symbols: list[str] | None = None,
) -> dict[str, bool]:
    """Fetch all macro indicators and store them under asset_class="macro_indicators".

    Args:
        start_date: Earliest date to fetch (YYYY-MM-DD).
        bar: Bar granularity ("1d", "1wk", "1mo").
        symbols: Specific symbols to fetch (defaults to all _MACRO_INDICATORS).

    Returns:
        {symbol: True if successful, False if failed} for each symbol.
    """
    from signal_engine.data.ingest.yfinance_equities import ingest_yfinance_ohlcv

    target_symbols = symbols or list(_MACRO_INDICATORS.keys())
    results: dict[str, bool] = {}

    for sym in target_symbols:
        description = _MACRO_INDICATORS.get(sym, "Unknown")
        try:
            ingest_yfinance_ohlcv(
                sym,
                start_date=start_date,
                bar=bar,
                asset_class="macro_indicators",
            )
            results[sym] = True
            logger.info("Ingested macro indicator: %s (%s)", sym, description)
        except Exception as exc:
            results[sym] = False
            logger.warning(
                "Failed to ingest macro indicator %s (%s): %s",
                sym, description, exc,
            )

    return results


def get_indicator_description(symbol: str) -> str:
    """Return the human-readable description for a macro indicator symbol."""
    return _MACRO_INDICATORS.get(symbol, "Unknown indicator")


if __name__ == "__main__":
    results = ingest_macro_indicators()
    for sym, ok in results.items():
        status = "✅" if ok else "❌"
        print(f"{status} {sym}: {get_indicator_description(sym)}")
