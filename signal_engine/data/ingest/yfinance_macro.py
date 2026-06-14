"""Yahoo Finance forex + commodities OHLCV ingest (spec Part 3, scale-out).

Yahoo Finance serves FX pairs (``EURUSD=X``) and futures (``GC=F``, ``CL=F``) through the
exact same ``.history()`` contract as equities, so these are thin wrappers over the
generalised core in `yfinance_equities.ingest_yfinance_ohlcv`. The only differences are the
store partition (`asset_class`) and a longer default `start_date` is unnecessary — the
equities default is fine. Symbols are passed through verbatim (the store round-trips both
``=`` and ``/`` safely), so config can hold raw Yahoo tickers.

Lives under `data/ingest/`, so network calls are permitted (T-BND numeric-core list
excludes this directory).
"""

from __future__ import annotations

from signal_engine.data.ingest.yfinance_equities import ingest_yfinance_ohlcv


def ingest_yfinance_forex(
    symbol: str,
    start_date: str = "2015-01-01",
    bar: str = "1d",
) -> None:
    """Idempotent Yahoo Finance FX OHLCV fetch → local store under the `forex` partition."""
    ingest_yfinance_ohlcv(symbol, start_date=start_date, bar=bar, asset_class="forex")


def ingest_yfinance_commodities(
    symbol: str,
    start_date: str = "2015-01-01",
    bar: str = "1d",
) -> None:
    """Idempotent Yahoo Finance futures OHLCV fetch → store under the `commodities` partition."""
    ingest_yfinance_ohlcv(symbol, start_date=start_date, bar=bar, asset_class="commodities")
