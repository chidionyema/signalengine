from __future__ import annotations

import datetime
import time

import polars as pl

from signal_engine.data.store import write_ohlcv


def ingest_binance_ohlcv(
    symbol: str,
    timeframe: str = "1d",
    start_date: str = "2021-01-01T00:00:00Z",
) -> None:
    """Idempotent Binance OHLCV fetch via CCXT.

    Fetches all available bars since `start_date` and writes to the Parquet store.
    """
    import ccxt  # deferred: ~1s import, not needed for read-only data loading
    exchange = ccxt.binance({"enableRateLimit": True})
    since = exchange.parse8601(start_date)
    limit = 1000  # Binance maximum per request
    all_ohlcv = []

    while True:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        except Exception:
            # Simple retry loop could go here. For M1, we raise.
            raise

        if not ohlcv:
            break

        all_ohlcv.extend(ohlcv)

        if len(ohlcv) < limit:
            break

        # Move `since` forward to the last timestamp + 1 ms
        since = ohlcv[-1][0] + 1

        # Respect rate limits
        time.sleep(exchange.rateLimit / 1000)

    if not all_ohlcv:
        return

    # Create Polars DataFrame
    df = pl.DataFrame(
        all_ohlcv,
        schema=["timestamp_ms", "open", "high", "low", "close", "volume"],
        orient="row",
    )

    # CCXT timestamp is bar open time.
    # Convert to UTC datetime.
    df = df.with_columns(pl.col("timestamp_ms").cast(pl.Datetime("ms")).alias("timestamp_utc"))

    # Determine bar duration for `as_of` calculation: `as_of` = bar close time =
    # bar open + one timeframe. CCXT timestamps are bar OPEN times, so a 1h bar
    # opened at 12:00 only becomes known at 13:00. Hardcoding 1 day here (the old
    # behaviour) mislabels intraday bars' availability; map the timeframe to its
    # real duration instead.
    _TF_DURATION = {
        "1m": datetime.timedelta(minutes=1),
        "5m": datetime.timedelta(minutes=5),
        "15m": datetime.timedelta(minutes=15),
        "30m": datetime.timedelta(minutes=30),
        "1h": datetime.timedelta(hours=1),
        "4h": datetime.timedelta(hours=4),
        "1d": datetime.timedelta(days=1),
    }
    duration = _TF_DURATION.get(timeframe, datetime.timedelta(days=1))

    df = df.with_columns(
        symbol=pl.lit(symbol),
        source=pl.lit("binance"),
        as_of=pl.col("timestamp_utc") + duration,
    )

    # Select and order required columns
    df = df.select(
        [
            "symbol",
            "timestamp_utc",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "source",
            "as_of",
        ]
    )

    # Write to idempotent Parquet store
    write_ohlcv(df, symbol, "crypto")
