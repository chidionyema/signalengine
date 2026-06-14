"""Yahoo Finance equities OHLCV ingest (spec Part 3, M6).

Mirrors the `ccxt_crypto` adapter's contract exactly: same 9-column schema, same `as_of`
rule (bar is only knowable after it closes — `as_of = timestamp_utc + bar_duration`), same
store interface (`write_ohlcv(df, symbol, "us_equities")`). Lives under `data/ingest/`, so
network calls are permitted (T-BND numeric-core list excludes this directory).
"""

from __future__ import annotations

import datetime

import polars as pl
import yfinance as yf

from signal_engine.data.store import write_ohlcv


def ingest_yfinance_ohlcv(
    symbol: str,
    start_date: str = "2015-01-01",
    bar: str = "1d",
    asset_class: str = "us_equities",
) -> None:
    """Idempotent Yahoo Finance OHLCV fetch → local store, schema-identical to crypto.

    `asset_class` selects the store partition. Yahoo Finance serves equities, FX
    (e.g. ``EURUSD=X``) and futures (e.g. ``GC=F``) through the identical `.history()`
    contract, so forex/commodities ingest is this same path with a different partition —
    see the thin wrappers in `yfinance_macro`.
    """
    ticker = yf.Ticker(symbol)
    df_yf = ticker.history(start=start_date, interval=bar, auto_adjust=False)
    if df_yf is None or df_yf.empty:
        return

    # yfinance returns a pandas DataFrame indexed by tz-aware DatetimeIndex.
    # Reset to get a `Date` column, then strip the timezone for polars compatibility.
    df_yf = df_yf.reset_index()
    ts_col = "Date" if "Date" in df_yf.columns else df_yf.columns[0]
    df_yf = df_yf.rename(
        columns={
            ts_col: "timestamp_utc",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    # Guard for both yfinance versions: tz_localize(None) raises on a tz-naive Series
    # (CI fixture case) and is required on a tz-aware one (real yfinance case).
    if df_yf["timestamp_utc"].dt.tz is not None:
        df_yf["timestamp_utc"] = df_yf["timestamp_utc"].dt.tz_localize(None)

    # `as_of` is the bar's close time — the moment the value is actually knowable.
    duration = datetime.timedelta(days=1) if bar == "1d" else datetime.timedelta(days=1)

    df = pl.from_pandas(
        df_yf[["timestamp_utc", "open", "high", "low", "close", "volume"]]
    )
    df = df.with_columns(
        symbol=pl.lit(symbol),
        source=pl.lit("yfinance"),
        as_of=pl.col("timestamp_utc") + duration,
    )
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

    write_ohlcv(df, symbol, asset_class)
