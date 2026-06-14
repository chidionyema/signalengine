from __future__ import annotations

import datetime

import duckdb
import polars as pl

from signal_engine.config import get_settings


def write_ohlcv(df: pl.DataFrame, symbol: str, asset_class: str) -> None:
    """Write OHLCV data to partitioned Parquet store. Idempotent."""
    settings = get_settings()
    store_path = settings.store_path

    # Expected schema check
    expected_cols = {
        "symbol",
        "timestamp_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "source",
        "as_of",
    }
    actual_cols = set(df.columns)
    if not expected_cols.issubset(actual_cols):
        missing = expected_cols - actual_cols
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    # Store partitioned Parquet
    symbol_safe = symbol.replace("/", "-")
    partition_dir = store_path / "ohlcv" / f"asset_class={asset_class}" / f"symbol={symbol_safe}"
    partition_dir.mkdir(parents=True, exist_ok=True)

    # For idempotency, write the entire frame. In production, we'd upsert.
    file_path = partition_dir / "data.parquet"

    # Sort and deduplicate before writing
    df = df.sort("timestamp_utc").unique(subset=["timestamp_utc"], keep="last")
    df.write_parquet(file_path)


def read_ohlcv(
    symbol: str,
    start: datetime.datetime | None = None,
    end: datetime.datetime | None = None,
    as_of: datetime.datetime | None = None,
) -> pl.DataFrame:
    """
    Read OHLCV data for a given symbol.
    The `as_of` parameter strictly enforces no-lookahead by filtering rows.
    """
    settings = get_settings()
    store_path = settings.store_path
    symbol_safe = symbol.replace("/", "-")

    glob_path = store_path / "ohlcv" / "asset_class=*" / f"symbol={symbol_safe}" / "*.parquet"

    # Use DuckDB to read and filter the parquet files.
    # hive_partitioning=false is REQUIRED: the directory is sanitised (BTC/USDT ->
    # symbol=BTC-USDT) for filesystem safety, but the canonical symbol lives in the
    # file's `symbol` column. With Hive inference on, DuckDB would override that
    # column with the sanitised directory value ("BTC-USDT"), leaking a second
    # spelling of the symbol into the engine. Reading the file column keeps one
    # canonical symbol ("BTC/USDT") everywhere.
    query = (
        "SELECT symbol, timestamp_utc, open, high, low, close, volume, source, as_of "
        f"FROM read_parquet('{glob_path}', hive_partitioning=false)"
    )
    conditions = []

    if start:
        conditions.append(f"timestamp_utc >= '{start.isoformat()}'")
    if end:
        conditions.append(f"timestamp_utc <= '{end.isoformat()}'")
    if as_of:
        # P0 Rule: No lookahead. Filter by as_of (which for daily crypto is
        # bar close time, same as timestamp_utc)
        conditions.append(f"timestamp_utc <= '{as_of.isoformat()}'")

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY timestamp_utc"

    try:
        with duckdb.connect() as con:
            df = con.execute(query).pl()
    except duckdb.IOException:
        # File/path doesn't exist
        return pl.DataFrame()

    return df
