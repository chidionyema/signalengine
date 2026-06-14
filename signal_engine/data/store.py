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


def read_ohlcv_many(
    symbols: list[str],
    *,
    as_of: datetime.datetime | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Read OHLCV data for many symbols in a single columnar pass.

    This batches the IO: instead of N independent eager reads (one per symbol),
    it scans the whole `ohlcv/` tree once with DuckDB, pushing both the symbol
    set and the `as_of` no-lookahead predicate down into the parquet scan, then
    splits the result by symbol in-memory. At hundreds of symbols this is the
    difference that keeps read latency flat.

    Each returned frame is shaped IDENTICALLY to ``read_ohlcv`` for that symbol
    (same columns/dtypes, sorted by ``timestamp_utc``), so callers can rely on
    ``read_ohlcv_many(syms, as_of=t)[s]`` equalling ``read_ohlcv(s, as_of=t)``.
    Symbols with no rows are omitted from the returned dict.
    """
    if not symbols:
        return {}

    settings = get_settings()
    store_path = settings.store_path

    # Map sanitised symbol -> canonical request spelling. We filter the scan on
    # the file's canonical `symbol` column (hive_partitioning=false, same as
    # read_ohlcv), but dedupe by the canonical value to honour the requested set.
    requested: dict[str, str] = {}
    for sym in symbols:
        requested.setdefault(sym, sym)

    glob_path = store_path / "ohlcv" / "asset_class=*" / "symbol=*" / "*.parquet"

    # Quote canonical symbols for an IN (...) predicate; single-quote escaping
    # mirrors the inline-string approach already used by read_ohlcv.
    quoted = ", ".join("'" + s.replace("'", "''") + "'" for s in requested)
    query = (
        "SELECT symbol, timestamp_utc, open, high, low, close, volume, source, as_of "
        f"FROM read_parquet('{glob_path}', hive_partitioning=false) "
        f"WHERE symbol IN ({quoted})"
    )
    if as_of:
        # P0 Rule: No lookahead — same predicate as read_ohlcv.
        query += f" AND timestamp_utc <= '{as_of.isoformat()}'"
    query += " ORDER BY symbol, timestamp_utc"

    try:
        with duckdb.connect() as con:
            df = con.execute(query).pl()
    except duckdb.IOException:
        # File/path doesn't exist.
        return {}

    if df.is_empty():
        return {}

    # Split the single result frame by symbol. partition_by preserves the
    # per-symbol row order (already sorted by timestamp_utc within each symbol),
    # and each partition carries identical columns/dtypes to read_ohlcv's output.
    out: dict[str, pl.DataFrame] = {}
    for part in df.partition_by("symbol", maintain_order=True):
        sym = part.get_column("symbol")[0]
        out[sym] = part

    return out
