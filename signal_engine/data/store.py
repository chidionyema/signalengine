from __future__ import annotations

import datetime
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from signal_engine.config import get_settings

# The engine convention is naive-UTC timestamps everywhere (see store contract).
# These columns must never carry a timezone: a tz-aware column round-trips through
# DuckDB tagged with the session zone (e.g. Europe/London), which then refuses to
# compare against the naive literals the scheduler builds — silently breaking the
# forward loop. Normalising at the store boundary keeps the invariant regardless
# of how a given parquet was written.
_TIMESTAMP_COLS = ("timestamp_utc", "as_of")


def _normalise_naive_utc(df: pl.DataFrame) -> pl.DataFrame:
    """Coerce timestamp columns to naive-UTC, converting any tz-aware column first."""
    if df.is_empty():
        return df
    exprs = []
    for col in _TIMESTAMP_COLS:
        if col not in df.columns:
            continue
        dtype = df.schema[col]
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
            # Convert the instant to UTC, then drop the tz tag -> naive-UTC.
            exprs.append(
                pl.col(col).dt.convert_time_zone("UTC").dt.replace_time_zone(None).alias(col)
            )
    return df.with_columns(exprs) if exprs else df


def write_ohlcv(
    df: pl.DataFrame,
    symbol: str,
    asset_class: str,
    timeframe: str | None = None,
) -> None:
    """Write OHLCV data to partitioned Parquet store. Idempotent."""
    settings = get_settings()
    store_path = settings.store_path
    if timeframe is None:
        timeframe = settings.live_feed.timeframe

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
    partition_dir = (
        store_path
        / "ohlcv"
        / f"asset_class={asset_class}"
        / f"symbol={symbol_safe}"
        / f"timeframe={timeframe}"
    )
    partition_dir.mkdir(parents=True, exist_ok=True)

    # For idempotency, write the entire frame. In production, we'd upsert.
    file_path = partition_dir / "data.parquet"

    # Sort and deduplicate before writing.
    # NOTE: this writes directly to the target path (not atomic). This function is
    # intended for offline use (backfill, migration, tests). The live hot path uses
    # `_merge_write` in live_feed.py which IS atomic (tempfile + os.replace).
    df = _normalise_naive_utc(df)
    df = df.sort("timestamp_utc").unique(subset=["timestamp_utc"], keep="last")
    df.write_parquet(file_path)


def read_ohlcv(
    symbol: str,
    start: datetime.datetime | None = None,
    end: datetime.datetime | None = None,
    as_of: datetime.datetime | None = None,
    timeframe: str | None = None,
) -> pl.DataFrame:
    """
    Read OHLCV data for a given symbol.
    The `as_of` parameter strictly enforces no-lookahead by filtering rows.
    """
    settings = get_settings()
    store_path = settings.store_path
    timeframe_val = timeframe if timeframe is not None else settings.live_feed.timeframe
    symbol_safe = symbol.replace("/", "-")

    glob_path = (
        store_path
        / "ohlcv"
        / "asset_class=*"
        / f"symbol={symbol_safe}"
        / f"timeframe={timeframe_val}"
        / "*.parquet"
    )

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

    return _normalise_naive_utc(df)


def read_ohlcv_many(
    symbols: list[str],
    *,
    timeframe: str | None = None,
    as_of: datetime.datetime | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Read OHLCV data for many symbols in a single columnar pass.

    Accepts an optional pre-opened DuckDB connection (``con``) to eliminate the
    ~46ms connect overhead on every call. When ``con`` is None, opens a fresh
    connection (for non-Runner callers). The connection must be open for the
    lifetime of this call (DuckDB connections are not safe to share across threads
    without locking).

    Each returned frame is shaped IDENTICALLY to ``read_ohlcv`` for that symbol
    (same columns/dtypes, sorted by ``timestamp_utc``), so callers can rely on
    ``read_ohlcv_many(syms, as_of=t)[s]`` equalling ``read_ohlcv(s, as_of=t)``.
    Symbols with no rows are omitted from the returned dict.
    """
    if not symbols:
        return {}

    settings = get_settings()
    store_path = settings.store_path
    timeframe_val = timeframe if timeframe is not None else settings.live_feed.timeframe

    requested: dict[str, str] = {}
    for sym in symbols:
        requested.setdefault(sym, sym)

    glob_path = (
        store_path
        / "ohlcv"
        / "asset_class=*"
        / "symbol=*"
        / f"timeframe={timeframe_val}"
        / "*.parquet"
    )

    quoted = ", ".join("'" + s.replace("'", "''") + "'" for s in requested)
    query = (
        "SELECT symbol, timestamp_utc, open, high, low, close, volume, source, as_of "
        f"FROM read_parquet('{glob_path}', hive_partitioning=false) "
        f"WHERE symbol IN ({quoted})"
    )
    if as_of:
        query += f" AND timestamp_utc <= '{as_of.isoformat()}'"
    query += " ORDER BY symbol, timestamp_utc"

    _close_after = False
    if con is None:
        con = duckdb.connect()
        _close_after = True

    try:
        df = con.execute(query).pl()
    except duckdb.IOException:
        # File/path doesn't exist.
        return {}
    finally:
        if _close_after:
            con.close()

    if df.is_empty():
        return {}

    df = _normalise_naive_utc(df)
    out: dict[str, pl.DataFrame] = {}
    for part in df.partition_by("symbol", maintain_order=True):
        sym = part.get_column("symbol")[0]
        out[sym] = part

    return out


def _infer_timeframe(src: Path, default_tf: str) -> str:
    """Infer a bar timeframe from the median inter-bar interval of a parquet file.

    Falls back to ``default_tf`` when the file is too short to measure or can't
    be read.
    """
    import logging

    try:
        df = pl.read_parquet(str(src))
        if len(df) < 2:
            return default_tf
        ts = df.sort("timestamp_utc")["timestamp_utc"].to_numpy()
        # Unit-independent: np.diff gives timedelta64 in the column's own time
        # unit (polars defaults to microseconds, not nanoseconds). Dividing by a
        # 1-second timedelta yields float seconds regardless of that unit — a
        # hard-coded /1e9 silently misclassifies daily bars as 1m on us-precision
        # frames.
        deltas_sec = np.diff(ts) / np.timedelta64(1, "s")
        med = float(np.median(deltas_sec))
        if med < 120:  # < 2 min
            return "1m"
        elif med < 600:  # < 10 min
            return "5m"
        elif med < 1800:  # < 30 min
            return "15m"
        elif med < 10800:  # < 3h
            return "1h"
        elif med < 21600:  # < 6h
            return "4h"
        return "1d"
    except Exception:
        logging.getLogger(__name__).warning(
            "Could not infer timeframe for %s, using %s", src, default_tf
        )
        return default_tf


def migrate_ohlcv_partitions(store_path: Path) -> int:
    """Migrate pre-timeframe-partitioned data to the timeframe-partitioned layout.

    A legacy file lives at ``symbol={s}/data.parquet`` (no timeframe partition).
    The canonical layout is ``symbol={s}/timeframe={tf}/data.parquet``. This moves
    each legacy file into the partition for ITS OWN inferred timeframe, so a
    symbol that already has live ``timeframe=1h`` bars and a stale daily history
    file ends up with both ``timeframe=1h/`` and ``timeframe=1d/`` rather than
    leaving the daily file orphaned one level up.

    Idempotent and non-destructive: the legacy file is only moved when its
    destination partition does not already exist; on a true collision (same
    inferred timeframe already present) it is left in place and logged for manual
    review, never overwritten. Timeframe is detected from the median inter-bar
    interval, falling back to ``get_settings().live_feed.timeframe``.

    Returns the number of files moved.
    """
    import logging
    import shutil

    logger = logging.getLogger(__name__)
    ohlcv_root = store_path / "ohlcv"
    if not ohlcv_root.exists():
        return 0

    default_tf = get_settings().live_feed.timeframe
    moved = 0

    for ac_dir in ohlcv_root.iterdir():
        if not ac_dir.is_dir() or not ac_dir.name.startswith("asset_class="):
            continue
        for sym_dir in ac_dir.iterdir():
            if not sym_dir.is_dir() or not sym_dir.name.startswith("symbol="):
                continue

            src = sym_dir / "data.parquet"
            if not src.exists():
                continue

            tf = _infer_timeframe(src, default_tf)
            dst_dir = sym_dir / f"timeframe={tf}"
            dst = dst_dir / "data.parquet"

            if dst.exists():
                # A partition for this timeframe already holds data — the legacy
                # file is a duplicate/conflict. Leave it untouched; surfacing it
                # is safer than silently overwriting live bars.
                logger.warning(
                    "Legacy %s conflicts with existing %s — left in place for review",
                    src, dst,
                )
                continue

            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            logger.info("Migrated %s -> %s", src, dst)
            moved += 1

    return moved
