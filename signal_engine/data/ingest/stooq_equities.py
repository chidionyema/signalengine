"""Stooq equities OHLCV ingest (spec Part 3, M6 — offline/no-quota fallback).

No API key, no library — Stooq serves daily US-equity bars as a public CSV. Same 9-column
schema, same `as_of` rule, same store partition as the other ingest adapters. On any
network/parse failure the function returns silently: the offline fallback story is "no
crash, no half-written data, downstream stays empty". Lives under `data/ingest/`, so
network calls are permitted.
"""

from __future__ import annotations

import csv
import datetime
import io
import urllib.error
import urllib.request

import polars as pl

from signal_engine.data.store import write_ohlcv


def ingest_stooq_ohlcv(
    symbol: str,
    start_date: str = "2015-01-01",
) -> None:
    """Idempotent Stooq OHLCV fetch (no key) → local store."""
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 (public, no key)
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        # Offline/no-quota fallback: do not write anything; downstream stays empty.
        return

    reader = csv.DictReader(io.StringIO(raw))
    rows: list[dict[str, object]] = []
    for r in reader:
        date_str = r.get("Date")
        if not date_str:
            continue
        try:
            rows.append(
                {
                    "timestamp_utc": datetime.datetime.strptime(date_str, "%Y-%m-%d"),
                    "open": float(r["Open"]),
                    "high": float(r["High"]),
                    "low": float(r["Low"]),
                    "close": float(r["Close"]),
                    "volume": float(r.get("Volume") or 0.0),
                }
            )
        except (KeyError, ValueError):
            # Malformed row → skip; do not abort the whole pull.
            continue

    if not rows:
        return

    # Stooq returns the full history; trim to start_date.
    start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d")
    rows = [r for r in rows if r["timestamp_utc"] >= start_dt]
    if not rows:
        return

    df = pl.DataFrame(
        rows,
        schema={
            "timestamp_utc": pl.Datetime,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
        },
    )
    df = df.with_columns(
        symbol=pl.lit(symbol),
        source=pl.lit("stooq"),
        as_of=pl.col("timestamp_utc") + datetime.timedelta(days=1),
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

    write_ohlcv(df, symbol, "us_equities")
