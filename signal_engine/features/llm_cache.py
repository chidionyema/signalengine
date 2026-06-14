"""LLM feature cache reader (C10, spec Part 7 + Part 15).

Reads cached LLM-derived features (e.g. news sentiment) from the DuckDB cache. NO LLM import
here — T-BND keeps the numeric core deterministic. If the cache is empty (first run, spend
cap exceeded, or no API key), `calculate_llm_sentiment` returns the input frame unchanged —
graceful absence, not a crash.

Trailing-only: only cache rows with `timestamp_utc <= as_of` are visible.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import duckdb
import polars as pl

from signal_engine.config import get_settings


def _cache_path() -> Path:
    s = get_settings()
    return s.repo_root / s.llm.cache_path


def utc_day(when: datetime.datetime | None = None) -> str:
    """Return the UTC calendar day (``YYYY-MM-DD``) used to bucket daily spend.

    Spend is capped per UTC day so the budget is stable regardless of the host's local
    timezone. ``when`` defaults to the current UTC instant.
    """
    moment = when or datetime.datetime.now(datetime.UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.UTC)
    return moment.astimezone(datetime.UTC).date().isoformat()


def spend_today(day: str, cache_path: Path | None = None) -> float:
    """Return the running estimated USD spend recorded for the given UTC ``day``.

    Reads the sidecar ``llm_spend`` table (keyed by ``day VARCHAR``). Returns ``0.0`` when
    the cache file or the table does not yet exist.
    """
    path = cache_path or _cache_path()
    if not path.exists():
        return 0.0
    with duckdb.connect(str(path), read_only=True) as con:
        try:
            row = con.execute(
                "SELECT COALESCE(SUM(usd), 0.0) FROM llm_spend WHERE day = ?",
                [day],
            ).fetchone()
            return float(row[0]) if row else 0.0
        except duckdb.CatalogException:
            return 0.0


def record_spend(usd: float, *, day: str, cache_path: Path | None = None) -> None:
    """Append an estimated USD spend row for the given UTC ``day`` to the sidecar table.

    The ``llm_spend`` table is created on demand; appending (rather than upserting) keeps the
    writer lock-free and lets ``spend_today`` sum incremental charges across a run.
    """
    path = cache_path or _cache_path()
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS llm_spend (day VARCHAR, usd DOUBLE)")
        con.execute("INSERT INTO llm_spend VALUES (?, ?)", [day, float(usd)])


def _read_cache(
    cache_path: Path, as_of: datetime.datetime, feature_name: str
) -> pl.DataFrame:
    if not cache_path.exists():
        return pl.DataFrame()
    with duckdb.connect(str(cache_path), read_only=True) as con:
        try:
            return con.execute(
                """
                SELECT symbol, timestamp_utc, value, confidence
                FROM llm_features
                WHERE as_of <= ? AND feature_name = ?
                """,
                [as_of, feature_name],
            ).pl()
        except duckdb.CatalogException:
            return pl.DataFrame()


def calculate_llm_sentiment(df: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
    """Join the cached `llm_sentiment` value onto the input frame.

    No LLM import, no network. If the cache is empty, returns `df` unchanged. Otherwise
    joins on (symbol, timestamp_utc) and adds `llm_sentiment` and `llm_sentiment_confidence`
    columns. Trailing-only: only rows with `as_of <= as_of` are visible.
    """
    cached = _read_cache(_cache_path(), as_of=as_of, feature_name="llm_sentiment")
    if cached.is_empty():
        return df
    cached = cached.rename(
        {"value": "llm_sentiment", "confidence": "llm_sentiment_confidence"}
    )
    return df.join(cached, on=["symbol", "timestamp_utc"], how="left")
