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
