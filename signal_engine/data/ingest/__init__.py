"""Data ingestion layer — the ONLY path that writes raw data to DuckDB."""

from __future__ import annotations

from signal_engine.data.ingest.news_ingest import (
    ingest_news_batch,
    ingest_simulated_news,
    news_since,
    read_unprocessed_news,
)

__all__ = [
    "ingest_news_batch",
    "ingest_simulated_news",
    "news_since",
    "read_unprocessed_news",
]
