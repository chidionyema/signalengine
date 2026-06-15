"""Data ingestion layer — the ONLY path that writes raw data to DuckDB."""

from __future__ import annotations

from signal_engine.data.ingest.news_ingest import (
    ingest_news_batch,
    ingest_simulated_news,
    ingest_yfinance_news,
    news_since,
    read_unprocessed_news,
)
from signal_engine.data.ingest.worldview_state import (
    MACRO_REGIMES,
    THEME_TAXONOMY,
    WorldviewRow,
    read_latest_worldview,
    read_regime_per_scope,
    read_worldview,
    write_worldview,
    write_worldview_batch,
)

__all__ = [
    # News ingestion
    "ingest_news_batch",
    "ingest_simulated_news",
    "ingest_yfinance_news",
    "news_since",
    "read_unprocessed_news",
    # Worldview state
    "MACRO_REGIMES",
    "THEME_TAXONOMY",
    "WorldviewRow",
    "read_latest_worldview",
    "read_regime_per_scope",
    "read_worldview",
    "write_worldview",
    "write_worldview_batch",
]
