"""Data ingestion layer — the ONLY path that writes raw data to DuckDB.

Subpackage imports are LAZY to avoid importing yfinance (2.4s) at startup.
Always import from the module directly:
    from signal_engine.data.ingest.news_ingest import ingest_news_batch
    from signal_engine.data.ingest.worldview_state import read_worldview

Using `from signal_engine.data.ingest import ingest_news_batch` also works but
goes through the lazy __getattr__ dispatcher.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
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


def __getattr__(name: str):
    # Lazy loading — avoids importing yfinance (~2.4s) at startup
    if name in (
        "ingest_news_batch",
        "ingest_simulated_news",
        "ingest_yfinance_news",
        "news_since",
        "read_unprocessed_news",
    ):
        from signal_engine.data.ingest import news_ingest

        val = getattr(news_ingest, name)
        globals()[name] = val
        return val

    if name in (
        "MACRO_REGIMES",
        "THEME_TAXONOMY",
        "WorldviewRow",
        "read_latest_worldview",
        "read_regime_per_scope",
        "read_worldview",
        "write_worldview",
        "write_worldview_batch",
    ):
        from signal_engine.data.ingest import worldview_state

        val = getattr(worldview_state, name)
        globals()[name] = val
        return val

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
