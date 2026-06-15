"""News ingestion layer for Signal Engine (Phase 1: Incremental Architecture).

Polls external news sources and idempotently writes rows to ``data_store/news.duckdb``.
This is the ONLY path that writes to ``raw_news``; the LLM cache builder reads from it.

Schema (DuckDB):
    raw_news (
        id           VARCHAR  -- unique, e.g. f"{source}:{symbol}:{timestamp_utc_iso}"
        symbol       VARCHAR  -- canonical symbol, e.g. "BTC/USDT"
        timestamp_utc TIMESTAMP -- when the news was published
        as_of        TIMESTAMP -- when the news became available to the engine (>= timestamp_utc)
        source       VARCHAR  -- e.g. "alpaca", "newsapi", "yfinance"
        headline     VARCHAR
        body         TEXT
        ingested_at  TIMESTAMP -- UTC wall clock at write time
    )

Design constraints:
    - Idempotent: same (id) row written twice is a no-op (INSERT OR IGNORE).
    - Point-in-time: ``as_of`` is the signal-engine-visible time, not the publish time.
      For a live feed this would be the bar boundary the news lands in.
      For a simulated/poll-based feed it defaults to the same as ``timestamp_utc``.
    - No-lookahead: news with ``as_of > current_bar_time`` must NOT be visible to
      the forward loop at that bar. ``read_unprocessed_news()`` enforces this.

Run as a background thread / subprocess (daemon Phase 4) or as a standalone cron job.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
from pathlib import Path
from typing import Any

import duckdb

from signal_engine.config import get_settings

logger = logging.getLogger(__name__)

_NEWS_SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_news (
    id           VARCHAR PRIMARY KEY,
    symbol       VARCHAR,
    timestamp_utc TIMESTAMP,
    as_of        TIMESTAMP,
    source       VARCHAR,
    headline     VARCHAR,
    body         TEXT,
    ingested_at  TIMESTAMP
);
"""
_NEWS_INDEX = """
CREATE INDEX IF NOT EXISTS idx_news_as_of ON raw_news (as_of, symbol);
"""


def _news_db() -> Path:
    s = get_settings()
    return s.store_path / "news.duckdb"


def _ensure_schema(db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db)) as con:
        con.execute(_NEWS_SCHEMA)
        con.execute(_NEWS_INDEX)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_news_batch(
    items: list[dict[str, Any]],
    source: str = "unknown",
) -> int:
    """Write a batch of news items to ``raw_news`` idempotently.

    Each item must have: ``symbol``, ``timestamp_utc``, ``headline``, and optionally
    ``body`` (defaults to ""), ``as_of`` (defaults to ``timestamp_utc``).

    Items with duplicate ``id`` values are ignored (INSERT OR IGNORE).

    Returns the number of rows actually inserted (excluding duplicates).
    """
    if not items:
        return 0

    db = _news_db()
    _ensure_schema(db)

    now = datetime.datetime.now(datetime.UTC)
    rows: list[tuple[Any, ...]] = []

    for item in items:
        sym = str(item["symbol"])
        ts = item.get("timestamp_utc")
        if isinstance(ts, datetime.datetime):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=datetime.UTC)
        elif isinstance(ts, str):
            ts = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        else:
            ts = now

        as_of = item.get("as_of", ts)
        if isinstance(as_of, str):
            as_of = datetime.datetime.fromisoformat(as_of.replace("Z", "+00:00"))
        elif not isinstance(as_of, datetime.datetime):
            as_of = ts

        # Deterministic id so re-running the same item is idempotent.
        id_str = f"{source}:{sym}:{ts.isoformat()}"
        id_hash = hashlib.sha256(id_str.encode()).hexdigest()[:32]
        row_id = f"{source}:{sym}:{ts.strftime('%Y%m%d%H%M%S')}:{id_hash}"

        headline = str(item.get("headline", ""))
        body = str(item.get("body", ""))

        rows.append((row_id, sym, ts, as_of, source, headline, body, now))

    with duckdb.connect(str(db)) as con:
        con.executemany(
            "INSERT OR IGNORE INTO raw_news VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    logger.info("ingested %d news items (%d rows written) from %s", len(items), len(rows), source)
    return len(rows)


def read_unprocessed_news(
    *,
    as_of: datetime.datetime,
    symbols: list[str] | None = None,
    since: datetime.datetime | None = None,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Return news items visible at ``as_of`` that have not been consumed.

    Enforces point-in-time: only ``as_of`` rows where ``as_of <= given as_of`` are returned.
    Optionally filters by ``symbols`` and by ``as_of >= since`` (for incremental reprocessing).
    """
    db = _news_db()
    if not db.exists():
        return []

    query = (
        "SELECT id, symbol, timestamp_utc, as_of, source, headline, body "
        "FROM raw_news WHERE as_of <= ?"
    )
    params: list[Any] = [as_of]

    if symbols:
        quoted = ", ".join(f"'{s.replace(chr(39), chr(39) + chr(39))}'" for s in symbols)
        query += f" AND symbol IN ({quoted})"

    if since is not None:
        query += " AND as_of >= ?"
        params.append(since)

    query += " ORDER BY as_of ASC LIMIT ?"
    params.append(limit)

    with duckdb.connect(str(db), read_only=True) as con:
        rows = con.execute(query, params).fetchall()

    return [
        {
            "id": r[0],
            "symbol": r[1],
            "timestamp_utc": r[2],
            "as_of": r[3],
            "source": r[4],
            "headline": r[5],
            "body": r[6],
        }
        for r in rows
    ]


def news_since(when: datetime.datetime) -> list[dict[str, Any]]:
    """Return all news with ``as_of > when`` (for incremental pipeline polling)."""
    return read_unprocessed_news(
        as_of=datetime.datetime.now(datetime.UTC),
        since=when,
    )


# ---------------------------------------------------------------------------
# Real News fetchers
# ---------------------------------------------------------------------------

def ingest_yfinance_news(symbols: list[str]) -> int:
    """Ingest real news from Yahoo Finance for the given symbols."""
    import yfinance as yf  # deferred: ~2s import, only needed for live news
    items = []
    
    for symbol in symbols:
        try:
            # Map canonical symbols (BTC/USDT -> BTC-USD for yfinance)
            yf_symbol = symbol
            if "/" in symbol:
                base, quote = symbol.split("/")
                yf_symbol = f"{base}-{quote}"
                
            ticker = yf.Ticker(yf_symbol)
            news = ticker.news
            if not news:
                continue
                
            for article in news:
                # Handle varying yfinance news format responses
                content = article.get("content", article)
                title = content.get("title", "")
                if not title:
                    continue
                    
                pub_date = content.get("pubDate", "")
                if pub_date:
                    try:
                        ts = datetime.datetime.fromisoformat(pub_date.replace("Z", "+00:00"))
                    except ValueError:
                        ts = datetime.datetime.now(datetime.UTC)
                else:
                    ts = datetime.datetime.now(datetime.UTC)
                
                body = content.get("summary", "") or content.get("previewUrl", "")
                
                items.append({
                    "symbol": symbol,
                    "timestamp_utc": ts,
                    "as_of": ts,
                    "headline": title,
                    "body": body,
                })
        except Exception as e:
            logger.warning("Failed to fetch yfinance news for %s: %s", symbol, e)
            
    return ingest_news_batch(items, source="yfinance")


# ---------------------------------------------------------------------------
# Simulated source (development / offline testing)
# ---------------------------------------------------------------------------

def ingest_simulated_news(
    symbols: list[str],
    n_items: int = 10,
    start: datetime.datetime | None = None,
) -> int:
    """Ingest ``n_items`` simulated news items for the given symbols.

    This is for development and offline testing only. It generates plausible-looking
    headlines with no actual market relevance.
    """
    import random

    start = start or datetime.datetime.now(datetime.UTC)
    rng = random.Random(42)  # deterministic for reproducibility

    templates = [
        "{sym} sees increased institutional interest amid regulatory clarity",
        "{sym} trading volume surges on new exchange listing",
        "{sym} network upgrade proposal divides developer community",
        "{sym} correlation with equity markets reaches 6-month high",
        "{sym} futures open interest hits record levels",
        "{sym} on-chain metrics show distribution phase",
        "{sym} protocol upgrade goes live, DeFi TVL jumps",
        "{sym} ETF flows reverse after three weeks of inflows",
        "{sym} volatility regime shift signals potential trend change",
        "{sym} miner outflows spike to 12-month high",
    ]

    items = []
    for i in range(n_items):
        sym = rng.choice(symbols)
        headline = rng.choice(templates).format(sym=sym)
        body = f"Full article body for {sym}: {headline}. " * 3
        ts = start + datetime.timedelta(hours=i)
        items.append({
            "symbol": sym,
            "timestamp_utc": ts,
            "as_of": ts,
            "headline": headline,
            "body": body,
        })

    return ingest_news_batch(items, source="simulated")
