"""Worldview state persistence layer — the structured macro/symbolic state table.

Schema (DuckDB, stored in data_store/llm_features.duckdb alongside llm_sentiment_cache):

    worldview_state (
        symbol          VARCHAR,
        as_of           TIMESTAMP,   -- the bar this worldview is visible from
        sentiment       DOUBLE,      -- [-1, 1]
        confidence      DOUBLE,      -- [0, 1]
        theme           VARCHAR,     -- fixed taxonomy: AI_BOOM, REGULATORY_FEAR, RATE_HIKE,
                                     --   RATE_CUT, INFLATION, DEFLATION, SUPPLY_CHAIN,
                                     --   EARNINGS_BLOWOUT, SECTOR_ROTATION, GEOPOLITICS,
                                     --   MACRO_SHOCK, NONE
        narrative_shift BOOLEAN,     -- True if this news breaks the prior historic narrative
        shift_reason    VARCHAR,     -- human-readable reason for the shift (empty if no shift)
        macro_regime    VARCHAR,     -- RISK_ON | RISK_OFF | NEUTRAL (from weekly deep synthesis)
        summary_dense   TEXT,       -- rolling dense paragraph (updated weekly)
        model           VARCHAR,     -- model used for this row
        updated_at      TIMESTAMP,  -- wall-clock write time
        PRIMARY KEY (symbol, as_of)
    )

Design:
    - Idempotent: last-write-wins per (symbol, as_of) key via INSERT OR REPLACE.
    - Point-in-time: queries always filter as_of <= query_as_of.
    - Zero-cost reads: only DuckDB, no LLM.
    - Backward-compatible: does NOT touch llm_sentiment_cache (existing numeric cache).

The worldview_state table is written ONLY by worldview_builder.py (async).
It is read by run_forward.py and by strategy step() via read_worldview.py.
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
from pathlib import Path
from typing import Any

import duckdb

from signal_engine.config import get_settings

logger = logging.getLogger(__name__)


def _cache_path() -> Path:
    """Return the DuckDB path for worldview state. Patched in tests."""
    s = get_settings()
    return s.repo_root / s.llm.cache_path


def _naive_utc(dt: datetime.datetime) -> datetime.datetime:
    """Strip timezone and convert to naive UTC datetime for DuckDB storage.

    DuckDB TIMESTAMP has no timezone. Storing a tz-aware datetime causes DuckDB to
    convert to local time (unexpected +1h offset in most environments).
    We normalise to naive UTC before any DuckDB write or parameter binding.
    """
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(datetime.UTC).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Theme taxonomy (fixed enum — strategies use these for deterministic logic)
# ---------------------------------------------------------------------------

THEME_TAXONOMY: tuple[str, ...] = (
    "NONE",
    "AI_BOOM",
    "REGULATORY_FEAR",
    "RATE_HIKE",
    "RATE_CUT",
    "INFLATION",
    "DEFLATION",
    "SUPPLY_CHAIN",
    "EARNINGS_BLOWOUT",
    "SECTOR_ROTATION",
    "GEOPOLITICS",
    "MACRO_SHOCK",
)

MACRO_REGIMES: tuple[str, ...] = (
    "RISK_ON",
    "RISK_OFF",
    "NEUTRAL",
)



# ---------------------------------------------------------------------------
# Schema management
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS worldview_state (
    symbol          VARCHAR,
    as_of           TIMESTAMP,
    sentiment       DOUBLE,
    confidence      DOUBLE,
    theme           VARCHAR,
    narrative_shift BOOLEAN,
    shift_reason    VARCHAR DEFAULT '',
    macro_regime    VARCHAR DEFAULT 'NEUTRAL',
    summary_dense   TEXT DEFAULT '',
    model           VARCHAR,
    updated_at      TIMESTAMP,
    PRIMARY KEY (symbol, as_of)
);
"""
_SCHEMA_INDEX = """
CREATE INDEX IF NOT EXISTS idx_wv_as_of ON worldview_state (as_of, symbol);
"""


_CHECKED_PATHS: set[Path] = set()

def _ensure_schema(path: Path) -> None:
    """Ensure worldview_state tables exist. Optimized to skip check after first call per path."""
    if path in _CHECKED_PATHS:
        return

    from signal_engine.obs._dbio import ensure_schema
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_schema(path, _SCHEMA)
    ensure_schema(path, _SCHEMA_INDEX)
    _CHECKED_PATHS.add(path)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class WorldviewRow:
    """One worldview snapshot for a symbol at a given bar."""

    symbol: str
    as_of: datetime.datetime
    sentiment: float          # [-1, 1]
    confidence: float        # [0, 1]
    theme: str               # one of THEME_TAXONOMY
    narrative_shift: bool
    shift_reason: str         # empty if no shift
    macro_regime: str        # RISK_ON / RISK_OFF / NEUTRAL
    summary_dense: str       # rolling dense paragraph
    model: str
    updated_at: datetime.datetime

    @staticmethod
    def validate_theme(value: str) -> str:
        if value not in THEME_TAXONOMY:
            logger.warning("unknown theme %r; defaulting to NONE", value)
            return "NONE"
        return value

    @staticmethod
    def validate_regime(value: str) -> str:
        if value not in MACRO_REGIMES:
            return "NEUTRAL"
        return value


# ---------------------------------------------------------------------------
# Write API (called by worldview_builder only)
# ---------------------------------------------------------------------------

def write_worldview(
    symbol: str,
    as_of: datetime.datetime,
    sentiment: float,
    confidence: float,
    theme: str,
    *,
    narrative_shift: bool = False,
    shift_reason: str = "",
    macro_regime: str = "NEUTRAL",
    summary_dense: str = "",
    model: str = "unknown",
) -> None:
    """Write one worldview row idempotently (INSERT OR REPLACE on primary key)."""
    from signal_engine.obs._dbio import write_with_retry
    path = _cache_path()
    _ensure_schema(path)

    now = datetime.datetime.now(datetime.UTC)
    theme_val = WorldviewRow.validate_theme(theme)
    regime_val = WorldviewRow.validate_regime(macro_regime)
    as_of_naive = _naive_utc(as_of)
    now_naive = _naive_utc(now)

    def _insert(con):
        con.execute(
            """
            INSERT OR REPLACE INTO worldview_state
            (symbol, as_of, sentiment, confidence, theme, narrative_shift,
             shift_reason, macro_regime, summary_dense, model, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                symbol,
                as_of_naive,
                float(sentiment),
                float(confidence),
                theme_val,
                narrative_shift,
                shift_reason,
                regime_val,
                summary_dense,
                model,
                now_naive,
            ],
        )
    write_with_retry(path, _insert)


def write_worldview_batch(rows: list[dict[str, Any]]) -> int:
    """Write multiple worldview rows in one transaction. Returns row count."""
    if not rows:
        return 0
    from signal_engine.obs._dbio import write_with_retry
    path = _cache_path()
    _ensure_schema(path)

    now = datetime.datetime.now(datetime.UTC)
    now_naive = _naive_utc(now)
    params: list[tuple[Any, ...]] = []
    for row in rows:
        params.append((
            row["symbol"],
            _naive_utc(row["as_of"]),
            float(row["sentiment"]),
            float(row["confidence"]),
            WorldviewRow.validate_theme(row.get("theme", "NONE")),
            bool(row.get("narrative_shift", False)),
            str(row.get("shift_reason", "")),
            WorldviewRow.validate_regime(row.get("macro_regime", "NEUTRAL")),
            str(row.get("summary_dense", "")),
            str(row.get("model", "unknown")),
            now_naive,
        ))

    def _insert_batch(con):
        con.executemany(
            """
            INSERT OR REPLACE INTO worldview_state
            (symbol, as_of, sentiment, confidence, theme, narrative_shift,
             shift_reason, macro_regime, summary_dense, model, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
    write_with_retry(path, _insert_batch)
    return len(params)


# ---------------------------------------------------------------------------
# Read API (called by run_forward.py and read_worldview.py)
# ---------------------------------------------------------------------------

def read_worldview(
    symbols: list[str],
    as_of: datetime.datetime,
    *,
    con: duckdb.DuckDBPyConnection | None = None,
) -> list[WorldviewRow]:
    """Point-in-time read: most-recent worldview for each symbol visible at as_of.

    Returns one WorldviewRow per symbol (the latest row where as_of <= query_as_of).
    Returns an empty list if no worldview has been built yet.

    Pass ``con`` to reuse a persistent connection (saves ~30ms per call on hot path).
    """
    path = _cache_path()
    # Ensure schema exists (idempotent) — handles first-read-before-write case.
    # Now a no-op when the file already exists (0.1ms vs 100ms before).
    _ensure_schema(path)
    if not symbols:
        return []

    # Normalise query as_of to naive UTC for consistent comparison with stored values
    as_of_naive = _naive_utc(as_of)

    quoted = ", ".join(f"'{s.replace(chr(39), chr(39) + chr(39))}'" for s in symbols)
    query = f"""
        SELECT symbol, as_of, sentiment, confidence, theme,
               narrative_shift, shift_reason, macro_regime,
               summary_dense, model, updated_at
        FROM worldview_state
        WHERE symbol IN ({quoted})
          AND as_of <= ?
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY symbol
            ORDER BY as_of DESC
        ) = 1
    """
    _close_after = False
    if con is None:
        con = duckdb.connect(str(path), read_only=True)
        _close_after = True

    try:
        rows = con.execute(query, [as_of_naive]).fetchall()
    finally:
        if _close_after:
            con.close()

    return [
        WorldviewRow(
            symbol=r[0],
            as_of=r[1],
            sentiment=float(r[2]),
            confidence=float(r[3]),
            theme=r[4],
            narrative_shift=bool(r[5]),
            shift_reason=r[6] or "",
            macro_regime=r[7],
            summary_dense=r[8] or "",
            model=r[9],
            updated_at=r[10],
        )
        for r in rows
    ]


def read_latest_worldview(symbol: str) -> WorldviewRow | None:
    """Return the most recent worldview for a single symbol (no as_of filter)."""
    rows = read_worldview([symbol], datetime.datetime.now(datetime.UTC))
    return rows[0] if rows else None


def read_regime_per_scope(
    scopes: dict[str, list[str]],
    as_of: datetime.datetime,
) -> dict[str, str]:
    """Return macro_regime per scope: the most-recent worldview regime for any symbol in that scope.

    For scopes with no symbol that has a worldview row yet, returns "NEUTRAL".
    """
    all_symbols = [sym for syms in scopes.values() for sym in syms]
    worldviews = read_worldview(all_symbols, as_of)
    by_symbol = {wv.symbol: wv.macro_regime for wv in worldviews}

    regimes: dict[str, str] = {}
    for scope, syms in scopes.items():
        # Pick the first symbol in the scope that has a worldview row
        regime = "NEUTRAL"
        for sym in syms:
            if sym in by_symbol:
                regime = by_symbol[sym]
                break
        regimes[scope] = regime
    return regimes
