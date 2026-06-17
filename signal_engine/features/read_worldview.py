"""Zero-cost worldview reader for the hot trading path.

run_forward.py and strategy step() functions call these helpers to read worldview
state from DuckDB.  Microsecond latency.  No LLM.  No network.

Design contract:
    - All reads are point-in-time: worldview rows must have as_of <= query_as_of.
    - The writer (worldview_builder) guarantees this invariant.
    - Strategies that call these helpers receive worldview state as-of the current bar,
      never peeking into the future.

Strategy-facing helpers return flat dicts keyed by symbol so strategies can do:
    wv = worldview_for_symbol(symbol)
    shift = wv["narrative_shift"]   # bool
    theme = wv["theme"]             # str  e.g. "AI_BOOM"
    regime = wv["macro_regime"]     # str  e.g. "RISK_ON"
    sentiment = wv["sentiment"]     # float [-1, 1]
    confidence = wv["confidence"]   # float [0, 1]

Graceful absence: if no worldview row exists for a symbol, defaults are returned
(NONE theme, NEUTRAL regime, 0 sentiment, 0 confidence, no shift).  Strategies
that use these defaults always produce signals — the absence of worldview is
handled as "no regime signal" rather than an error.
"""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.data.ingest.worldview_state import (
    read_worldview,
)

# ---------------------------------------------------------------------------
# Default worldview (used when no row exists for a symbol)
# ---------------------------------------------------------------------------

_WV_DEFAULTS: dict[str, Any] = {
    "wv_sentiment": 0.0,
    "wv_confidence": 0.0,
    "wv_theme": "NONE",
    "wv_shift": False,
    "wv_shift_reason": "",
    "wv_regime": "NEUTRAL",
    "wv_summary": "",
    "wv_as_of": None,
}


def _defaults() -> dict[str, Any]:
    """Return a fresh copy of defaults so callers can mutate without side effects."""
    return dict(_WV_DEFAULTS)


# ---------------------------------------------------------------------------
# Per-symbol worldview dict
# ---------------------------------------------------------------------------

def worldview_for_symbol(
    symbol: str,
    as_of: datetime.datetime,
    *,
    con: Any = None,
) -> dict[str, Any]:
    """Return worldview state for one symbol as a flat dict.

    Falls back to defaults if no worldview row exists.
    Pass ``con`` to reuse a persistent DuckDB connection.
    """
    rows = read_worldview([symbol], as_of, con=con)
    if not rows:
        return _defaults()

    row = rows[0]
    return {
        "wv_sentiment": row.sentiment,
        "wv_confidence": row.confidence,
        "wv_theme": row.theme,
        "wv_shift": row.narrative_shift,
        "wv_shift_reason": row.shift_reason,
        "wv_regime": row.macro_regime,
        "wv_summary": row.summary_dense,
        "wv_as_of": row.as_of,
    }


def worldview_for_symbols(
    symbols: list[str],
    as_of: datetime.datetime,
    *,
    con: Any = None,
) -> dict[str, dict[str, Any]]:
    """Return worldview state for multiple symbols in one query. Returns a dict
    mapping symbol -> worldview dict (same shape as worldview_for_symbol output).

    Pass ``con`` to reuse a persistent DuckDB connection (saves ~30ms per call).
    """
    if not symbols:
        return {}

    rows = read_worldview(symbols, as_of, con=con)
    by_sym = {r.symbol: r for r in rows}

    out: dict[str, dict[str, Any]] = {}
    for sym in symbols:
        if sym in by_sym:
            row = by_sym[sym]
            out[sym] = {
                "wv_sentiment": row.sentiment,
                "wv_confidence": row.confidence,
                "wv_theme": row.theme,
                "wv_shift": row.narrative_shift,
                "wv_shift_reason": row.shift_reason,
                "wv_regime": row.macro_regime,
                "wv_summary": row.summary_dense,
                "wv_as_of": row.as_of,
            }
        else:
            out[sym] = _defaults()
    return out


# ---------------------------------------------------------------------------
# Batch enrichment for a DataFrame
# ---------------------------------------------------------------------------

def enrich_frame_with_worldview(
    df: pl.DataFrame,
    as_of: datetime.datetime,
    symbol_col: str = "symbol",
) -> pl.DataFrame:
    """Join worldview columns onto an OHLCV DataFrame.

    Adds columns: wv_sentiment, wv_confidence, wv_theme, wv_shift,
    wv_shift_reason, wv_regime, wv_summary, wv_as_of.
    Symbols with no worldview row get default values (see _WV_DEFAULTS).

    This is the recommended path for warmup (bulk enrichment of a DataFrame
    before streaming through strategies).  In the live tick loop, prefer
    worldview_for_symbols() to avoid the DataFrame copy overhead.
    """
    symbols = df[symbol_col].unique().to_list()
    by_sym = worldview_for_symbols(symbols, as_of)

    wv_rows = [
        {symbol_col: sym, **wv}
        for sym, wv in by_sym.items()
    ]
    if not wv_rows:
        wv_schema = {
            "wv_sentiment": pl.Float64,
            "wv_confidence": pl.Float64,
            "wv_theme": pl.Utf8,
            "wv_shift": pl.Boolean,
            "wv_shift_reason": pl.Utf8,
            "wv_regime": pl.Utf8,
            "wv_summary": pl.Utf8,
            "wv_as_of": pl.Object,
        }
        return df.with_columns(**{c: pl.lit(None).cast(t) for c, t in wv_schema.items()})

    wv_df = pl.DataFrame(wv_rows)

    enriched = df.join(
        wv_df,
        on=symbol_col,
        how="left",
    )
    # Fill missing worldview columns with defaults
    for col, default in _WV_DEFAULTS.items():
        if col not in enriched.columns:
            enriched = enriched.with_columns(pl.lit(default).alias(col))
        elif col == "wv_shift":
            enriched = enriched.with_columns(
                pl.col(col).fill_null(False).alias(col)
            )
        elif col == "wv_sentiment" or col == "wv_confidence":
            enriched = enriched.with_columns(
                pl.col(col).fill_null(0.0).alias(col)
            )
        elif col in ("wv_theme", "wv_regime", "wv_shift_reason", "wv_summary"):
            enriched = enriched.with_columns(
                pl.col(col).fill_null("").alias(col)
            )

    return enriched


# ---------------------------------------------------------------------------
# Regime helpers (deterministic boolean checks for strategies)
# ---------------------------------------------------------------------------

def is_risk_on(regime: str) -> bool:
    """True if the macro regime is RISK_ON."""
    return regime == "RISK_ON"


def is_risk_off(regime: str) -> bool:
    """True if the macro regime is RISK_OFF."""
    return regime == "RISK_OFF"


def is_narrative_shift(theme: str, shift: bool) -> bool:
    """True if this bar has a narrative shift (theme change or explicit flag)."""
    return shift or theme in ("MACRO_SHOCK", "GEOPOLITICS", "SECTOR_ROTATION")


def theme_aligned(theme: str, direction: float) -> bool:
    """True if the worldview theme is directionally aligned with a signal.

    Positive direction: bullish signal.  Negative direction: bearish signal.
    """
    bullish_themes = {"AI_BOOM", "RATE_CUT", "EARNINGS_BLOWOUT", "SUPPLY_CHAIN"}
    bearish_themes = {
        "RATE_HIKE", "REGULATORY_FEAR", "INFLATION", "MACRO_SHOCK", "GEOPOLITICS"
    }
    if direction > 0:
        return theme in bullish_themes
    elif direction < 0:
        return theme in bearish_themes
    return False


# ---------------------------------------------------------------------------
# Convenience: regime multiplier (for position sizing)
# ---------------------------------------------------------------------------

RISK_ON_MULTIPLIER = 1.25   # increase size in RISK_ON environments
RISK_OFF_MULTIPLIER = 0.75  # reduce size in RISK_OFF environments
NEUTRAL_MULTIPLIER = 1.0


def regime_multiplier(regime: str) -> float:
    """Return a sizing multiplier based on macro regime."""
    return {
        "RISK_ON": RISK_ON_MULTIPLIER,
        "RISK_OFF": RISK_OFF_MULTIPLIER,
        "NEUTRAL": NEUTRAL_MULTIPLIER,
    }.get(regime, NEUTRAL_MULTIPLIER)


def apply_worldview_to_step_weight(weight: float, row: dict[str, Any]) -> float:
    """Scale a strategy's step() weight by the worldview regime from the row dict.

    run_forward.py attaches wv_regime to every row before calling strategy.step().
    Strategies call this at the end of step() to make the LLM worldview pipeline
    actually affect position sizing — without this, worldview is built at real cost
    but ignored by trading decisions.

    Defaults to NEUTRAL (multiplier 1.0) when wv_regime is missing, so strategies
    that don't yet receive worldview data are not broken.
    """
    regime = str(row.get("wv_regime", "NEUTRAL"))
    return weight * regime_multiplier(regime)


def apply_worldview_to_target_weights(
    targets: dict[str, float],
    features: Any,  # pl.DataFrame with timestamp_utc column
) -> dict[str, float]:
    """Apply worldview regime multiplier to target_position() weights.

    Reads worldview_state from DuckDB for each symbol in targets (one batch query),
    applies regime_multiplier, and returns adjusted weights.

    If worldview_state has no rows for a symbol (fresh install, no LLM pipeline run),
    defaults to NEUTRAL → multiplier 1.0 → weight unchanged. Safe to call before
    the worldview builder has ever run.

    Catches DuckDB lock contention (multi-process/parallel tests) and falls back to
    unmodified weights so the strategy never crashes because the worldview db is busy.
    """
    if not targets:
        return {}
    try:
        as_of = features["timestamp_utc"].max()
    except Exception:
        return targets
    try:
        wvs = worldview_for_symbols(list(targets.keys()), as_of)
    except Exception:
        # Lock contention, missing db, schema migration — fall back to unmodified
        return targets
    return {
        sym: weight * regime_multiplier(
            wvs.get(sym, {}).get("wv_regime", "NEUTRAL")
        )
        for sym, weight in targets.items()
    }
