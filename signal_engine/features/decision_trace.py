"""Decision trace — compute strategy waterfall, feature values, and regime context.

Used by the dashboard's "Signal Intelligence" tab to show WHY decisions were made:
which strategies voted which way, what feature values drove signals, and what
regime context is being applied.

Design:
    - All computations use point-in-time data (no lookahead).
    - Worldview reads are from DuckDB; fall back to NEUTRAL defaults if db is locked.
    - Strategy state is NOT persisted here — we use target_position() on the full
      history, which is correct for dashboard display but NOT for live trading.
    - Computation is capped to avoid performance issues in the dashboard render loop.
"""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.data.store import read_ohlcv
from signal_engine.features import numeric
from signal_engine.features.read_worldview import (
    worldview_for_symbol,
)
from signal_engine.strategies import registry


def _ensure_loaded() -> None:
    """Ensure the strategy library is loaded (idempotent)."""
    try:
        registry.load_library()
    except Exception:
        pass  # already loaded


def compute_strategy_waterfall(
    symbol: str,
    as_of: datetime.datetime,
    *,
    min_bars: int = 30,
    df: pl.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Run every registered strategy's target_position() and return per-strategy weights.

    Returns: {strategy_name: {"raw_weight": float, "regime_weight": float}}
    where raw_weight is the strategy's raw output and regime_weight has the
    worldview multiplier applied.

    Pass ``df`` to use pre-loaded data (test harness); otherwise reads from store.
    Falls back to empty dict if OHLCV data is unavailable or too sparse.
    """
    _ensure_loaded()
    if df is None:
        df = read_ohlcv(symbol, as_of=as_of)
    if df.is_empty() or len(df) < min_bars:
        return {}

    # Single worldview read for the waterfall (shared across all strategies)
    try:
        wv = worldview_for_symbol(symbol, as_of=as_of)
    except Exception:
        wv = {"wv_regime": "NEUTRAL"}
    from signal_engine.features.read_worldview import regime_multiplier
    regime_mult = regime_multiplier(str(wv.get("wv_regime", "NEUTRAL")))

    out: dict[str, dict[str, Any]] = {}
    for name in sorted(registry.all_names()):
        try:
            strat = registry.get(name)
        except Exception:
            continue

        try:
            feats = strat.features(df, as_of=as_of)
        except Exception:
            continue

        try:
            targets = strat.target_position(feats, strat.meta.params)
        except Exception:
            continue

        raw_weight = float(targets.get(symbol, 0.0))
        # Clamp to [-1, 1] (protocol contract)
        raw_weight = max(-1.0, min(1.0, raw_weight))

        # Apply the single cached regime multiplier (avoids N DuckDB opens)
        regime_weight = raw_weight * regime_mult

        out[name] = {
            "raw_weight": raw_weight,
            "regime_weight": regime_weight,
        }

    return out


# ---------------------------------------------------------------------------
# Feature dashboard: compute key feature values for the latest bar
# ---------------------------------------------------------------------------

def compute_feature_dashboard(
    symbol: str,
    as_of: datetime.datetime,
    *,
    min_bars: int = 30,
    df: pl.DataFrame | None = None,
) -> dict[str, float | None]:
    """Compute the key technical feature values at the current bar.

    Returns a flat dict of feature_name -> value for display in the dashboard.
    Uses 30-bar windows (standard daily crypto). Values are None if insufficient
    data or computation fails.

    Pass ``df`` to use pre-loaded data (test harness); otherwise reads from store.
    """
    if df is None:
        df = read_ohlcv(symbol, as_of=as_of)
    if df.is_empty() or len(df) < min_bars:
        return {}

    # Compute a standard set of features (using positional args matching numeric.py signatures)
    try:
        df = numeric.calculate_zscore(df, 20, as_of)
    except Exception:
        pass
    try:
        df = numeric.calculate_rsi(df, 14, as_of)
    except Exception:
        pass
    try:
        df = numeric.calculate_atr(df, 14, as_of)
    except Exception:
        pass
    try:
        df = numeric.calculate_macd(df, 12, 26, 9, as_of)
    except Exception:
        pass
    try:
        df = numeric.calculate_momentum(df, 30, as_of)
    except Exception:
        pass
    try:
        df = numeric.calculate_vol_ratio(df, 10, 30, as_of)
    except Exception:
        pass

    latest = df.sort("timestamp_utc").tail(1)
    if latest.is_empty():
        return {}

    row = latest.row(0, named=True)
    out: dict[str, float | None] = {}

    feature_cols = [
        "zscore_20d", "rsi_14d", "atr_14d",
        "macd_line_12_26_9", "macd_signal_12_26_9", "macd_hist_12_26_9",
        "momentum_30d", "vol_ratio_10_30",
    ]
    for col in feature_cols:
        val = row.get(col)
        if val is not None:
            try:
                out[col] = float(val)
            except (TypeError, ValueError):
                out[col] = None
        else:
            out[col] = None

    return out


# ---------------------------------------------------------------------------
# Regime context: worldview state for display
# ---------------------------------------------------------------------------

def get_regime_context(symbol: str) -> dict[str, Any]:
    """Return the current worldview/regime context for a symbol.

    Used by the dashboard to show: what regime are we in? what theme dominates?
    has the narrative shifted? This is the "why" behind position sizing changes.

    Always returns a dict; falls back to NEUTRAL defaults if worldview hasn't
    been built yet or DuckDB is locked.
    """
    try:
        wv = worldview_for_symbol(
            symbol,
            as_of=datetime.datetime.now(datetime.UTC),
        )
    except Exception:
        wv = {}

    return {
        "regime": str(wv.get("wv_regime", "NEUTRAL")),
        "theme": str(wv.get("wv_theme", "NONE")),
        "sentiment": float(wv.get("wv_sentiment", 0.0)),
        "confidence": float(wv.get("wv_confidence", 0.0)),
        "shift": bool(wv.get("wv_shift", False)),
        "shift_reason": str(wv.get("wv_shift_reason", "")),
        "summary": str(wv.get("wv_summary", "")),
    }
