"""Build-time LLM feature cache writer (C10, spec Part 7 + Part 15).

Reads `settings.llm.model` (default Anthropic model id) and `settings.llm.cache_path`. For
each (symbol, timestamp_utc, feature_name) tuple, calls the model, parses the response, and
writes a row to the cache. The cache row's `as_of` equals the bar's `as_of` so the numeric
reader stays point-in-time.

Respects `settings.llm.spend_budget.daily_cap_usd` — once the running spend exceeds the cap,
the function stops issuing new LLM calls. Tracks spend in a sidecar table.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any

import duckdb

from signal_engine.config import get_settings
from signal_engine.features.llm_cache import (
    record_spend,
    spend_today,
    utc_day,
)

logger = logging.getLogger(__name__)

# Cost per million tokens, by model. Conservative defaults; refined by reconciliation evidence.
_TOKEN_COSTS_USD_PER_M = {
    "claude-3-5-sonnet-20241022": {"in": 3.0, "out": 15.0},
    "claude-3-5-haiku-20241022": {"in": 0.80, "out": 4.0},
    "claude-haiku-4-5-20251001": {"in": 1.0, "out": 5.0},
}


def _model_default() -> str:
    s = get_settings()
    return s.llm.model or "claude-3-5-haiku-20241022"


def _spend_today(cache_path: Path) -> float:
    """Running estimated spend for the current UTC day (delegates to the cache sidecar)."""
    return spend_today(utc_day(), cache_path=cache_path)


def _record_spend(cache_path: Path, usd: float) -> None:
    """Append an estimated spend charge bucketed by the current UTC day."""
    record_spend(usd, day=utc_day(), cache_path=cache_path)


def _write_cache(
    cache_path: Path,
    symbol: str,
    timestamp_utc: datetime.datetime,
    feature_name: str,
    as_of: datetime.datetime,
    model: str,
    value: float,
    confidence: float,
) -> None:
    with duckdb.connect(str(cache_path)) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_features (
                symbol VARCHAR,
                timestamp_utc TIMESTAMP,
                feature_name VARCHAR,
                as_of TIMESTAMP,
                model VARCHAR,
                value DOUBLE,
                confidence DOUBLE,
                ts TIMESTAMP
            )
            """
        )
        con.execute(
            "INSERT INTO llm_features VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                symbol, timestamp_utc, feature_name, as_of, model,
                float(value), float(confidence), datetime.datetime.now(datetime.UTC),
            ],
        )


def _anthropic_call(prompt: str, model: str, api_key: str) -> tuple[float, float, int, int]:
    # Imported lazily so importing the agents/ package does not require the SDK at
    # CI-test time (the reader is the only thing the numeric core touches).
    import anthropic  # type: ignore[import-not-found]

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model, max_tokens=64,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if hasattr(b, "text"))
    try:
        parsed = json.loads(text)
        value = float(parsed.get("sentiment", 0.0))
        confidence = float(parsed.get("confidence", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        value, confidence = 0.0, 0.0
    return value, confidence, int(response.usage.input_tokens), int(response.usage.output_tokens)


def _cached_symbols(
    cache_path: Path,
    symbols: list[str],
    as_of: datetime.datetime,
    feature_name: str,
) -> dict[str, tuple[float, float]]:
    """Return ``{symbol: (value, confidence)}`` for symbols already present in the cache.

    Trailing-only: only rows with ``as_of <= as_of`` are visible (point-in-time). When a
    symbol has multiple cached rows, the most recent (by ``ts``) wins.
    """
    if not symbols or not cache_path.exists():
        return {}
    with duckdb.connect(str(cache_path), read_only=True) as con:
        try:
            rows = con.execute(
                """
                SELECT symbol, value, confidence
                FROM llm_features
                WHERE feature_name = ? AND as_of <= ? AND symbol IN (
                    SELECT UNNEST(?)
                )
                QUALIFY ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY ts DESC) = 1
                """,
                [feature_name, as_of, symbols],
            ).fetchall()
        except duckdb.CatalogException:
            return {}
    return {str(r[0]): (float(r[1]), float(r[2])) for r in rows}


def _anthropic_batch_call(
    symbols: list[str], model: str, api_key: str
) -> tuple[dict[str, tuple[float, float]], int, int]:
    """Score many symbols in a single Anthropic call.

    Returns ``({symbol: (sentiment, confidence)}, input_tokens, output_tokens)``. The model is
    asked for a JSON object mapping each symbol to ``{"sentiment", "confidence"}``; symbols
    missing from (or unparseable in) the response are simply omitted from the returned map.
    """
    import anthropic  # type: ignore[import-not-found]

    prompt = (
        "For each ticker below, estimate near-term news sentiment in [-1.0, 1.0] and your "
        "confidence in [0.0, 1.0]. Respond with ONLY a JSON object mapping each ticker to "
        '{"sentiment": float, "confidence": float}. Tickers: '
        + ", ".join(symbols)
    )
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=min(2048, 32 + 24 * len(symbols)),
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if hasattr(b, "text"))
    out: dict[str, tuple[float, float]] = {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for sym in symbols:
                entry = parsed.get(sym)
                if isinstance(entry, dict):
                    try:
                        out[sym] = (
                            float(entry.get("sentiment", 0.0)),
                            float(entry.get("confidence", 0.0)),
                        )
                    except (TypeError, ValueError):
                        continue
    except (json.JSONDecodeError, TypeError, ValueError):
        out = {}
    return out, int(response.usage.input_tokens), int(response.usage.output_tokens)


def compute_features_batch(
    symbols: list[str],
    *,
    as_of: datetime.datetime,
    timestamp_utc: datetime.datetime | None = None,
    feature_name: str = "llm_sentiment",
) -> dict[str, Any]:
    """Compute an LLM feature for many symbols cheaply: cache-first, batched, spend-capped.

    Pipeline:

    1. Look up ALL ``symbols`` in the cache first; only cache MISSES proceed to the model.
    2. Enforce ``settings.llm.spend_budget.daily_cap_usd`` against the running per-UTC-day
       spend. If the *estimated* cost of the batch call would push spend over the cap, the
       call is SKIPPED (a warning is logged) and misses fall back to empty — never overspend.
    3. Batch all remaining misses into a SINGLE Anthropic call.
    4. Write new results back to the cache (and record the estimated spend).

    Disabled / no-op (returns cache hits only, never raises) when: ``settings.llm.cache`` is
    false, ``settings.llm.model is None`` (the config gate), no ``ANTHROPIC_API_KEY`` is set,
    or the ``anthropic`` SDK is not importable.

    Returns ``{symbol: {"value": float, "confidence": float, "source": "cache"|"llm"}}`` for
    every symbol that has a value; skipped misses are simply absent from the returned dict.
    """
    s = get_settings()
    result: dict[str, Any] = {}
    if not symbols:
        return result

    # Config gate: model is None => feature disabled. Also honour the cache flag.
    if s.llm.model is None or not s.llm.cache:
        return result

    cache_path = s.repo_root / s.llm.cache_path
    bar_ts = timestamp_utc or as_of

    # 1. Cache-first: dedupe while preserving order, then split into hits/misses.
    ordered = list(dict.fromkeys(symbols))
    hits = _cached_symbols(cache_path, ordered, as_of, feature_name)
    for sym, (value, confidence) in hits.items():
        result[sym] = {"value": value, "confidence": confidence, "source": "cache"}
    misses = [sym for sym in ordered if sym not in hits]
    if not misses:
        return result

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return result

    model = s.llm.model
    costs = _TOKEN_COSTS_USD_PER_M.get(model, {"in": 3.0, "out": 15.0})

    # 2. Spend cap: estimate the batch cost up front and refuse if it would breach the cap.
    cap = s.llm.spend_budget.daily_cap_usd
    spent = _spend_today(cache_path)
    est_in = 64 + 8 * len(misses)
    est_out = 32 + 24 * len(misses)
    est_usd = (est_in / 1_000_000) * costs["in"] + (est_out / 1_000_000) * costs["out"]
    if spent + est_usd > cap:
        logger.warning(
            "llm spend cap reached (spent=%.4f est=%.4f cap=%.4f); skipping %d symbols",
            spent, est_usd, cap, len(misses),
        )
        return result

    # 3. Batch the misses into one call.
    try:
        scored, n_in, n_out = _anthropic_batch_call(misses, model, api_key)
    except Exception:  # noqa: BLE001 — provider/SDK absence must never crash the rail.
        logger.warning("llm batch call failed; returning cache-only results", exc_info=True)
        return result

    usd = (n_in / 1_000_000) * costs["in"] + (n_out / 1_000_000) * costs["out"]
    _record_spend(cache_path, usd)

    # 4. Persist new results to the cache.
    for sym, (value, confidence) in scored.items():
        _write_cache(
            cache_path, sym, bar_ts, feature_name, as_of, model, value, confidence,
        )
        result[sym] = {"value": value, "confidence": confidence, "source": "llm"}
    return result


def build_llm_feature(
    symbol: str,
    timestamp_utc: datetime.datetime,
    as_of: datetime.datetime,
    feature_name: str,
    prompt: str,
) -> bool:
    """Build one LLM feature row, writing to the cache. Returns True if written.

    Refuses if the daily spend cap is exceeded or no API key is present. On refusal, returns
    False silently — downstream reader sees an empty cache and returns the input frame
    unchanged (graceful absence, never a crash).
    """
    s = get_settings()
    if not s.llm.cache:
        return False

    cache_path = s.repo_root / s.llm.cache_path
    if _spend_today(cache_path) >= s.llm.spend_budget.daily_cap_usd:
        return False

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return False

    model = _model_default()
    value, confidence, n_in, n_out = _anthropic_call(prompt, model, api_key)
    costs = _TOKEN_COSTS_USD_PER_M.get(model, {"in": 3.0, "out": 15.0})
    usd = (n_in / 1_000_000) * costs["in"] + (n_out / 1_000_000) * costs["out"]
    _record_spend(cache_path, usd)
    _write_cache(
        cache_path, symbol, timestamp_utc, feature_name, as_of, model, value, confidence,
    )
    return True
