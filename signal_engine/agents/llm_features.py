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
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
    "gemini-1.5-flash": {"in": 0.075, "out": 0.30},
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


def _ensure_schema(cache_path: Path) -> None:
    """Ensure the DuckDB cache tables exist (Tier 2: DDL de-duplication)."""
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
                data_hash VARCHAR, -- NEW (Tier 4): content-addressed cache
                ts TIMESTAMP
            )
            """
        )


def _write_cache_batch(
    cache_path: Path,
    # (symbol, ts_utc, feature_name, as_of, model, value, confidence, data_hash)
    data: list[
        tuple[str, datetime.datetime, str, datetime.datetime, str, float, float, str | None]
    ],
) -> None:
    """Write many rows to the cache in a single transaction (Tier 2/4)."""
    if not data:
        return
    _ensure_schema(cache_path)
    with duckdb.connect(str(cache_path)) as con:
        now = datetime.datetime.now(datetime.UTC)
        rows = [list(row) + [now] for row in data]
        # cols: symbol, timestamp_utc, feature_name, as_of, model, value, confidence, data_hash, ts
        con.executemany(
            "INSERT INTO llm_features VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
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
    model: str,
    staleness_hours: int = 0,
    data_hash: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Return ``{symbol: (value, confidence)}`` for symbols already present in the cache.

    Trailing-only: only rows with ``as_of <= as_of`` are visible (point-in-time). When a
    symbol has multiple cached rows, the most recent (by ``ts``) wins.

    Tier 1 Optimization: Staleness TTL.
    Tier 4 Optimization: data_hash matching.
    Tier 4 Optimization (M1): cache key includes ``model`` — switching models does not silently
        reuse the wrong model's values.
    """
    if not symbols or not cache_path.exists():
        return {}

    staleness_cutoff = as_of - datetime.timedelta(hours=staleness_hours)

    with duckdb.connect(str(cache_path), read_only=True) as con:
        try:
            query = """
                SELECT symbol, value, confidence
                FROM llm_features
                WHERE feature_name = ? AND model = ? AND as_of <= ? AND as_of >= ?
            """
            params = [feature_name, model, as_of, staleness_cutoff]
            if data_hash:
                query += " AND data_hash = ?"
                params.append(data_hash)

            query += """
                AND symbol IN (SELECT UNNEST(?))
                QUALIFY ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY ts DESC) = 1
            """
            params.append(symbols)

            rows = con.execute(query, params).fetchall()
        except duckdb.CatalogException:
            return {}
    return {str(r[0]): (float(r[1]), float(r[2])) for r in rows}




def _anthropic_batch_call(
    symbols: list[str], model: str, api_key: str
) -> tuple[dict[str, tuple[float, float]], int, int]:
    """Score many symbols in a single Anthropic call.

    Returns ``({symbol: (sentiment, confidence)}, input_tokens, output_tokens)``.
    Optimized (Tier 1): Compact prompt + system message to save tokens.
    Optimized (Tier 2): Tightened max_tokens to save on unused output tokens.
    """
    import anthropic  # type: ignore[import-not-found]

    # Compact instruction: ~18 tokens vs ~50 (Tier 1).
    prompt = "Return JSON for: " + ", ".join(symbols)

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        # Tightened: ~60 chars/symbol max (Tier 2).
        max_tokens=min(512, 32 + 12 * len(symbols)),
        system=(
            "You are a market analyst. Return ONLY valid JSON mapping each ticker to "
            '{"sentiment": float in [-1,1], "confidence": float in [0,1]}. '
            "JSON schema: {SYMBOL: {sentiment: number, confidence: number}, ...}"
        ),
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


def _gemini_batch_call(
    symbols: list[str], model: str, api_key: str
) -> tuple[dict[str, tuple[float, float]], int, int]:
    """Score many symbols in a single Gemini call (Tier 2/3 fallback)."""
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    client = genai.GenerativeModel(model)

    prompt = "Return JSON for: " + ", ".join(symbols)
    system_instruction = (
        "You are a market analyst. Return ONLY valid JSON mapping each ticker to "
        '{"sentiment": float in [-1,1], "confidence": float in [0,1]}. '
        "JSON schema: {SYMBOL: {sentiment: number, confidence: number}, ...}"
    )

    response = client.generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            candidate_count=1,
            max_output_tokens=min(512, 32 + 12 * len(symbols)),
            response_mime_type="application/json",
        ),
        # Note: Gemini 1.5+ supports system_instruction at model init
        # but for simplicity we can just prepend it or use the parameter if available.
        system_instruction=system_instruction,
    )

    text = response.text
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

    # Gemini usage metadata
    usage = response.usage_metadata
    return out, int(usage.prompt_token_count), int(usage.candidates_token_count)


def _llm_batch_call_with_fallback(
    symbols: list[str], primary_model: str, primary_api_key: str, max_retries: int = 3
) -> tuple[dict[str, tuple[float, float]], int, int, str]:
    """Tier 2/3: Multi-provider fallback and retry logic."""
    import time

    import anthropic  # type: ignore[import-not-found]

    # Try Primary (Anthropic) with retries
    for attempt in range(max_retries):
        try:
            res, n_in, n_out = _anthropic_batch_call(symbols, primary_model, primary_api_key)
            return res, n_in, n_out, primary_model
        except (
            anthropic.RateLimitError,
            anthropic.APITimeoutError,
            anthropic.APIConnectionError,
        ) as e:
            if attempt == max_retries - 1:
                logger.warning("Anthropic exhausted; trying fallback: %s", e)
                break
            wait = 2**attempt
            logger.info(
                "Anthropic transient error, retrying (attempt %d, wait %ds): %s",
                attempt + 1, wait, e,
            )
            time.sleep(wait)
        except Exception as e:
            logger.warning("Anthropic failed with unexpected error: %s", e)
            break

    # Fallback to Gemini if API key present
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        model = "gemini-1.5-flash"
        try:
            res, n_in, n_out = _gemini_batch_call(symbols, model, gemini_key)
            return res, n_in, n_out, model
        except Exception as e:
            logger.warning("Gemini fallback failed: %s", e)

    return {}, 0, 0, ""




def _asset_class_of(symbol: str) -> str:
    """Determine asset class from symbol (simple heuristic)."""
    if "/" in symbol:
        return "crypto"
    if "=" in symbol:
        return "forex"
    return "equities"


def _cluster_misses_by_sentiment_context(misses: list[str]) -> dict[str, list[str]]:
    """Cluster symbols into groups where one LLM call suffices (Tier 1: semantic clustering)."""
    clusters: dict[str, list[str]] = {}
    for sym in misses:
        cluster_key = _asset_class_of(sym)
        clusters.setdefault(cluster_key, []).append(sym)
    return clusters


def _correlated_skip(
    symbols: list[str],
    as_of: datetime.datetime,
    threshold: float = 0.9,
) -> tuple[list[str], dict[str, str]]:
    """Return (representatives, symbol_to_rep) using price correlation (Tier 3).

    If multiple symbols are highly correlated, we only call the LLM for one and
    reuse the signal for the others.
    """
    if len(symbols) <= 1:
        return symbols, {s: s for s in symbols}

    import polars as pl

    from signal_engine.data.store import read_ohlcv

    # 1. Fetch recent returns for all symbols
    returns = {}
    for sym in symbols:
        try:
            # Look back 20 bars to compute correlation
            df = read_ohlcv(sym, as_of=as_of)
            if len(df) < 10:  # Not enough data for correlation
                continue
            df = df.tail(20)
            # Use log returns in polars
            rets = df.select(pl.col("close").log().diff().drop_nulls())["close"].to_numpy()
            if len(rets) >= 5:
                returns[sym] = rets
        except Exception:
            continue

    if not returns:
        return symbols, {s: s for s in symbols}

    # 2. Greedy representative selection
    # Symbols with no return data are their own representatives
    reps: list[str] = [s for s in symbols if s not in returns]
    symbol_to_rep: dict[str, str] = {s: s for s in reps}
    
    unassigned = [s for s in symbols if s in returns]
    import numpy as np

    while unassigned:
        rep = unassigned.pop(0)
        reps.append(rep)
        symbol_to_rep[rep] = rep
        
        still_unassigned = []
        for sym in unassigned:
            # Compute correlation
            r1 = returns[rep]
            r2 = returns[sym]
            min_len = min(len(r1), len(r2))
            if min_len < 5:
                still_unassigned.append(sym)
                continue
            
            # Simple correlation on overlapping window
            c = np.corrcoef(r1[-min_len:], r2[-min_len:])[0, 1]
            if not np.isnan(c) and c >= threshold:
                symbol_to_rep[sym] = rep
            else:
                still_unassigned.append(sym)
        unassigned = still_unassigned

    return reps, symbol_to_rep




def compute_features_batch(
    symbols: list[str],
    *,
    as_of: datetime.datetime,
    timestamp_utc: datetime.datetime | None = None,
    feature_name: str = "llm_sentiment",
    data_hash: str | None = None,
) -> dict[str, Any]:
    """Compute an LLM feature for many symbols cheaply: cache-first, batched, spend-capped.

    Optimized (Tier 4):
    - Content-addressed: If `data_hash` is provided, the cache must match it.
    """
    s = get_settings()
    result: dict[str, Any] = {}
    if not symbols:
        return result

    if s.llm.model is None or not s.llm.cache:
        return result

    cache_path = s.repo_root / s.llm.cache_path
    bar_ts = timestamp_utc or as_of

    # 1. Cache-first (with Staleness TTL and data_hash, Tier 1/4)
    ordered = list(dict.fromkeys(symbols))
    hits = _cached_symbols(
        cache_path, ordered, as_of, feature_name,
        s.llm.model or "", s.llm.staleness_hours, data_hash,
    )
    for sym, (value, confidence) in hits.items():
        result[sym] = {"value": value, "confidence": confidence, "source": "cache"}
    misses = [sym for sym in ordered if sym not in hits]
    if not misses:
        return result

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return result

    model = s.llm.model
    costs = _TOKEN_COSTS_USD_PER_M.get(model, {"in": 0.8, "out": 4.0})

    # 2. Correlation-Based Skip (Tier 3)
    # Replaces simple semantic clustering with actual price-correlation representatives.
    representatives, symbol_to_rep = _correlated_skip(misses, as_of, threshold=0.9)

    # Spend cap: estimate the batch cost (Tier 2: accurate bounds)
    cap = s.llm.spend_budget.daily_cap_usd
    spent = _spend_today(cache_path)
    est_in = 32 + 12 * len(representatives)
    est_out = 32 + 12 * len(representatives)
    est_usd = (est_in / 1_000_000) * costs["in"] + (est_out / 1_000_000) * costs["out"]

    if spent + est_usd > cap:
        logger.warning(
            "llm spend cap reached (spent=%.4f est=%.4f cap=%.4f); skipping %d symbols",
            spent, est_usd, cap, len(misses),
        )
        return result

    # 3. Batch the representatives into one call with fallback and retry (Tier 1/2/3)
    scored, n_in, n_out, model_used = _llm_batch_call_with_fallback(representatives, model, api_key)
    if not model_used:
        logger.warning("llm batch call failed; returning cache-only results")
        return result

    costs = _TOKEN_COSTS_USD_PER_M.get(model_used, {"in": 0.15, "out": 0.60})
    usd = (n_in / 1_000_000) * costs["in"] + (n_out / 1_000_000) * costs["out"]
    _record_spend(cache_path, usd)

    # 4. Persist and Inherit (Tier 1/3/4)
    to_cache = []
    for sym in misses:
        rep = symbol_to_rep.get(sym)
        if rep and rep in scored:
            val, conf = scored[rep]
            # We write every member to cache so future runs (even without clustering) see them.
            to_cache.append((sym, bar_ts, feature_name, as_of, model_used, val, conf, data_hash))
            result[sym] = {"value": val, "confidence": conf, "source": "llm"}

    _write_cache_batch(cache_path, to_cache)
    return result


def build_llm_feature(
    symbol: str,
    timestamp_utc: datetime.datetime,
    as_of: datetime.datetime,
    feature_name: str,
    prompt: str,
    data_hash: str | None = None,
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
    costs = _TOKEN_COSTS_USD_PER_M.get(model, {"in": 0.8, "out": 4.0})
    usd = (n_in / 1_000_000) * costs["in"] + (n_out / 1_000_000) * costs["out"]
    _record_spend(cache_path, usd)
    _write_cache_batch(
        cache_path,
        [(symbol, timestamp_utc, feature_name, as_of, model, value, confidence, data_hash)],
    )
    return True

