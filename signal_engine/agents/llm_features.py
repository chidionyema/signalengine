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
import os
from pathlib import Path

import duckdb

from signal_engine.config import get_settings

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
    if not cache_path.exists():
        return 0.0
    with duckdb.connect(str(cache_path), read_only=True) as con:
        try:
            row = con.execute(
                "SELECT COALESCE(SUM(usd), 0.0) FROM llm_spend WHERE day = ?",
                [datetime.date.today()],
            ).fetchone()
            return float(row[0]) if row else 0.0
        except duckdb.CatalogException:
            return 0.0


def _record_spend(cache_path: Path, usd: float) -> None:
    with duckdb.connect(str(cache_path)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS llm_spend (day DATE, usd DOUBLE)")
        con.execute(
            "INSERT INTO llm_spend VALUES (?, ?)",
            [datetime.date.today(), float(usd)],
        )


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
