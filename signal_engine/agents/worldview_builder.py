"""Asynchronous worldview builder — the Cognitive / AI-Driven layer (out-of-band).

Runs hourly (sentiment + theme extraction, Haiku/Flash model) and weekly
(deep macro synthesis, Sonnet/4o model).  Writes to worldview_state DuckDB table.

Design contract:
    - NEVER called from the hot trading path (run_forward.py).
    - Idempotent: re-running produces the same output (deterministic prompts).
    - O(1) token cost per update: rolling summary paragraph replaces O(N) history in context.
    - Backward-compatible: does NOT modify llm_sentiment_cache.

Tiered model strategy:
    - Hourly: Claude Haiku / Gemini Flash  (fast, cheap, ~30ms latency)
    - Weekly: Claude Sonnet / GPT-4o      (deep synthesis, ~2s latency)

Usage:
    from signal_engine.agents.worldview_builder import WorldviewBuilder
    builder = WorldviewBuilder()
    builder.build_hourly(symbols=["BTC/USDT", "ETH/USDT"], as_of=now)
    builder.build_daily(symbols=["BTC/USDT"])   # compress rolling list
    builder.build_weekly()                      # deep macro regime synthesis
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any

import duckdb

from signal_engine.config import get_settings
from signal_engine.data.ingest.news_ingest import read_unprocessed_news
from signal_engine.data.ingest.worldview_state import (
    MACRO_REGIMES,
    THEME_TAXONOMY,
    read_latest_worldview,
    write_worldview,
    write_worldview_batch,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token cost table
# ---------------------------------------------------------------------------

_TOKEN_COSTS_USD_PER_M: dict[str, dict[str, float]] = {
    "claude-3-5-haiku-20241022": {"in": 0.80, "out": 4.0},
    "claude-haiku-4-5-20251001": {"in": 1.0, "out": 5.0},
    "claude-3-5-sonnet-20241022": {"in": 3.0, "out": 15.0},
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
    "gpt-4o": {"in": 2.5, "out": 10.0},
    "gemini-1.5-flash": {"in": 0.075, "out": 0.30},
    "gemini-2.5-flash": {"in": 0.075, "out": 0.30},
}


def _token_cost(model: str) -> dict[str, float]:
    return _TOKEN_COSTS_USD_PER_M.get(model, {"in": 0.80, "out": 4.0})


# ---------------------------------------------------------------------------
# LLM call helpers (mirrors llm_features.py patterns)
# ---------------------------------------------------------------------------

def _anthropic_call(
    prompt: str,
    model: str,
    api_key: str,
    max_tokens: int = 512,
) -> tuple[dict[str, Any], int, int]:
    """Call Anthropic API. Returns (parsed_json, n_in_tokens, n_out_tokens)."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,  # deterministic enough for classification
    )
    # Find the first TextBlock (ignore ThinkingBlock, ToolUseBlock, etc.)
    text = ""
    for block in response.content:
        if block.type == "text":
            text = block.text.strip()
            break
    if not text:
        logger.warning("no TextBlock in Anthropic response")
        return {}, response.usage.input_tokens, response.usage.output_tokens
    n_in = response.usage.input_tokens
    n_out = response.usage.output_tokens
    try:
        return json.loads(text), n_in, n_out
    except json.JSONDecodeError:
        logger.warning("non-JSON LLM response: %s", text[:200])
        return {}, n_in, n_out


def _gemini_call(
    prompt: str,
    model: str,
    api_key: str,
    max_tokens: int = 512,
) -> tuple[dict[str, Any], int, int]:
    """Call Google Gemini API. Returns (parsed_json, n_in_tokens, n_out_tokens)."""
    import re

    import google.genai as genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "max_output_tokens": max_tokens,
        },
    )
    text = response.text.strip()
    n_in = 0  # Gemini doesn't expose token counts in the same way; estimate
    n_out = len(text.split())

    # Try to extract JSON from markdown fences if present
    json_match = re.search(r"```(?:json)?(.*?)```", text, re.DOTALL)
    if json_match:
        text = json_match.group(1).strip()

    try:
        return json.loads(text), n_in, n_out
    except json.JSONDecodeError:
        logger.warning("non-JSON Gemini response: %s", text[:200])
        return {}, n_in, n_out


def _llm_call(
    prompt: str,
    model: str,
    api_key: str,
    max_tokens: int = 512,
) -> tuple[dict[str, Any], int, int]:
    """Route to the right LLM provider based on model prefix."""
    if model.startswith("claude"):
        return _anthropic_call(prompt, model, api_key, max_tokens)
    elif model.startswith("gemini"):
        return _gemini_call(prompt, model, api_key, max_tokens)
    else:
        # Fallback to Anthropic for gpt-* models (use env var if key differs)
        return _anthropic_call(prompt, model, api_key, max_tokens)


def _record_spend(usd: float, model: str) -> None:
    """Record estimated spend in llm_spend sidecar (shared with llm_features.py)."""
    from signal_engine.features.llm_cache import record_spend, utc_day
    record_spend(usd, day=utc_day())


# ---------------------------------------------------------------------------
# Rolling headline list (per symbol, in DuckDB)
# ---------------------------------------------------------------------------

_ROLLING_SCHEMA = """
CREATE TABLE IF NOT EXISTS worldview_rolling (
    symbol          VARCHAR,
    as_of           TIMESTAMP,
    headline        VARCHAR,
    ingested_at     TIMESTAMP,
    PRIMARY KEY (symbol, as_of, headline)
);
"""


def _ensure_rolling_schema(path: Path) -> None:
    from signal_engine.obs._dbio import ensure_schema
    ensure_schema(path, _ROLLING_SCHEMA)


def _append_rolling_headlines(
    path: Path,
    symbol: str,
    as_of: datetime.datetime,
    headlines: list[str],
) -> None:
    """Append new headlines to the rolling list for a symbol."""
    from signal_engine.obs._dbio import write_with_retry
    _ensure_rolling_schema(path)
    now = datetime.datetime.now(datetime.UTC)
    params = [(symbol, as_of, h, now) for h in headlines]

    def _insert(con):
        con.executemany(
            "INSERT OR IGNORE INTO worldview_rolling VALUES (?, ?, ?, ?)",
            params,
        )
    write_with_retry(path, _insert)


def _read_rolling_headlines(
    path: Path,
    symbol: str,
    max_items: int = 30,
) -> list[str]:
    """Read the most recent N headlines for a symbol."""
    if not path.exists():
        return []
    # Reads can use plain connect, but let's be safe with retry if it's locked by a writer
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute(
            """
            SELECT headline FROM worldview_rolling
            WHERE symbol = ?
            ORDER BY as_of DESC
            LIMIT ?
            """,
            [symbol, max_items],
        ).fetchall()
    return [r[0] for r in rows]


def _compress_rolling_headlines(headlines: list[str], max_lines: int = 30) -> str:
    """Return a newline-separated string of up to max_lines headlines."""
    return "\n".join(headlines[:max_lines])


# ---------------------------------------------------------------------------
# Main builder class
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class WorldviewBuilder:
    """Builds and persists worldview state asynchronously.

    Attributes:
        hourly_model: model for fast sentiment/theme extraction (default: Haiku).
        weekly_model: model for deep macro synthesis (default: Sonnet).
        max_rolling_items: how many headlines to keep in the rolling list (default: 30).
        hourly_runs_before_daily_compress: compress rolling list every N hourly runs.
    """

    hourly_model: str = "claude-3-5-haiku-20241022"
    weekly_model: str = "claude-3-5-sonnet-20241022"
    max_rolling_items: int = 30
    hourly_runs_before_daily_compress: int = 10
    _run_counter: int = 0

    # ---------------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------------

    def _api_key(self) -> str | None:
        return os.environ.get("ANTHROPIC_API_KEY")

    def _spend_capped(self, model: str, est_tokens: int) -> bool:
        """Return True if the daily spend cap would be exceeded by est_tokens."""
        from signal_engine.features.llm_cache import spend_today, utc_day
        s = get_settings()
        spent = spend_today(utc_day())
        cost = _token_cost(model)
        est_usd = (est_tokens / 1_000_000) * cost["in"]
        return spent + est_usd > s.llm.spend_budget.daily_cap_usd

    def _is_macro_model(self, model: str) -> bool:
        """True if this is a deep synthesis model (not a fast Haiku/Flash model)."""
        return model in (
            "claude-3-5-sonnet-20241022",
            "gpt-4o",
        )

    # ---------------------------------------------------------------------------
    # Hourly build: sentiment + theme extraction
    # ---------------------------------------------------------------------------

    def _hourly_prompt(
        self,
        symbol: str,
        headlines: str,
        summary_dense: str,
    ) -> str:
        themes = ", ".join(THEME_TAXONOMY)
        return f"""\
You are a financial narrative analyst. Analyze recent news for {symbol}.

HISTORIC NARRATIVE SUMMARY:
{summary_dense}

RECENT NEWS:
{headlines}

Return a JSON object with these exact fields:
{{
  "sentiment": float in [-1.0, 1.0],     // overall sentiment (-1=very bearish, 1=very bullish)
  "confidence": float in [0.0, 1.0],      // how certain you are (higher = more confident)
  "theme": "THEME_NAME" | "NONE",         // from: {themes}
  "narrative_shift": true | false,        // does this news BREAK the historic narrative?
  "shift_reason": "string"               // brief reason if narrative_shift=true, else ""
}}

Be concise and deterministic. Return only valid JSON."""

    def build_hourly(
        self,
        symbols: list[str],
        *,
        as_of: datetime.datetime,
    ) -> dict[str, Any]:
        """Extract worldview for each symbol from unprocessed news.

        Reads unprocessed news from raw_news, appends headlines to rolling list,
        calls the hourly LLM model to extract (sentiment, theme, narrative_shift),
        and writes to worldview_state.

        Returns a summary dict: {n_processed, n_written, errors}.
        """
        api_key = self._api_key()
        if not api_key:
            logger.info("no ANTHROPIC_API_KEY; skipping hourly worldview build")
            return {"n_processed": 0, "n_written": 0, "errors": ["no API key"]}

        s = get_settings()
        cache_path = s.repo_root / s.llm.cache_path

        self._run_counter += 1
        errors: list[str] = []
        n_written = 0

        for symbol in symbols:
            # 1. Read unprocessed news for this symbol
            news_items = read_unprocessed_news(
                as_of=as_of,
                symbols=[symbol],
                limit=10,
            )
            if not news_items:
                continue

            headlines = [item["headline"] for item in news_items]

            # 2. Append to rolling list
            try:
                _append_rolling_headlines(
                    cache_path, symbol, as_of, headlines
                )
            except Exception as exc:
                logger.warning("could not append rolling headlines for %s: %s", symbol, exc)

            # 3. Read latest worldview for summary_dense
            #    (rolling list read is deferred to daily compress)
            latest = read_latest_worldview(symbol)
            summary_dense = latest.summary_dense if latest else ""

            # 4. Build prompt
            headline_str = "\n".join(f"- {h}" for h in headlines)
            prompt = self._hourly_prompt(symbol, headline_str, summary_dense)

            if self._spend_capped(self.hourly_model, est_tokens=600):
                errors.append(f"{symbol}: spend cap reached")
                continue

            # 5. Call LLM
            try:
                parsed, n_in, n_out = _llm_call(
                    prompt, self.hourly_model, api_key, max_tokens=256
                )
                cost = _token_cost(self.hourly_model)
                usd = (n_in / 1_000_000) * cost["in"] + (n_out / 1_000_000) * cost["out"]
                _record_spend(usd, self.hourly_model)

                sentiment = float(parsed.get("sentiment", 0.0))
                confidence = float(parsed.get("confidence", 0.0))
                theme = str(parsed.get("theme", "NONE"))
                shift = bool(parsed.get("narrative_shift", False))
                shift_reason = str(parsed.get("shift_reason", ""))
                macro_regime = latest.macro_regime if latest else "NEUTRAL"

                if shift:
                    self._record_narrative_audit(
                        symbol=symbol,
                        as_of=as_of,
                        theme=theme,
                        reason=shift_reason,
                        model=self.hourly_model,
                        cache_path=cache_path,
                    )

                write_worldview(
                    symbol=symbol,
                    as_of=as_of,
                    sentiment=sentiment,
                    confidence=confidence,
                    theme=theme,
                    narrative_shift=shift,
                    shift_reason=shift_reason,
                    macro_regime=macro_regime,
                    summary_dense=summary_dense,
                    model=self.hourly_model,
                )
                n_written += 1

            except Exception as exc:
                logger.warning("hourly worldview failed for %s: %s", symbol, exc)
                errors.append(f"{symbol}: {exc}")

        # 6. Trigger daily compress every N hourly runs
        if self._run_counter % self.hourly_runs_before_daily_compress == 0:
            try:
                self.build_daily(symbols=symbols, as_of=as_of)
            except Exception as exc:
                logger.warning("daily worldview compress failed: %s", exc)

        return {
            "n_processed": len(symbols),
            "n_written": n_written,
            "errors": errors,
        }

    def _record_narrative_audit(
        self,
        symbol: str,
        as_of: datetime.datetime,
        theme: str,
        reason: str,
        model: str,
        cache_path: Path,
    ):
        """Log narrative shift events for manual audit."""
        from signal_engine.obs._dbio import ensure_schema, write_with_retry
        ensure_schema(
            cache_path,
            "CREATE TABLE IF NOT EXISTS narrative_audit ("
            "ts TIMESTAMP, symbol VARCHAR, theme VARCHAR, reason VARCHAR, model VARCHAR"
            ");"
        )
        write_with_retry(
            cache_path,
            lambda con: con.execute(
                "INSERT INTO narrative_audit VALUES (?, ?, ?, ?, ?)",
                [as_of, symbol, theme, reason, model]
            )
        )

    # ---------------------------------------------------------------------------
    # Daily build: compress rolling list → update summary_dense
    # ---------------------------------------------------------------------------

    def _daily_prompt(
        self,
        symbol: str,
        dense_paragraph: str,
        new_headlines: str,
    ) -> str:
        return f"""\
You are a financial narrative historian. Update the historic narrative summary for {symbol}.

CURRENT DENSE SUMMARY:
{dense_paragraph or "[No prior summary — establish baseline narrative]"}

RECENT HEADLINES (since last synthesis):
{new_headlines}

Task: Produce an updated 3-5 sentence dense narrative summary that captures the current
state of the market narrative for {symbol}, integrating both the historic context and
the new headlines.  Be factual and concise.  Do NOT use filler phrases.
Return a JSON object: {{"summary": "updated dense paragraph (3-5 sentences)"}}"""

    def build_daily(
        self,
        symbols: list[str],
        *,
        as_of: datetime.datetime,
    ) -> dict[str, Any]:
        """Compress rolling headline list into a fresh dense paragraph.

        Reads the rolling headlines for each symbol, calls the weekly model to
        synthesize a new dense paragraph (updating summary_dense in worldview_state),
        and clears the rolling list.

        Returns a summary dict: {n_processed, n_written, errors}.
        """
        api_key = self._api_key()
        if not api_key:
            return {"n_processed": 0, "n_written": 0, "errors": ["no API key"]}

        s = get_settings()
        cache_path = s.repo_root / s.llm.cache_path

        errors: list[str] = []
        n_written = 0

        for symbol in symbols:
            rolling = _read_rolling_headlines(
                cache_path, symbol, self.max_rolling_items
            )
            if len(rolling) < 3:
                # Not enough headlines yet to justify a compress
                continue

            latest = read_latest_worldview(symbol)
            current_dense = latest.summary_dense if latest else ""
            headline_str = _compress_rolling_headlines(rolling)
            prompt = self._daily_prompt(symbol, current_dense, headline_str)

            if self._spend_capped(self.weekly_model, est_tokens=800):
                errors.append(f"{symbol}: spend cap reached on daily compress")
                continue

            try:
                parsed, n_in, n_out = _llm_call(
                    prompt, self.weekly_model, api_key, max_tokens=256
                )
                cost = _token_cost(self.weekly_model)
                usd = (n_in / 1_000_000) * cost["in"] + (n_out / 1_000_000) * cost["out"]
                _record_spend(usd, self.weekly_model)

                new_dense = str(parsed.get("summary", current_dense))

                # Re-write the latest worldview row with the updated dense paragraph
                # (keep all other fields from the latest row)
                if latest:
                    write_worldview(
                        symbol=symbol,
                        as_of=latest.as_of,
                        sentiment=latest.sentiment,
                        confidence=latest.confidence,
                        theme=latest.theme,
                        narrative_shift=latest.narrative_shift,
                        shift_reason=latest.shift_reason,
                        macro_regime=latest.macro_regime,
                        summary_dense=new_dense,
                        model=f"{self.weekly_model}:daily_compress",
                    )
                n_written += 1

                # Clear the rolling list after successful compress
                if cache_path.exists():
                    from signal_engine.obs._dbio import write_with_retry

                    def _delete_sym(con, _sym=symbol):  # noqa: B023
                        con.execute(
                            "DELETE FROM worldview_rolling WHERE symbol = ?",
                            [_sym],
                        )

                    write_with_retry(cache_path, _delete_sym)

            except Exception as exc:
                logger.warning("daily worldview compress failed for %s: %s", symbol, exc)
                errors.append(f"{symbol}: {exc}")

        return {
            "n_processed": len(symbols),
            "n_written": n_written,
            "errors": errors,
        }

    # ---------------------------------------------------------------------------
    # Weekly build: deep macro regime synthesis
    # ---------------------------------------------------------------------------

    def _weekly_prompt(
        self,
        scope_dense_paragraphs: dict[str, str],
        scope_themes: dict[str, str],
    ) -> str:
        # Cap paragraph length to prevent runaway context window as scopes expand
        scope_text = "\n".join(
            f"[{scope}] {para[:500] + '...' if len(para) > 500 else para}"
            for scope, para in scope_dense_paragraphs.items()
        )
        themes_text = "\n".join(
            f"[{scope}] {theme}" for scope, theme in scope_themes.items()
        )
        regimes = ", ".join(MACRO_REGIMES)
        return f"""\
You are a macro strategist synthesizing the global market worldview.

SCOPE NARRATIVES:
{scope_text}

CURRENT THEMES BY SCOPE:
{themes_text}

Return a JSON object:
{{
  "macro_regime": "{regimes}",  // dominant global regime
  "sector_paradigms": [
    {{
      "scope": "scope_name",
      "regime": "RISK_ON | RISK_OFF | NEUTRAL",
      "dominant_theme": "THEME_NAME",
      "paradigm_shift": true | false
    }}
  ]
}}

paradigm_shift = true if this scope is undergoing a structural break from prior trends.
Return only valid JSON."""

    def build_weekly(
        self,
        scopes: dict[str, list[str]],
        *,
        as_of: datetime.datetime,
    ) -> dict[str, Any]:
        """Deep macro synthesis: determine RISK_ON/OFF/NEUTRAL per scope.

        Reads the dense paragraph and latest theme for each scope, calls the
        weekly heavy model, and updates macro_regime in worldview_state for
        all symbols in each scope.

        Returns a summary dict: {n_scopes_updated, errors}.
        """
        api_key = self._api_key()
        if not api_key:
            return {"n_scopes_updated": 0, "errors": ["no API key"]}

        from signal_engine.data.ingest.worldview_state import read_worldview

        errors: list[str] = []
        n_scopes = 0

        # Collect dense paragraphs and dominant themes per scope
        scope_dense: dict[str, str] = {}
        scope_themes: dict[str, str] = {}
        for scope, symbols in scopes.items():
            worldviews = read_worldview(symbols, as_of)
            if worldviews:
                # Use the first symbol's worldview as the scope representative
                rep = worldviews[0]
                scope_dense[scope] = rep.summary_dense
                scope_themes[scope] = rep.theme

        if not scope_dense:
            return {"n_scopes_updated": 0, "errors": ["no worldview data yet"]}

        prompt = self._weekly_prompt(scope_dense, scope_themes)

        if self._spend_capped(self.weekly_model, est_tokens=1200):
            return {"n_scopes_updated": 0, "errors": ["spend cap reached on weekly synthesis"]}

        try:
            parsed, n_in, n_out = _llm_call(
                prompt, self.weekly_model, api_key, max_tokens=512
            )
            cost = _token_cost(self.weekly_model)
            usd = (n_in / 1_000_000) * cost["in"] + (n_out / 1_000_000) * cost["out"]
            _record_spend(usd, self.weekly_model)

            global_regime = str(parsed.get("macro_regime", "NEUTRAL"))
            if global_regime not in MACRO_REGIMES:
                global_regime = "NEUTRAL"

            sector_paradigms = parsed.get("sector_paradigms", [])
            paradigm_by_scope = {
                p["scope"]: p for p in sector_paradigms
                if isinstance(p, dict) and "scope" in p
            }

            # Update macro_regime for all symbols in each scope
            rows_to_write: list[dict[str, Any]] = []
            for scope, symbols in scopes.items():
                paradigm = paradigm_by_scope.get(scope, {})
                scope_regime = paradigm.get("regime", global_regime)
                if scope_regime not in MACRO_REGIMES:
                    scope_regime = global_regime

                for sym in symbols:
                    latest = read_latest_worldview(sym)
                    rows_to_write.append({
                        "symbol": sym,
                        "as_of": as_of,
                        "sentiment": latest.sentiment if latest else 0.0,
                        "confidence": latest.confidence if latest else 0.0,
                        "theme": latest.theme if latest else "NONE",
                        "narrative_shift": latest.narrative_shift if latest else False,
                        "shift_reason": latest.shift_reason if latest else "",
                        "macro_regime": scope_regime,
                        "summary_dense": latest.summary_dense if latest else "",
                        "model": f"{self.weekly_model}:weekly_synthesis",
                    })

            write_worldview_batch(rows_to_write)
            n_scopes = len(scopes)
            logger.info(
                "weekly worldview synthesis: regime=%s, %d scopes updated",
                global_regime, n_scopes,
            )

        except Exception as exc:
            logger.error("weekly worldview synthesis failed: %s", exc, exc_info=True)
            errors.append(str(exc))

        return {"n_scopes_updated": n_scopes, "errors": errors}
