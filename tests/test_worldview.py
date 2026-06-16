"""Regression tests for the Worldview system (docs/WORLDVIEW_IMPLEMENTATION_PLAN.md).

Tests cover:
    - worldview_state schema and idempotent write/read
    - read_worldview point-in-time enforcement
    - WorldviewRow field validation (theme, regime)
    - worldview_builder hourly/daily/weekly build (mocked LLM)
    - read_worldview helpers (is_risk_on, theme_aligned, regime_multiplier)
    - integration: worldview fields appear in strategy row dict

These tests MUST NOT break if worldview data is absent (graceful absence contract).
"""

from __future__ import annotations

import datetime
import pathlib
from collections.abc import Generator
from unittest.mock import patch

import pytest

import signal_engine.data.ingest.worldview_state as wv_state
from signal_engine.agents.worldview_builder import WorldviewBuilder
from signal_engine.data.ingest.worldview_state import (
    WorldviewRow,
    read_regime_per_scope,
    read_worldview,
    write_worldview,
    write_worldview_batch,
)
from signal_engine.features.read_worldview import (
    enrich_frame_with_worldview,
    is_narrative_shift,
    is_risk_off,
    is_risk_on,
    regime_multiplier,
    theme_aligned,
    worldview_for_symbol,
    worldview_for_symbols,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_cache(tmp_path: pathlib.Path) -> Generator[pathlib.Path, None, None]:
    """Point worldview_state at a temp DuckDB file for the lifetime of the test."""
    cache = tmp_path / "llm_features.duckdb"
    with patch.object(wv_state, "_cache_path", return_value=cache):
        yield cache


@pytest.fixture
def wv_row() -> WorldviewRow:
    return WorldviewRow(
        symbol="BTC/USDT",
        as_of=datetime.datetime(2025, 6, 1, 12, 0, tzinfo=datetime.UTC),
        sentiment=0.7,
        confidence=0.85,
        theme="AI_BOOM",
        narrative_shift=True,
        shift_reason="Unexpected dovish Fed commentary",
        macro_regime="RISK_ON",
        summary_dense="Crypto markets benefiting from AI-driven risk appetite.",
        model="claude-3-5-haiku-20241022",
        updated_at=datetime.datetime(2025, 6, 1, 12, 0, tzinfo=datetime.UTC),
    )


# ---------------------------------------------------------------------------
# Schema / Write / Read
# ---------------------------------------------------------------------------

class TestWorldviewStateSchema:
    def test_write_and_read_roundtrip(
        self, tmp_cache: pathlib.Path, wv_row: WorldviewRow
    ):
        write_worldview(
            symbol=wv_row.symbol,
            as_of=wv_row.as_of,
            sentiment=wv_row.sentiment,
            confidence=wv_row.confidence,
            theme=wv_row.theme,
            narrative_shift=wv_row.narrative_shift,
            shift_reason=wv_row.shift_reason,
            macro_regime=wv_row.macro_regime,
            summary_dense=wv_row.summary_dense,
            model=wv_row.model,
        )
        rows = read_worldview([wv_row.symbol], wv_row.as_of)
        assert len(rows) == 1
        r = rows[0]
        assert r.symbol == "BTC/USDT"
        assert r.sentiment == 0.7
        assert r.confidence == 0.85
        assert r.theme == "AI_BOOM"
        assert r.narrative_shift is True
        assert r.shift_reason == "Unexpected dovish Fed commentary"
        assert r.macro_regime == "RISK_ON"

    def test_write_idempotent_last_write_wins(
        self, tmp_cache: pathlib.Path, wv_row: WorldviewRow
    ):
        write_worldview(
            symbol=wv_row.symbol,
            as_of=wv_row.as_of,
            sentiment=0.7,
            confidence=0.85,
            theme="AI_BOOM",
            macro_regime="RISK_ON",
            model="haiku",
        )
        # Overwrite with new values
        write_worldview(
            symbol=wv_row.symbol,
            as_of=wv_row.as_of,
            sentiment=-0.3,
            confidence=0.5,
            theme="RATE_HIKE",
            macro_regime="RISK_OFF",
            model="haiku",
        )
        rows = read_worldview([wv_row.symbol], wv_row.as_of)
        assert len(rows) == 1
        r = rows[0]
        assert r.sentiment == -0.3
        assert r.theme == "RATE_HIKE"
        assert r.macro_regime == "RISK_OFF"

    def test_batch_write(self, tmp_cache: pathlib.Path):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        rows = [
            {
                "symbol": "BTC/USDT",
                "as_of": now,
                "sentiment": 0.5,
                "confidence": 0.8,
                "theme": "AI_BOOM",
                "narrative_shift": False,
                "macro_regime": "RISK_ON",
                "model": "haiku",
            },
            {
                "symbol": "ETH/USDT",
                "as_of": now,
                "sentiment": -0.2,
                "confidence": 0.6,
                "theme": "RATE_HIKE",
                "narrative_shift": True,
                "macro_regime": "RISK_OFF",
                "model": "haiku",
            },
        ]
        n = write_worldview_batch(rows)
        assert n == 2

        result = read_worldview(["BTC/USDT", "ETH/USDT"], now)
        assert len(result) == 2
        by_sym = {r.symbol: r for r in result}
        assert by_sym["BTC/USDT"].sentiment == 0.5
        assert by_sym["ETH/USDT"].theme == "RATE_HIKE"

    def test_point_in_time_no_future_peek(self, tmp_cache: pathlib.Path):
        past = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        future = datetime.datetime(2025, 6, 2, tzinfo=datetime.UTC)

        write_worldview(
            symbol="BTC/USDT",
            as_of=future,
            sentiment=0.9,
            confidence=0.95,
            theme="AI_BOOM",
            macro_regime="RISK_ON",
            model="haiku",
        )

        # Querying at past time must not see future row
        rows = read_worldview(["BTC/USDT"], past)
        assert len(rows) == 0

        # Querying at future time must see the row
        rows = read_worldview(["BTC/USDT"], future)
        assert len(rows) == 1
        assert rows[0].sentiment == 0.9

    def test_read_worldview_empty_db(self, tmp_cache: pathlib.Path):
        rows = read_worldview(["BTC/USDT"], datetime.datetime.now(datetime.UTC))
        assert rows == []

    def test_read_worldview_unknown_symbol(self, tmp_cache: pathlib.Path, wv_row: WorldviewRow):
        write_worldview(
            symbol=wv_row.symbol,
            as_of=wv_row.as_of,
            sentiment=0.7,
            confidence=0.85,
            theme="AI_BOOM",
            macro_regime="RISK_ON",
            model="haiku",
        )
        rows = read_worldview(["UNKNOWN/SYMBOL"], wv_row.as_of)
        assert rows == []


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestWorldviewRowValidation:
    def test_validate_theme_unknown_defaults_to_none(self):
        assert WorldviewRow.validate_theme("UNKNOWN_THEME") == "NONE"

    def test_validate_theme_known_passthrough(self):
        assert WorldviewRow.validate_theme("RATE_HIKE") == "RATE_HIKE"

    def test_validate_regime_unknown_defaults_to_neutral(self):
        assert WorldviewRow.validate_regime("INVALID") == "NEUTRAL"

    def test_validate_regime_known_passthrough(self):
        assert WorldviewRow.validate_regime("RISK_OFF") == "RISK_OFF"


# ---------------------------------------------------------------------------
# read_regime_per_scope
# ---------------------------------------------------------------------------

class TestReadRegimePerScope:
    def test_returns_neutral_when_no_worldview_data(self, tmp_cache: pathlib.Path):
        scopes = {"crypto": ["BTC/USDT", "ETH/USDT"]}
        regimes = read_regime_per_scope(scopes, datetime.datetime.now(datetime.UTC))
        assert regimes == {"crypto": "NEUTRAL"}

    def test_returns_regime_from_symbol(self, tmp_cache: pathlib.Path):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        write_worldview(
            symbol="BTC/USDT",
            as_of=now,
            sentiment=0.5,
            confidence=0.8,
            theme="AI_BOOM",
            macro_regime="RISK_ON",
            model="haiku",
        )
        scopes = {"crypto": ["BTC/USDT", "ETH/USDT"]}
        regimes = read_regime_per_scope(scopes, now)
        assert regimes == {"crypto": "RISK_ON"}


# ---------------------------------------------------------------------------
# read_worldview helpers
# ---------------------------------------------------------------------------

class TestWorldviewHelpers:
    def test_is_risk_on(self):
        assert is_risk_on("RISK_ON") is True
        assert is_risk_on("RISK_OFF") is False
        assert is_risk_on("NEUTRAL") is False

    def test_is_risk_off(self):
        assert is_risk_off("RISK_OFF") is True
        assert is_risk_off("RISK_ON") is False

    def test_is_narrative_shift(self):
        # Explicit flag
        assert is_narrative_shift("NONE", True) is True
        # Theme-based
        assert is_narrative_shift("MACRO_SHOCK", False) is True
        assert is_narrative_shift("GEOPOLITICS", False) is True
        assert is_narrative_shift("SECTOR_ROTATION", False) is True
        # Not a shift
        assert is_narrative_shift("AI_BOOM", False) is False

    def test_theme_aligned_positive_signal(self):
        assert theme_aligned("AI_BOOM", 1.0) is True
        assert theme_aligned("RATE_CUT", 1.0) is True
        assert theme_aligned("EARNINGS_BLOWOUT", 1.0) is True
        assert theme_aligned("RATE_HIKE", 1.0) is False
        assert theme_aligned("REGULATORY_FEAR", 1.0) is False
        assert theme_aligned("AI_BOOM", 0.0) is False

    def test_theme_aligned_negative_signal(self):
        assert theme_aligned("RATE_HIKE", -1.0) is True
        assert theme_aligned("INFLATION", -1.0) is True
        assert theme_aligned("AI_BOOM", -1.0) is False

    def test_regime_multiplier(self):
        assert regime_multiplier("RISK_ON") == pytest.approx(1.25)
        assert regime_multiplier("RISK_OFF") == pytest.approx(0.75)
        assert regime_multiplier("NEUTRAL") == pytest.approx(1.0)
        assert regime_multiplier("UNKNOWN") == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# worldview_for_symbol / worldview_for_symbols
# ---------------------------------------------------------------------------

class TestWorldviewForSymbol:
    def test_returns_defaults_when_no_data(self, tmp_cache: pathlib.Path):
        wv = worldview_for_symbol("BTC/USDT", datetime.datetime.now(datetime.UTC))
        assert wv["wv_theme"] == "NONE"
        assert wv["wv_regime"] == "NEUTRAL"
        assert wv["wv_sentiment"] == 0.0
        assert wv["wv_confidence"] == 0.0
        assert wv["wv_shift"] is False

    def test_returns_worldview_when_data_exists(self, tmp_cache: pathlib.Path):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        write_worldview(
            symbol="BTC/USDT",
            as_of=now,
            sentiment=0.7,
            confidence=0.85,
            theme="AI_BOOM",
            narrative_shift=True,
            shift_reason="Unexpected pivot",
            macro_regime="RISK_ON",
            summary_dense="Test paragraph.",
            model="haiku",
        )
        wv = worldview_for_symbol("BTC/USDT", now)
        assert wv["wv_sentiment"] == 0.7
        assert wv["wv_confidence"] == 0.85
        assert wv["wv_theme"] == "AI_BOOM"
        assert wv["wv_shift"] is True
        assert wv["wv_shift_reason"] == "Unexpected pivot"
        assert wv["wv_regime"] == "RISK_ON"
        assert wv["wv_summary"] == "Test paragraph."

    def test_worldview_for_symbols_mixed(self, tmp_cache: pathlib.Path):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        write_worldview(
            symbol="BTC/USDT",
            as_of=now,
            sentiment=0.7,
            confidence=0.8,
            theme="AI_BOOM",
            macro_regime="RISK_ON",
            model="haiku",
        )
        # ETH/USDT has no worldview row
        result = worldview_for_symbols(["BTC/USDT", "ETH/USDT"], now)
        assert result["BTC/USDT"]["wv_sentiment"] == 0.7
        assert result["ETH/USDT"]["wv_theme"] == "NONE"

    def test_worldview_for_symbols_empty(self, tmp_cache: pathlib.Path):
        result = worldview_for_symbols([], datetime.datetime.now(datetime.UTC))
        assert result == {}


# ---------------------------------------------------------------------------
# worldview_builder
# ---------------------------------------------------------------------------

class TestWorldviewBuilder:
    @pytest.fixture
    def mock_llm_response(self) -> dict:
        return {
            "sentiment": 0.65,
            "confidence": 0.78,
            "theme": "AI_BOOM",
            "narrative_shift": True,
            "shift_reason": "Unexpected Fed pivot",
        }

    def test_build_hourly_calls_llm_and_writes(
        self,
        tmp_cache: pathlib.Path,
        tmp_path: pathlib.Path,
        mock_llm_response: dict,
    ):
        now = datetime.datetime(2025, 6, 1, 12, 0, tzinfo=datetime.UTC)
        news_items = [
            {
                "id": "test:1",
                "symbol": "BTC/USDT",
                "timestamp_utc": now,
                "as_of": now,
                "headline": "Bitcoin surges on AI optimism",
                "body": "Full article.",
                "source": "simulated",
            }
        ]

        # worldview_builder uses s.repo_root / s.llm.cache_path directly,
        # so we must patch the settings object to redirect all paths.
        mock_settings = type("M", (), {
            "repo_root": tmp_path,
            "llm": type("L", (), {"cache_path": "llm_features.duckdb"})(),
        })()

        with (
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
            patch(
                "signal_engine.agents.worldview_builder.read_unprocessed_news",
                return_value=news_items,
            ),
            patch(
                "signal_engine.agents.worldview_builder._llm_call",
                return_value=(mock_llm_response, 100, 50),
            ),
            patch(
                "signal_engine.agents.worldview_builder._record_spend",
            ),
            patch(
                "signal_engine.agents.worldview_builder.get_settings",
                return_value=mock_settings,
            ),
            patch.object(WorldviewBuilder, "_spend_capped", return_value=False),
        ):
            builder = WorldviewBuilder()
            result = builder.build_hourly(symbols=["BTC/USDT"], as_of=now)

            assert result["n_processed"] == 1
            assert result["n_written"] == 1
            assert result["errors"] == []

            # Verify the worldview row was written (inside patch context so _cache_path is correct)
            rows = read_worldview(["BTC/USDT"], now)
            assert len(rows) == 1
            assert rows[0].sentiment == 0.65
            assert rows[0].theme == "AI_BOOM"
            assert rows[0].narrative_shift is True

    def test_build_hourly_skips_when_no_api_key(self, tmp_cache: pathlib.Path):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        with patch.dict("os.environ", {}, clear=True):
            builder = WorldviewBuilder()
            result = builder.build_hourly(symbols=["BTC/USDT"], as_of=now)
        assert result["n_processed"] == 0
        assert "no API key" in result["errors"]

    def test_build_hourly_unknown_theme_defaults_to_none(
        self, tmp_cache: pathlib.Path, tmp_path: pathlib.Path
    ):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        llm_response = {
            "sentiment": 0.5,
            "confidence": 0.7,
            "theme": "TOTALLY_MADE_UP_THEME",
            "narrative_shift": False,
            "shift_reason": "",
        }
        mock_settings = type("M", (), {
            "repo_root": tmp_path,
            "llm": type("L", (), {"cache_path": "llm_features.duckdb"})(),
        })()
        with (
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
            patch(
                "signal_engine.agents.worldview_builder.read_unprocessed_news",
                return_value=[{
                    "id": "x", "symbol": "BTC/USDT", "timestamp_utc": now,
                    "as_of": now, "headline": "Test", "body": "", "source": "sim",
                }],
            ),
            patch(
                "signal_engine.agents.worldview_builder._llm_call",
                return_value=(llm_response, 100, 50),
            ),
            patch(
                "signal_engine.agents.worldview_builder._record_spend",
            ),
            patch(
                "signal_engine.agents.worldview_builder.get_settings",
                return_value=mock_settings,
            ),
            patch.object(WorldviewBuilder, "_spend_capped", return_value=False),
        ):
            builder = WorldviewBuilder()
            result = builder.build_hourly(symbols=["BTC/USDT"], as_of=now)

            assert result["n_written"] == 1
            rows = read_worldview(["BTC/USDT"], now)
            assert rows[0].theme == "NONE"

    def test_build_weekly_synthesizes_regime(self, tmp_cache: pathlib.Path, tmp_path: pathlib.Path):
        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)

        write_worldview(
            symbol="BTC/USDT",
            as_of=now,
            sentiment=0.5,
            confidence=0.8,
            theme="AI_BOOM",
            macro_regime="NEUTRAL",
            summary_dense="Prior narrative context.",
            model="haiku",
        )

        weekly_response = {
            "macro_regime": "RISK_ON",
            "sector_paradigms": [
                {
                    "scope": "crypto",
                    "regime": "RISK_ON",
                    "dominant_theme": "AI_BOOM",
                    "paradigm_shift": True,
                }
            ],
        }

        mock_settings = type("M", (), {
            "repo_root": tmp_path,
            "llm": type("L", (), {"cache_path": "llm_features.duckdb"})(),
        })()
        with (
            patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
            patch(
                "signal_engine.agents.worldview_builder._llm_call",
                return_value=(weekly_response, 200, 100),
            ),
            patch(
                "signal_engine.agents.worldview_builder._record_spend",
            ),
            patch(
                "signal_engine.agents.worldview_builder.get_settings",
                return_value=mock_settings,
            ),
            patch.object(WorldviewBuilder, "_spend_capped", return_value=False),
        ):
            builder = WorldviewBuilder()
            result = builder.build_weekly(
                scopes={"crypto": ["BTC/USDT", "ETH/USDT"]},
                as_of=now,
            )

            assert result["n_scopes_updated"] == 1
            rows = read_worldview(["BTC/USDT"], now)
            assert len(rows) == 1
            assert rows[0].macro_regime == "RISK_ON"


# ---------------------------------------------------------------------------
# enrich_frame_with_worldview
# ---------------------------------------------------------------------------

class TestEnrichFrameWithWorldview:
    def test_joins_worldview_onto_dataframe(self, tmp_cache: pathlib.Path):
        import polars as pl

        now = datetime.datetime(2025, 6, 1, tzinfo=datetime.UTC)
        df = pl.DataFrame({
            "symbol": ["BTC/USDT", "ETH/USDT"],
            "close": [70000.0, 3500.0],
            "timestamp_utc": [now, now],
        })

        write_worldview(
            symbol="BTC/USDT",
            as_of=now,
            sentiment=0.7,
            confidence=0.85,
            theme="AI_BOOM",
            narrative_shift=True,
            macro_regime="RISK_ON",
            model="haiku",
        )
        enriched = enrich_frame_with_worldview(df, now)

        assert "wv_sentiment" in enriched.columns
        assert "wv_theme" in enriched.columns
        assert "wv_shift" in enriched.columns

        btc_row = enriched.filter(pl.col("symbol") == "BTC/USDT").to_dicts()[0]
        assert btc_row["wv_sentiment"] == 0.7
        assert btc_row["wv_theme"] == "AI_BOOM"
        assert btc_row["wv_shift"] is True

        eth_row = enriched.filter(pl.col("symbol") == "ETH/USDT").to_dicts()[0]
        assert eth_row["wv_theme"] == "NONE"

    def test_enrich_empty_frame(self, tmp_cache: pathlib.Path):
        import polars as pl
        df = pl.DataFrame({"symbol": [], "close": [], "timestamp_utc": []})
        enriched = enrich_frame_with_worldview(
            df, datetime.datetime.now(datetime.UTC)
        )
        assert "wv_sentiment" in enriched.columns
        assert enriched.height == 0
