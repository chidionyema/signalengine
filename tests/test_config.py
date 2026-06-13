"""Config loads and validates against the committed config.yaml."""

from __future__ import annotations

from signal_engine.config import get_settings


def test_settings_load() -> None:
    s = get_settings()
    assert s.universe.start_with == "crypto"
    assert "BTC/USDT" in s.universe.instruments
    # The multiple-testing defence: we score on deflated Sharpe, never raw.
    assert s.validation.metric == "deflated_sharpe"
    # Numeric core stays deterministic — LLMs only in ingestion/research.
    assert set(s.llm.used_in) <= {"ingestion", "research"}
