"""Tests for macro indicator data ingestion.

Verifies the fundamental data source can be imported and its metadata is correct.
Live network tests are skipped (CI-safe).
"""

from __future__ import annotations


def test_macro_indicators_module_imports():
    """The yfinance_indicators module must be importable without errors."""
    from signal_engine.data.ingest import yfinance_indicators

    assert hasattr(yfinance_indicators, "ingest_macro_indicators")
    assert hasattr(yfinance_indicators, "get_indicator_description")
    assert hasattr(yfinance_indicators, "_MACRO_INDICATORS")


def test_macro_indicator_descriptions():
    """All canonical macro indicators must have descriptions."""
    from signal_engine.data.ingest.yfinance_indicators import (
        _MACRO_INDICATORS,
        get_indicator_description,
    )

    assert len(_MACRO_INDICATORS) >= 4, (
        f"Expected at least 4 macro indicators, got {len(_MACRO_INDICATORS)}"
    )

    for sym, desc in _MACRO_INDICATORS.items():
        assert isinstance(desc, str) and len(desc) > 20, (
            f"Indicator {sym} description too short: {desc!r}"
        )
        retrieved = get_indicator_description(sym)
        assert retrieved == desc, (
            f"get_indicator_description mismatch for {sym}"
        )

    # Unknown symbol returns a sane default
    unknown = get_indicator_description("BOGUS")
    assert isinstance(unknown, str) and len(unknown) > 0


def test_ingest_signature():
    """ingest_macro_indicators must accept optional symbol filtering."""
    import inspect

    from signal_engine.data.ingest.yfinance_indicators import ingest_macro_indicators
    sig = inspect.signature(ingest_macro_indicators)
    params = list(sig.parameters.keys())
    assert "symbols" in params, "ingest_macro_indicators must accept symbols kwarg"
    assert "start_date" in params
    assert "bar" in params
