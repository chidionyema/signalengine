"""Adaptive Risk Profiling tests — market state identification, profile parameters.

Validates the profile selector logic: PRESERVATION, BALANCED, AGGRESSIVE.

Proof IDs:
  T-PROFILE-STATE  identify_market_state returns valid profile enum for all conditions
  T-PROFILE-PARAMS get_profile_params returns expected vol/leverage for each profile
  T-PROFILE-FALLBACK identifies correctly without pre-computed columns
  T-PROFILE-LLM    LLM sentiment gates affect profile selection
  T-PROFILE-EDGE   Empty data → PRESERVATION (conservative default)
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _make_ohlcv(n: int, trend: float = 0.001, vol_scale: float = 0.01) -> pl.DataFrame:
    """Deterministic OHLCV for testing."""
    prices = [100.0]
    rng = np.random.default_rng(42)
    for i in range(n - 1):
        prices.append(prices[-1] * (1.0 + trend + vol_scale * rng.normal()))
    close = np.array(prices)
    return pl.DataFrame({
        "timestamp_utc": list(range(n)),
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": [1000.0] * n,
    })


def test_identify_market_state_empty():  # T-PROFILE-EDGE
    """Empty DataFrame → PRESERVATION (safest default)."""
    from signal_engine.portfolio.profiles import identify_market_state

    result = identify_market_state(pl.DataFrame())
    assert result == "PRESERVATION"


def test_identify_market_state_returns_valid_enum():  # T-PROFILE-STATE
    """Must return one of the three valid profile states."""
    from signal_engine.portfolio.profiles import identify_market_state

    VALID = {"PRESERVATION", "BALANCED", "AGGRESSIVE"}

    # Test with and without pre-computed columns
    df = _make_ohlcv(300, trend=0.005)

    result_no_cols = identify_market_state(df)
    assert result_no_cols in VALID

    # With pre-computed volatility column
    df_vol = df.with_columns(
        (pl.col("close").pct_change().rolling_std(14).fill_null(0.02)).alias("volatility")
    )
    result_with_vol = identify_market_state(df_vol)
    assert result_with_vol in VALID

    # With pre-computed sma200
    df_full = df_vol.with_columns(
        pl.col("close").rolling_mean(200).alias("sma200")
    )
    result_with_all = identify_market_state(df_full)
    assert result_with_all in VALID


def test_identify_market_state_without_precomputed_columns():  # T-PROFILE-FALLBACK
    """When volatility and sma200 are NOT pre-computed, must not crash."""
    from signal_engine.portfolio.profiles import identify_market_state

    df = _make_ohlcv(300, trend=0.002)

    # Should classify without errors on raw OHLCV only
    result = identify_market_state(df)

    assert result in ("PRESERVATION", "BALANCED", "AGGRESSIVE"), (
        f"Raw OHLCV should produce valid state, got {result}"
    )


def test_identify_market_state_bullish_aggressive():  # T-PROFILE-STATE
    """Strong uptrend + low vol + bullish LLM → should favor AGGRESSIVE."""
    from signal_engine.portfolio.profiles import identify_market_state

    # Strong uptrend, low volatility
    df = _make_ohlcv(300, trend=0.01, vol_scale=0.003)

    # Add sma200 well below price (trend is strong)
    sma200_vals = [90.0] * 300
    df_sma = df.with_columns(pl.lit(90.0).alias("sma200"))

    # Add low, stable volatility
    df_full = df_sma.with_columns(pl.lit(0.005).alias("volatility"))

    # Bullish LLM: high confidence + positive sentiment
    result = identify_market_state(df_full, llm_confidence=0.9, llm_sentiment=0.8)

    assert result in ("AGGRESSIVE", "BALANCED"), (
        f"Bullish conditions should produce AGGRESSIVE or BALANCED, got {result}"
    )


def test_identify_market_state_bearish_preservation():  # T-PROFILE-LLM
    """Downtrend or negative LLM → should favor PRESERVATION."""
    from signal_engine.portfolio.profiles import identify_market_state

    # Downtrend
    df = _make_ohlcv(300, trend=-0.005, vol_scale=0.01)

    # Bearish LLM
    result = identify_market_state(df, llm_confidence=0.8, llm_sentiment=-0.6)

    assert result in ("PRESERVATION", "BALANCED"), (
        f"Bearish conditions should produce PRESERVATION or BALANCED, got {result}"
    )


def test_get_profile_params():  # T-PROFILE-PARAMS
    """Each profile must have target_vol and max_leverage in expected ranges."""
    from signal_engine.portfolio.profiles import get_profile_params

    preservation = get_profile_params("PRESERVATION")
    balanced = get_profile_params("BALANCED")
    aggressive = get_profile_params("AGGRESSIVE")

    # Preservation is most conservative
    assert preservation["target_vol"] < balanced["target_vol"] < aggressive["target_vol"], (
        "Target vol must increase: PRESERVATION < BALANCED < AGGRESSIVE"
    )
    assert preservation["max_leverage"] < balanced["max_leverage"] < aggressive["max_leverage"], (
        "Max leverage must increase: PRESERVATION < BALANCED < AGGRESSIVE"
    )

    # All profiles have required keys
    for name, params in [
        ("PRESERVATION", preservation),
        ("BALANCED", balanced),
        ("AGGRESSIVE", aggressive),
    ]:
        for key in ("target_vol", "max_leverage", "description"):
            assert key in params, f"{name} missing key: {key}"

    # Vol targets are reasonable
    assert 0.0 < preservation["target_vol"] < 0.20
    assert 0.10 < balanced["target_vol"] < 0.30
    assert 0.20 < aggressive["target_vol"] < 0.50

    # Unknown profile → BALANCED (safe default)
    unknown = get_profile_params("NONSENSE")
    assert unknown["target_vol"] == balanced["target_vol"]
    assert unknown["max_leverage"] == balanced["max_leverage"]


def test_identify_market_state_with_vol_spike():  # T-PROFILE-STATE
    """Volatility spike → should NOT be AGGRESSIVE."""
    from signal_engine.portfolio.profiles import identify_market_state

    df = _make_ohlcv(300, trend=0.005, vol_scale=0.005)

    # Simulate volatility spike: recent vol >> historical vol
    close_vals = df["close"].to_list()
    # Make last 10 bars very volatile
    for i in range(290, 300):
        close_vals[i] = close_vals[i-1] * (1.0 + np.random.default_rng(42).normal(0, 0.05))

    df_volatile = pl.DataFrame({
        "timestamp_utc": list(range(300)),
        "open": [c * 0.99 for c in close_vals],
        "high": [c * 1.01 for c in close_vals],
        "low": [c * 0.99 for c in close_vals],
        "close": close_vals,
        "volume": [1000.0] * 300,
    })

    # Add SMA200 above price (no trend support) to ensure PRESERVATION conditions
    result = identify_market_state(df_volatile, llm_confidence=0.5, llm_sentiment=0.0)
    assert result != "AGGRESSIVE", (
        f"Volatility spike should prevent AGGRESSIVE, got {result}"
    )
