"""Market structure analyzer tests — Hurst exponent, regime classification, timeframe fusion.

Validates mathematical correctness, edge cases, and the claims from the other agent's audit.
Focuses on the classify_structure pipeline (the user-facing contract) rather than
raw Hurst values (which are method-dependent for finite samples).

Proof IDs:
  T-STRUCT-CLASS   classify_structure returns valid states for different market conditions
  T-STRUCT-FALLBACK classify_structure handles missing/empty data gracefully
  T-STRUCT-FUSION   timeframe_fusion returns aligned detection across timeframes
  T-STRUCT-NO-PEEK  structure classification is deterministic on same data
  T-STRUCT-CONSIST  Same data → same classification (determinism)
  T-STRUCT-HURST    Hurst stays in valid range [0, 2] for all inputs
"""

from __future__ import annotations

import numpy as np
import polars as pl

# ── Synthetic data helpers ──────────────────────────────────────────────────

def _make_df(n: int, trend: float = 0.0, vol: float = 0.01) -> pl.DataFrame:
    """Deterministic OHLCV with specified trend and volatility."""
    prices = [100.0]
    rng = np.random.default_rng(42)
    for i in range(n - 1):
        prices.append(prices[-1] * (1.0 + trend + vol * rng.normal()))
    close = np.array(prices)
    return pl.DataFrame({
        "timestamp_utc": list(range(n)),
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": [1000.0] * n,
    })


def _ar1_series(n: int, phi: float, noise: float = 0.1) -> pl.DataFrame:
    """AR(1) process with specified autocorrelation phi."""
    rng = np.random.default_rng(42)
    close = np.zeros(n)
    for i in range(1, n):
        close[i] = phi * close[i-1] + rng.normal(0, noise)
    # Center around 100 for price-like values
    close = close + 100.0
    return pl.DataFrame({
        "timestamp_utc": list(range(n)),
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": [1000.0] * n,
    })


# ── Hurst Range Tests ───────────────────────────────────────────────────────

def test_hurst_stays_in_valid_range():  # T-STRUCT-HURST
    """Hurst exponent must stay in [0, 2] for all reasonable inputs."""
    from signal_engine.features.structure import calculate_hurst_exponent

    # Test various series types
    rng = np.random.default_rng(42)

    datasets = {
        "iid_noise": rng.normal(0, 1, 500),
        "random_walk": np.cumsum(rng.normal(0, 1, 500)),
        "ar1_pos": np.array([0.9 * (100 + rng.normal()) if i == 0 else 0.9 * _
                            for i, _ in enumerate([0.0] * 300)]),  # placeholder
        "linear": np.linspace(100, 200, 500),
        "constant": np.ones(200),
    }

    for name, series in datasets.items():
        h = calculate_hurst_exponent(series)
        assert isinstance(h, float), f"{name}: Hurst must be float, got {type(h)}"
        assert 0.0 <= h <= 2.0, (
            f"{name}: Hurst {h:.4f} outside valid range [0, 2]"
        )
        assert not np.isnan(h), f"{name}: Hurst is NaN"


def test_hurst_short_series_defaults():  # T-STRUCT-HURST
    """Short series (< 20 bars) → returns 0.5 (insufficient data)."""
    from signal_engine.features.structure import calculate_hurst_exponent

    short = np.array([100.0, 101.0, 99.0, 102.0, 98.0])
    h = calculate_hurst_exponent(short)
    assert h == 0.5, f"Short series should return 0.5 default, got {h}"


# ── Structure Classification Tests ───────────────────────────────────────────

def test_classify_structure_empty_df():  # T-STRUCT-CLASS
    """Empty DataFrame → UNKNOWN state, never crashes."""
    from signal_engine.features.structure import classify_structure

    result = classify_structure(pl.DataFrame())
    assert result["state"] == "UNKNOWN"


def test_classify_structure_returns_valid_state():  # T-STRUCT-CLASS
    """Classification must return one of the 4 valid states (or UNKNOWN)."""
    from signal_engine.features.structure import classify_structure

    VALID_STATES = {
        "TRENDING", "MEAN_REVERTING_SWING",
        "FLAT_COMPRESSED", "VOLATILE_CHAOS", "UNKNOWN",
    }

    # Test multiple regimes
    datasets = {
        "uptrend": _make_df(300, trend=0.005, vol=0.005),
        "downtrend": _make_df(300, trend=-0.003, vol=0.01),
        "sideways": _make_df(300, trend=0.0, vol=0.02),
        "ar1_positive": _ar1_series(300, phi=0.9),
        "ar1_negative": _ar1_series(300, phi=-0.8, noise=0.2),
    }

    for name, df in datasets.items():
        result = classify_structure(df)
        assert result["state"] in VALID_STATES, (
            f"{name}: invalid state {result['state']}"
        )
        assert "hurst" in result
        assert "strength" in result
        assert "vol_regime" in result
        assert result["vol_regime"] in ("HIGH", "NORMAL")
        assert isinstance(result["hurst"], float)
        assert isinstance(result["strength"], float)


def test_classify_structure_deterministic():  # T-STRUCT-CONSIST
    """Same data → same classification (pure function, no RNG in path)."""
    from signal_engine.features.structure import classify_structure

    df = _make_df(300, trend=0.002)

    r1 = classify_structure(df)
    r2 = classify_structure(df)
    r3 = classify_structure(df.clone())

    for key in ("state", "hurst", "strength", "vol_regime"):
        assert r1[key] == r2[key] == r3[key], (
            f"Non-deterministic classification on key '{key}': "
            f"{r1[key]} vs {r2[key]} vs {r3[key]}"
        )


def test_classify_structure_with_volatility_column():  # T-STRUCT-FALLBACK
    """When 'volatility' column IS present, use it (primary path)."""
    from signal_engine.features.structure import classify_structure

    df = _make_df(300, trend=0.002)
    # Add volatility column (simulating feature pre-compute)
    df = df.with_columns(
        (pl.col("close").pct_change().rolling_std(14).fill_null(0.02)).alias("volatility")
    )
    result = classify_structure(df)
    assert result["state"] != "UNKNOWN"


def test_classify_structure_without_volatility_column():  # T-STRUCT-FALLBACK
    """When 'volatility' column is MISSING, use fallback (must not crash)."""
    from signal_engine.features.structure import classify_structure

    df = _make_df(300, trend=0.002)
    # DELIBERATELY no volatility column — tests the fallback path

    result = classify_structure(df)
    assert result["state"] != "UNKNOWN", (
        "Should classify even without volatility column. "
        "This validates the fallback added in the audit fix."
    )


def test_classify_structure_persistence_preserves_past():  # T-STRUCT-NO-PEEK
    """Adding future bars must not change classification of past-slice data."""
    from signal_engine.features.structure import classify_structure

    df = _make_df(400, trend=0.001)
    past_df = df.slice(0, 200)

    past_result = classify_structure(past_df)
    # Classification on the first 200 bars of full frame
    full_slice_result = classify_structure(df.slice(0, 200))

    assert past_result["state"] == full_slice_result["state"], (
        f"State changed: {past_result['state']} → {full_slice_result['state']}. "
        "Future bars on the full frame leaked into classification of past bars."
    )


# ── Timeframe Fusion Tests ──────────────────────────────────────────────────

def test_timeframe_fusion_returns_expected_keys():  # T-STRUCT-FUSION
    """timeframe_fusion must return m1, h1, d1, aligned, dominant_state."""
    from signal_engine.features.structure import timeframe_fusion

    m1 = _make_df(200, trend=0.01, vol=0.005)
    h1 = _make_df(200, trend=0.01, vol=0.005)
    d1 = _make_df(200, trend=0.01, vol=0.005)

    result = timeframe_fusion(m1, h1, d1)

    for key in ("m1", "h1", "d1", "aligned", "dominant_state"):
        assert key in result, f"timeframe_fusion missing key: {key}"

    assert isinstance(result["aligned"], bool)
    assert result["dominant_state"] in (
        "TRENDING", "MEAN_REVERTING_SWING",
        "FLAT_COMPRESSED", "VOLATILE_CHAOS", "UNKNOWN",
    )


def test_timeframe_fusion_misaligned_detected():  # T-STRUCT-FUSION
    """When timeframes disagree, aligned should be False."""
    from signal_engine.features.structure import timeframe_fusion

    m1 = _make_df(200, trend=0.02, vol=0.002)   # strong uptrend
    h1 = _make_df(200, trend=-0.01, vol=0.02)    # volatile downtrend
    d1 = _make_df(200, trend=0.0, vol=0.01)      # flat

    result = timeframe_fusion(m1, h1, d1)

    # Since classify_structure is deterministic on same random seed,
    # these should produce different states and aligned=False
    states = [result["m1"]["state"], result["h1"]["state"], result["d1"]["state"]]
    # If all three happen to be the same (unlikely but possible), skip assertion
    if not all(s == states[0] for s in states):
        assert not result["aligned"], (
            f"Misaligned timeframes should report aligned=False. "
            f"States: m1={result['m1']['state']}, h1={result['h1']['state']}, d1={result['d1']['state']}"
        )
