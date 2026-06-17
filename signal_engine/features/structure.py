"""
Institutional Market Structure Analyzer.

Pros don't use 'indicators' in isolation. They use 'Statistical Fingerprints' 
to classify the market into 4 distinct quadrants:

1. TRENDING (Persistent): High ADX + Hurst > 0.5
2. SWING (Mean-Reverting): Low ADX + Hurst < 0.5
3. FLAT (Compressed): Ultra-low Vol + Narrow Bollinger Width
4. VOLATILE (Chaos): High Vol + Expanding Range + Hurst ~0.5 (Noise)

This module implements Timeframe Fusion (Monitoring 1m, 1h, 1d simultaneously).
"""

from __future__ import annotations

import numpy as np
import polars as pl


def calculate_hurst_exponent(series: np.ndarray) -> float:
    """
    Hurst Exponent (H) via variance-scaling (generalised Hurst).

    Measures the 'Memory' of the market:
      H > 0.5: Trending (Persistent) — rises tend to follow rises
      H < 0.5: Mean-Reverting (Anti-persistent) — rises tend to reverse
      H ≈ 0.5: Random Walk (Noise) — no memory

    Algorithm: For a self-similar process, the variance of increments at scale τ
    follows Var(X(t+τ) - X(t)) ∝ τ^{2H}. We compute the variance of differences
    at geometrically-spaced lags, fit log(Var) vs log(τ), and solve for H.

    This method (sometimes called "aggregated variance") is more robust than
    R/S on the finite samples (100-500 bars) available in live trading.

    Returns 0.5 when series is too short (< 20 bars) or computation fails.
    """
    n = len(series)
    if n < 20:
        return 0.5

    # Lags: geometrically spaced, starting small for resolution
    max_lag = min(n // 4, 50)  # cap at 1/4 of series or 50
    if max_lag < 3:
        return 0.5

    lags = np.unique(np.geomspace(2, max_lag, num=8, dtype=int))

    variances = []
    valid_lags = []

    for lag in lags:
        if lag < 2 or lag >= n // 2:
            continue
        # Compute non-overlapping differences: X[t+lag] - X[t]
        diffs = series[lag:] - series[:-lag]
        if len(diffs) < 4:
            continue
        var = np.var(diffs, ddof=1)
        if var > 1e-20:
            variances.append(var)
            valid_lags.append(lag)

    if len(valid_lags) < 3:
        return 0.5

    log_lags = np.log(valid_lags)
    log_var = np.log(variances)

    try:
        # log(Var) = 2H * log(τ) + c  =>  H = slope / 2
        poly = np.polyfit(log_lags, log_var, 1)
        slope = float(poly[0])
        h = slope / 2.0
        if np.isnan(h) or np.isinf(h):
            return 0.5
        return max(0.0, min(2.0, h))
    except (np.linalg.LinAlgError, ValueError):
        return 0.5

def classify_structure(df: pl.DataFrame) -> dict:
    """
    Classifies the structural 'Fingerprint' of a single timeframe.
    """
    if df.is_empty():
        return {"state": "UNKNOWN"}
    
    close = df["close"].to_numpy()
    
    # 1. Trend Strength (ADX Proxy)
    # We use a simple 14-period directional movement proxy
    diff = np.diff(close)
    pos_move = np.where(diff > 0, diff, 0).sum()
    neg_move = np.where(diff < 0, abs(diff), 0).sum()
    adx_proxy = abs(pos_move - neg_move) / (pos_move + neg_move + 1e-9)

    # 2. Persistence (Hurst)
    hurst = calculate_hurst_exponent(close)
    
    # 3. Volatility State
    if "volatility" in df.columns:
        vol = df["volatility"].tail(10).mean() or 0.02
        vol_std = df["volatility"].std()
        # Guard: when all vol values are identical (flat regime), a tiny divisor
        # produces a spuriously massive z-score that misclassifies calm as chaos.
        if vol_std is None or vol_std < 1e-12:
            vol_z = 0.0
        else:
            vol_z = (vol - df["volatility"].mean()) / vol_std
    else:
        # Fallback if volatility feature hasn't been pre-computed
        vol = (
            df["close"].tail(10).std() / df["close"].tail(10).mean()
            if not df.is_empty() else 0.02
        )
        vol_z = 0.0 # Neutral

    # Structural Logic
    if vol_z > 2.0:
        state = "VOLATILE_CHAOS"
    elif adx_proxy > 0.3 and hurst > 0.55:
        state = "TRENDING"
    elif hurst < 0.45:
        state = "MEAN_REVERTING_SWING"
    else:
        state = "FLAT_COMPRESSED"
        
    return {
        "state": state,
        "hurst": round(hurst, 3),
        "strength": round(adx_proxy, 3),
        "vol_regime": "HIGH" if vol_z > 1.0 else "NORMAL"
    }

def timeframe_fusion(
    m1_df: pl.DataFrame,
    h1_df: pl.DataFrame,
    d1_df: pl.DataFrame
) -> dict:
    """
    Multi-Dimensional Monitoring.
    Pros look for 'Alignment' (Fractal Confluence).
    """
    m1 = classify_structure(m1_df)
    h1 = classify_structure(h1_df)
    d1 = classify_structure(d1_df)
    
    # Alignment Logic: If 1h and 1d agree, conviction is high.
    is_aligned = (m1["state"] == h1["state"] == d1["state"])
    
    return {
        "m1": m1,
        "h1": h1,
        "d1": d1,
        "aligned": is_aligned,
        "dominant_state": h1["state"] # 1h is usually the institutional 'anchor'
    }
