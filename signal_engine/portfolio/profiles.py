"""
Adaptive Risk Profiling Engine (Professional Grade).

Pros don't 'pick' a profile; they 'measure' the environment and the engine adapts.
This module links Market Regimes to Sizing Aggression.

Pillars:
1. Structural Trend: Price vs long-term SMA (Is the wind at our back?)
2. Volatility State: Current Vol vs 90d Median (Is the market 'nervous'?)
3. Narrative Alignment: LLM Sentiment + Confidence (Does the story match the chart?)
"""

from __future__ import annotations

from typing import Literal

import polars as pl


def identify_market_state(
    df: pl.DataFrame, 
    llm_confidence: float = 0.5,
    llm_sentiment: float = 0.0
) -> Literal["PRESERVATION", "BALANCED", "AGGRESSIVE"]:
    """
    Automated Profile Selector.
    Uses the 'Dual-Confirmation' logic used by institutional prop desks.

    Computes SMA200 and volatility from OHLCV data if not pre-computed.
    """
    if df.is_empty():
        return "PRESERVATION"

    last_row = df.row(-1, named=True)
    price = last_row["close"]

    # 1. Structural Trend (SMA 200): compute if not present
    if "sma200" in df.columns:
        sma200 = last_row.get("sma200", price)
    else:
        sma_vals = df["close"].tail(200)
        sma200 = sma_vals.mean() if len(sma_vals) > 0 else price
    in_trend = price > (sma200 * 1.02)  # 2% buffer to avoid 'whipsaw'

    # 2. Volatility Environment: compute if not present
    if "volatility" in df.columns:
        curr_vol = last_row.get("volatility", 0.02)
        vol_ma = df["volatility"].tail(30).mean() or 0.02
    else:
        # Compute realized vol from close returns
        returns = df["close"].pct_change().drop_nulls()
        curr_vol = returns.tail(30).std() if len(returns) >= 5 else 0.02
        vol_ma = returns.tail(90).std() if len(returns) >= 10 else 0.02
    is_quiet = curr_vol < (vol_ma * 1.2)  # Not a volatility spike

    # 3. Decision Matrix
    
    # Case A: AGGRESSIVE (The 'Perfect Storm')
    # Price is trending + Vol is stable + LLM is confident/bullish
    if in_trend and is_quiet and llm_confidence > 0.7 and llm_sentiment > 0.2:
        return "AGGRESSIVE"

    # Case B: PRESERVATION (The 'Danger Zone')
    # Price below SMA OR Volatility Spike OR LLM Fear/Uncertainty
    if not in_trend or not is_quiet or (llm_confidence > 0.6 and llm_sentiment < -0.4):
        return "PRESERVATION"

    # Case C: BALANCED (The 'Default')
    return "BALANCED"

def get_profile_params(profile: str) -> dict:
    """Returns the 'Full Gear' parameters for the chosen profile."""
    profiles = {
        "PRESERVATION": {
            "target_vol": 0.08, 
            "max_leverage": 1.0, 
            "description": "Defense-first. Minimal drawdown target."
        },
        "BALANCED": {
            "target_vol": 0.15, 
            "max_leverage": 1.5, 
            "description": "Standard growth. Efficient frontier targeting."
        },
        "AGGRESSIVE": {
            "target_vol": 0.35, 
            "max_leverage": 3.0, 
            "description": "Max velocity. High conviction, high exposure."
        }
    }
    return profiles.get(profile, profiles["BALANCED"])
