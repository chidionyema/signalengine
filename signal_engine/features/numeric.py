from __future__ import annotations

import datetime

import polars as pl


def calculate_momentum(
    df: pl.DataFrame, lookback_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """
    Calculates time-series momentum (return over lookback window).
    Strictly filters data to timestamp_utc <= as_of to prevent lookahead.
    """
    # Enforce No-Lookahead boundary
    filtered = df.filter(pl.col("timestamp_utc") <= as_of).sort("timestamp_utc")

    if filtered.is_empty():
        return filtered

    # Momentum = (Close_t / Close_{t - lookback}) - 1
    result = filtered.with_columns(
        (pl.col("close") / pl.col("close").shift(lookback_days) - 1.0).alias(
            f"momentum_{lookback_days}d"
        )
    )

    return result


def calculate_realized_volatility(
    df: pl.DataFrame, window_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """
    Calculates realized daily volatility over a given window.
    Strictly filters data to timestamp_utc <= as_of to prevent lookahead.
    """
    # Enforce No-Lookahead boundary
    filtered = df.filter(pl.col("timestamp_utc") <= as_of).sort("timestamp_utc")

    if filtered.is_empty():
        return filtered

    # Calculate daily returns
    result = filtered.with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("daily_return")
    )

    # Calculate rolling standard deviation of daily returns
    result = result.with_columns(
        pl.col("daily_return")
        .rolling_std(window_size=window_days)
        .alias(f"realized_vol_{window_days}d")
    )

    return result


def _filtered_sorted(df: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
    """Shared no-lookahead guard: keep only rows available at `as_of`, sorted ascending."""
    return df.filter(pl.col("timestamp_utc") <= as_of).sort("timestamp_utc")


def calculate_zscore(
    df: pl.DataFrame, window_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """Rolling z-score of close vs its own mean — the mean-reversion primitive.

    z = (close - rolling_mean) / rolling_std. A large positive z means stretched above the mean
    (fade it); large negative means stretched below. No-lookahead: uses only trailing rows.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    mean = pl.col("close").rolling_mean(window_size=window_days)
    std = pl.col("close").rolling_std(window_size=window_days)
    return filtered.with_columns(
        ((pl.col("close") - mean) / std).alias(f"zscore_{window_days}d")
    )


def calculate_donchian_breakout(
    df: pl.DataFrame, window_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """Donchian-channel breakout primitive (spec Part 4 'breakout').

    Emits the trailing rolling high/low EXCLUDING the current bar (shift(1)), so a same-bar close
    that sets a new high is a genuine breakout rather than tautologically inside the channel —
    and it never peeks at the current bar's own extreme. +1 breakout up / -1 breakout down logic
    is left to the strategy; here we expose the channel edges.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    prior_high = pl.col("high").shift(1).rolling_max(window_size=window_days)
    prior_low = pl.col("low").shift(1).rolling_min(window_size=window_days)
    return filtered.with_columns(
        prior_high.alias(f"donchian_high_{window_days}d"),
        prior_low.alias(f"donchian_low_{window_days}d"),
    )


def calculate_rsi(
    df: pl.DataFrame, window_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """Wilder-style RSI oscillator in [0, 100]. Trailing-only, no lookahead.

    Uses a simple rolling mean of gains/losses (not the exponential Wilder smoother) so the
    feature is a pure deterministic function of the trailing window — the determinism boundary
    favours the explicit rolling form over stateful recursion.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    delta = pl.col("close") - pl.col("close").shift(1)
    gain = pl.when(delta > 0).then(delta).otherwise(0.0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0.0)
    avg_gain = gain.rolling_mean(window_size=window_days)
    avg_loss = loss.rolling_mean(window_size=window_days)
    # rs = avg_gain / avg_loss; rsi = 100 - 100/(1+rs). Guard divide-by-zero (flat losses -> 100).
    rs = avg_gain / avg_loss
    rsi = pl.when(avg_loss == 0).then(100.0).otherwise(100.0 - (100.0 / (1.0 + rs)))
    return filtered.with_columns(rsi.alias(f"rsi_{window_days}d"))


def calculate_ma_crossover(
    df: pl.DataFrame, fast_days: int, slow_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """Fast-minus-slow moving-average spread (normalised by close) — a trend primitive.

    Positive => fast above slow (uptrend), negative => downtrend. Normalised by close so the
    signal is comparable across price levels and assets.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    fast = pl.col("close").rolling_mean(window_size=fast_days)
    slow = pl.col("close").rolling_mean(window_size=slow_days)
    return filtered.with_columns(
        ((fast - slow) / pl.col("close")).alias(f"ma_cross_{fast_days}_{slow_days}")
    )


def calculate_vol_ratio(
    df: pl.DataFrame, short_days: int, long_days: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """Ratio of short-window to long-window realised vol — a regime/vol primitive.

    >1 means vol is rising (stress building), <1 means calming. Used by vol-targeting overlays
    and vol-breakout strategies.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    ret = pl.col("close") / pl.col("close").shift(1) - 1.0
    short_vol = ret.rolling_std(window_size=short_days)
    long_vol = ret.rolling_std(window_size=long_days)
    return filtered.with_columns(
        (short_vol / long_vol).alias(f"vol_ratio_{short_days}_{long_days}")
    )
