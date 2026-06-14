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
