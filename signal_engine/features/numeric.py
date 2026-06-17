from __future__ import annotations

import datetime

import polars as pl


def _over(expr: pl.Expr, df: pl.DataFrame) -> pl.Expr:
    """Partition a sequential window expression by symbol on a multi-symbol panel.

    Every primitive here (`shift`, `rolling_*`, `ewm_mean`) is sequential along the frame's row
    order. On a single-symbol frame that is correct as written; on a *stacked panel* (many symbols
    in one frame) a bare window would bleed across symbol boundaries, so the whole expression is
    evaluated independently within each symbol partition. `.over("symbol")` on a single-symbol
    frame is a no-op (one partition), and it is bit-identical to computing each symbol separately
    even when rows are interleaved by timestamp — so this is a strict, backward-compatible
    generalisation that unlocks one-pass cross-sectional (panel) feature computation.
    """
    return expr.over("symbol") if "symbol" in df.columns else expr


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
        _over(
            pl.col("close") / pl.col("close").shift(lookback_days) - 1.0, filtered
        ).alias(f"momentum_{lookback_days}d")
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
        _over(pl.col("close") / pl.col("close").shift(1) - 1.0, filtered).alias(
            "daily_return"
        )
    )

    # Calculate rolling standard deviation of daily returns
    result = result.with_columns(
        _over(
            pl.col("daily_return").rolling_std(window_size=window_days), result
        ).alias(f"realized_vol_{window_days}d")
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
        _over((pl.col("close") - mean) / std, filtered).alias(
            f"zscore_{window_days}d"
        )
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
        _over(prior_high, filtered).alias(f"donchian_high_{window_days}d"),
        _over(prior_low, filtered).alias(f"donchian_low_{window_days}d"),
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
    return filtered.with_columns(_over(rsi, filtered).alias(f"rsi_{window_days}d"))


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
        _over((fast - slow) / pl.col("close"), filtered).alias(
            f"ma_cross_{fast_days}_{slow_days}"
        )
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
        _over(short_vol / long_vol, filtered).alias(
            f"vol_ratio_{short_days}_{long_days}"
        )
    )


def calculate_macd(
    df: pl.DataFrame, fast: int, slow: int, signal: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """MACD histogram = EMA_fast(close) - EMA_slow(close), minus its own EMA_signal.

    A positive histogram => fast EMA above slow EMA and accelerating (uptrend strengthening);
    negative => the mirror (downtrend). The histogram is the standard practitioner refinement
    of a raw MA crossover: it fires on the *change* of the spread, not the spread itself, so
    it enters trends earlier and with fewer whipsaw trades.

    `ewm_mean(..., adjust=False)` is a causal exponential moving average — it only consumes
    rows at or before the current bar, so no lookahead shift is needed. Empty/invalid
    parameter combinations (`fast >= slow`, `signal < 1`) are contract violations by the
    caller, not primitive crashes: we return the filtered frame unchanged so the strategy
    layer can detect the missing column and treat it as "feature unavailable".
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered
    if fast >= slow or signal < 1:
        return filtered

    ema_fast = pl.col("close").ewm_mean(span=fast, adjust=False)
    ema_slow = pl.col("close").ewm_mean(span=slow, adjust=False)
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm_mean(span=signal, adjust=False)
    hist = macd - macd_signal
    return filtered.with_columns(
        _over(hist, filtered).alias(f"macd_hist_{fast}_{slow}_{signal}")
    )


def calculate_atr(
    df: pl.DataFrame, window: int, as_of: datetime.datetime
) -> pl.DataFrame:
    """Average True Range over a rolling window — a vol/regime primitive.

    True range per bar = max(high - low, |high - prev_close|, |low - prev_close|). The
    `shift(1)` on close is INSIDE the expression (it reads only the prior row), so the
    primitive is trailing by construction. We do NOT shift the resulting TR column — that
    would drop the first bar's value, which is legitimate (its TR is just `high - low`
    because both |high - prev_close| and |low - prev_close| are null and ignored by
    `max_horizontal`). The rolling mean of TR is the ATR.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    prev_close = pl.col("close").shift(1)
    tr = pl.max_horizontal(
        pl.col("high") - pl.col("low"),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )
    return filtered.with_columns(
        _over(tr.rolling_mean(window_size=window), filtered).alias(f"atr_{window}d")
    )


def calculate_market_regime(
    df: pl.DataFrame, as_of: datetime.datetime, window_days: int = 200
) -> pl.DataFrame:
    """Structural market regime detector (Rule-based proxy for RISK_ON/OFF).
    
    RISK_ON: Price > SMA(window_days).
    RISK_OFF: Price <= SMA(window_days).
    
    This provides a historical regime label that can be used during fitting
    when LLM-based worldview data is unavailable for the full history.
    """
    filtered = _filtered_sorted(df, as_of)
    if filtered.is_empty():
        return filtered

    sma = pl.col("close").rolling_mean(window_size=window_days)
    regime = pl.when(pl.col("close") > sma).then(pl.lit("RISK_ON")).otherwise(pl.lit("RISK_OFF"))
    
    return filtered.with_columns(
        _over(regime, filtered).alias("market_regime")
    )
