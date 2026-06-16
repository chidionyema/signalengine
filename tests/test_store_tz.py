"""Regression: the OHLCV store must return naive-UTC timestamps.

A tz-aware column round-trips through DuckDB tagged with the session zone and then
refuses to compare against the naive literals the forward scheduler builds, which
broke the live daemon (SchemaError: Datetime('us','Europe/London') vs Datetime).
"""

from __future__ import annotations

import datetime

import polars as pl

from signal_engine.data.store import read_ohlcv, write_ohlcv


def _make_df(symbol: str, tz: str | None) -> pl.DataFrame:
    ts = [datetime.datetime(2026, 1, 1, h, tzinfo=datetime.UTC) for h in range(3)]
    df = pl.DataFrame(
        {
            "symbol": [symbol] * 3,
            "timestamp_utc": ts,
            "open": [1.0, 2.0, 3.0],
            "high": [1.0, 2.0, 3.0],
            "low": [1.0, 2.0, 3.0],
            "close": [1.0, 2.0, 3.0],
            "volume": [10.0, 10.0, 10.0],
            "source": ["test"] * 3,
            "as_of": ts,
        }
    )
    if tz is None:
        # Strip tz to simulate the naive-UTC convention.
        return df.with_columns(
            pl.col("timestamp_utc").dt.replace_time_zone(None),
            pl.col("as_of").dt.replace_time_zone(None),
        )
    return df.with_columns(
        pl.col("timestamp_utc").dt.convert_time_zone(tz),
        pl.col("as_of").dt.convert_time_zone(tz),
    )


def test_write_normalises_tz_aware_to_naive_utc(tmp_path):
    """A tz-aware frame is stored as naive-UTC and reads back tz-free."""
    df = _make_df("TZ/USDT", tz="Europe/London")
    write_ohlcv(df, "TZ/USDT", "crypto", timeframe="1h")

    out = read_ohlcv("TZ/USDT", timeframe="1h")
    assert out.schema["timestamp_utc"].time_zone is None
    assert out.schema["as_of"].time_zone is None
    # Instant preserved: midnight UTC stays midnight (not shifted to local wall-clock).
    assert out["timestamp_utc"][0] == datetime.datetime(2026, 1, 1, 0, 0)


def test_read_returns_naive_even_for_naive_store(tmp_path):
    """Naive-UTC data round-trips unchanged."""
    df = _make_df("NV/USDT", tz=None)
    write_ohlcv(df, "NV/USDT", "crypto", timeframe="1h")

    out = read_ohlcv("NV/USDT", timeframe="1h")
    assert out.schema["timestamp_utc"].time_zone is None
    assert out["timestamp_utc"][0] == datetime.datetime(2026, 1, 1, 0, 0)
