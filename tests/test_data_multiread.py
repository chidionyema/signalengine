"""Tests for ``read_ohlcv_many`` — batched multi-symbol OHLCV reads.

Contract proven here (mirrors the docstring on read_ohlcv_many):
  * each returned per-symbol frame EQUALS ``read_ohlcv(symbol, as_of=...)`` for
    that symbol (same shape, columns, sorted by timestamp_utc);
  * symbols with no data in the store are omitted from the returned dict;
  * the ``as_of`` no-lookahead predicate is honoured identically.

Deterministic: all OHLCV is generated from fixed seeds / explicit values, and
the autouse ``isolated_store`` conftest fixture redirects the store to a tmp dir.
"""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl

from signal_engine.data.store import read_ohlcv, read_ohlcv_many, write_ohlcv


def _seeded_ohlcv(symbol: str, n: int = 120, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.02, n)))
    base = datetime.datetime(2021, 1, 1)
    ts = [base + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "symbol": [symbol] * n,
            "timestamp_utc": ts,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": [1_000_000.0] * n,
            "source": ["synthetic"] * n,
            "as_of": [t + datetime.timedelta(days=1) for t in ts],
        }
    )


def _populate(symbol: str, df: pl.DataFrame, asset_class: str = "crypto") -> None:
    write_ohlcv(df, symbol, asset_class)


def test_many_matches_single_per_symbol() -> None:
    """Each per-symbol frame equals read_ohlcv(symbol) (shape, columns, order)."""
    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    for i, sym in enumerate(symbols):
        _populate(sym, _seeded_ohlcv(sym, n=120, seed=i + 1))

    many = read_ohlcv_many(symbols)
    assert set(many) == set(symbols)

    for sym in symbols:
        single = read_ohlcv(sym)
        got = many[sym]
        assert got.columns == single.columns
        assert got.shape == single.shape
        # Sorted by timestamp_utc, same canonical symbol spelling preserved.
        assert got["timestamp_utc"].to_list() == sorted(got["timestamp_utc"].to_list())
        assert set(got["symbol"].unique().to_list()) == {sym}
        assert got.equals(single)


def test_many_omits_symbols_without_data() -> None:
    """Symbols absent from the store are dropped from the returned dict."""
    _populate("BTC/USDT", _seeded_ohlcv("BTC/USDT", n=80, seed=1))

    many = read_ohlcv_many(["BTC/USDT", "GHOST/USDT", "NODATA/USDT"])
    assert set(many) == {"BTC/USDT"}
    assert "GHOST/USDT" not in many
    assert "NODATA/USDT" not in many


def test_many_empty_input_returns_empty() -> None:
    """An empty symbol list yields an empty dict without touching the store."""
    assert read_ohlcv_many([]) == {}


def test_many_honors_as_of_filter() -> None:
    """The as_of predicate matches read_ohlcv's no-lookahead behaviour exactly."""
    symbols = ["BTC/USDT", "ETH/USDT"]
    for i, sym in enumerate(symbols):
        _populate(sym, _seeded_ohlcv(sym, n=120, seed=i + 10))

    # Cut roughly mid-history so the filter actually drops rows.
    as_of = datetime.datetime(2021, 1, 1) + datetime.timedelta(days=60)

    many = read_ohlcv_many(symbols, as_of=as_of)
    for sym in symbols:
        single = read_ohlcv(sym, as_of=as_of)
        got = many[sym]
        # Filter truncated the history (fewer than the full 120 rows).
        assert got.height < 120
        assert got["timestamp_utc"].max() <= as_of
        assert got.equals(single)
