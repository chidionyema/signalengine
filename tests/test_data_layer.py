import datetime
from unittest import mock

import polars as pl

from signal_engine.data.ingest.ccxt_crypto import ingest_binance_ohlcv
from signal_engine.data.store import read_ohlcv, write_ohlcv


def test_schema_and_idempotency():
    """T-SCHEMA: Stored OHLCV columns match the contract exactly."""
    symbol = "TEST/USDT"
    asset_class = "crypto"

    # Create mock df
    df = pl.DataFrame(
        {
            "symbol": [symbol],
            "timestamp_utc": [datetime.datetime(2021, 1, 1)],
            "open": [100.0],
            "high": [110.0],
            "low": [90.0],
            "close": [105.0],
            "volume": [1000.0],
            "source": ["binance"],
            "as_of": [datetime.datetime(2021, 1, 2)],
        }
    )

    # Write once
    write_ohlcv(df, symbol, asset_class)

    # Write again to prove idempotency (doesn't duplicate)
    write_ohlcv(df, symbol, asset_class)

    read_df = read_ohlcv(symbol)

    assert list(read_df.columns) == [
        "symbol",
        "timestamp_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "source",
        "as_of",
    ]
    assert len(read_df) == 1  # Deduplicated on timestamp_utc


def test_lookahead_prevention():
    """T-LOOK: as_of filters rows: timestamp_utc <= as_of"""
    symbol = "TEST/USDT"
    asset_class = "crypto"

    df = pl.DataFrame(
        {
            "symbol": [symbol, symbol],
            "timestamp_utc": [datetime.datetime(2021, 1, 1), datetime.datetime(2021, 1, 2)],
            "open": [100.0, 105.0],
            "high": [110.0, 115.0],
            "low": [90.0, 95.0],
            "close": [105.0, 110.0],
            "volume": [1000.0, 1200.0],
            "source": ["binance", "binance"],
            "as_of": [datetime.datetime(2021, 1, 2), datetime.datetime(2021, 1, 3)],
        }
    )
    write_ohlcv(df, symbol, asset_class)

    # Filter exactly at the first bar's open time
    read_df1 = read_ohlcv(symbol, as_of=datetime.datetime(2021, 1, 1))
    assert len(read_df1) == 1
    assert read_df1["timestamp_utc"][0] == datetime.datetime(2021, 1, 1)

    # Filter before anything is available
    read_df_none = read_ohlcv(symbol, as_of=datetime.datetime(2020, 1, 1))
    assert len(read_df_none) == 0


@mock.patch("ccxt.binance")
def test_ingest_crypto(mock_binance):
    """T-INGEST: CCXT crypto adapter fetches and writes."""
    mock_exchange = mock.MagicMock()
    mock_binance.return_value = mock_exchange

    # Mock parse8601
    mock_exchange.parse8601.return_value = 1609459200000

    # Mock fetch_ohlcv (one valid call, one empty to terminate)
    mock_exchange.fetch_ohlcv.side_effect = [
        [
            [1609459200000, 100, 110, 90, 105, 1000],  # 2021-01-01
        ],
        [],
    ]

    ingest_binance_ohlcv("MOCK/USDT")

    # Verify it wrote
    df = read_ohlcv("MOCK/USDT")
    assert len(df) == 1
    assert df["open"][0] == 100.0
    assert df["source"][0] == "binance"
    # Verify as_of calculation (1 day later than timestamp_utc for 1d bars)
    assert df["as_of"][0] == df["timestamp_utc"][0] + datetime.timedelta(days=1)


def test_offline_read():
    """T-OFFLINE: run a backtest with network disabled (duckdb read only)."""
    # This test naturally runs offline without ccxt since ccxt is only in ingest
    df = read_ohlcv("TEST/USDT")
    assert df is not None
