"""Forex + commodities OHLCV ingest (spec Part 3, scale-out) — Yahoo Finance path.

Proofs:
  T-INGEST-FX        the forex wrapper writes the exact 9-column schema under the `forex`
                     partition, source='yfinance', as_of = ts+1d.
  T-INGEST-COMMOD    the commodities wrapper does the same under the `commodities` partition.
  T-LOOK-MACRO       read_ohlcv as_of filters out future bars on the forex/commodity path.
  T-SYM-RAWTICKER    raw Yahoo tickers containing ``=`` (``EURUSD=X``, ``GC=F``) round-trip
                     through the partitioned store (the store sanitises only ``/``, and ``=``
                     is filesystem-safe — verified end-to-end here).
  T-DISPATCH-MACRO   run_basket._ingest routes forex/commodities to the right adapter.

The mock pattern mirrors tests/test_equities_ingest.py exactly: patch `yfinance.Ticker` and
hand back a Date-indexed pandas frame, so the suite is fully offline.
"""

from __future__ import annotations

import datetime
from unittest import mock

import pandas as pd


def _yfinance_df() -> pd.DataFrame:
    """Small yfinance-shaped pandas DataFrame (tz-naive Date index after reset)."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": [1.10, 1.11, 1.12],
            "High": [1.15, 1.16, 1.17],
            "Low": [1.09, 1.10, 1.11],
            "Close": [1.14, 1.15, 1.16],
            "Volume": [1_000_000.0, 1_100_000.0, 1_200_000.0],
        }
    )


_SCHEMA = [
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


def test_ingest_yfinance_forex_writes_schema():
    """T-INGEST-FX / T-SYM-RAWTICKER: forex partition, 9-col schema, raw ``=`` ticker survives."""
    from signal_engine.data.ingest.yfinance_macro import ingest_yfinance_forex
    from signal_engine.data.store import read_ohlcv

    indexed = _yfinance_df().set_index("Date")
    with mock.patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = indexed
        ingest_yfinance_forex("EURUSD=X")

    df = read_ohlcv("EURUSD=X")
    assert list(df.columns) == _SCHEMA
    assert df["source"][0] == "yfinance"
    assert df["symbol"][0] == "EURUSD=X"
    assert len(df) == 3
    for row in df.iter_rows(named=True):
        assert row["as_of"] == row["timestamp_utc"] + datetime.timedelta(days=1)


def test_ingest_yfinance_commodities_writes_schema():
    """T-INGEST-COMMOD / T-SYM-RAWTICKER: commodities partition, schema, ``GC=F`` round-trips."""
    from signal_engine.data.ingest.yfinance_macro import ingest_yfinance_commodities
    from signal_engine.data.store import read_ohlcv

    indexed = _yfinance_df().set_index("Date")
    with mock.patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = indexed
        ingest_yfinance_commodities("GC=F")

    df = read_ohlcv("GC=F")
    assert list(df.columns) == _SCHEMA
    assert df["source"][0] == "yfinance"
    assert df["symbol"][0] == "GC=F"
    assert len(df) == 3
    for row in df.iter_rows(named=True):
        assert row["as_of"] == row["timestamp_utc"] + datetime.timedelta(days=1)


def test_macro_lookahead():
    """T-LOOK-MACRO: as_of filters out future bars on the forex path."""
    from signal_engine.data.ingest.yfinance_macro import ingest_yfinance_forex
    from signal_engine.data.store import read_ohlcv

    indexed = _yfinance_df().set_index("Date")
    with mock.patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = indexed
        ingest_yfinance_forex("GBPUSD=X")

    cutoff = datetime.datetime(2024, 1, 3)
    df = read_ohlcv("GBPUSD=X", as_of=cutoff)
    assert len(df) > 0
    assert df["timestamp_utc"].max() <= cutoff


def test_ingest_dispatch_routes_macro_classes():
    """T-DISPATCH-MACRO: _ingest routes forex/commodities to the matching adapter."""
    from signal_engine.scheduler import run_basket

    # _ingest imports these lazily from yfinance_macro at call time (perf: defer
    # yfinance import), so patch the source module, not a run_basket attribute.
    with (
        mock.patch(
            "signal_engine.data.ingest.yfinance_macro.ingest_yfinance_forex"
        ) as fx,
        mock.patch(
            "signal_engine.data.ingest.yfinance_macro.ingest_yfinance_commodities"
        ) as commod,
    ):
        run_basket._ingest("EURUSD=X", "forex")
        run_basket._ingest("GC=F", "commodities")

    fx.assert_called_once_with("EURUSD=X")
    commod.assert_called_once_with("GC=F")
