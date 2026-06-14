"""M6 acceptance — equities OHLCV ingest (spec Part 3 + T-SCHEMA / T-LOOK on the equity path).

Proofs (mapped in docs/VERIFICATION_MATRIX.md):
  T-INGEST-EQ-YF    yfinance adapter writes the exact 9-column schema + as_of = ts+1d.
  T-LOOK-EQ-YF      read_ohlcv as_of filters out future equity bars.
  T-INGEST-EQ-STOOQ stooq adapter writes the exact 9-column schema (mocked HTTP, offline).
  T-BND-EQ          the determinism-boundary guard still passes (ingest is outside the core).
"""

from __future__ import annotations

import datetime
from unittest import mock

import pandas as pd


def _yfinance_df() -> pd.DataFrame:
    """Small yfinance-shaped pandas DataFrame (tz-naive Date index after reset)."""
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    return (
        pd.DataFrame(
            {
                "Date": dates,
                "Open": [100.0, 101.0, 102.0],
                "High": [105.0, 106.0, 107.0],
                "Low": [99.0, 100.0, 101.0],
                "Close": [104.0, 105.0, 106.0],
                "Volume": [1_000_000.0, 1_100_000.0, 1_200_000.0],
            }
        )
    )  # NOTE: yfinance is called via .history() which returns an indexed frame; the
    # adapter resets the index. We match that contract by setting Date as a regular col
    # and let the adapter reset_index() it.


def test_ingest_yfinance_writes_schema():
    """T-INGEST-EQ-YF: exact 9-column schema, source='yfinance', as_of=ts+1d."""
    from signal_engine.data.ingest.yfinance_equities import ingest_yfinance_ohlcv
    from signal_engine.data.store import read_ohlcv

    indexed = _yfinance_df().set_index("Date")
    with mock.patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = indexed
        ingest_yfinance_ohlcv("AAPL")

    df = read_ohlcv("AAPL")
    assert list(df.columns) == [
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
    assert df["source"][0] == "yfinance"
    for row in df.iter_rows(named=True):
        assert row["as_of"] == row["timestamp_utc"] + datetime.timedelta(days=1)


def test_yfinance_lookahead():
    """T-LOOK-EQ-YF: as_of filters out future equity bars."""
    from signal_engine.data.ingest.yfinance_equities import ingest_yfinance_ohlcv
    from signal_engine.data.store import read_ohlcv

    indexed = _yfinance_df().set_index("Date")
    with mock.patch("yfinance.Ticker") as mock_ticker:
        mock_ticker.return_value.history.return_value = indexed
        ingest_yfinance_ohlcv("MSFT")

    cutoff = datetime.datetime(2024, 1, 3)
    df = read_ohlcv("MSFT", as_of=cutoff)
    assert len(df) > 0
    for ts in df["timestamp_utc"].to_list():
        assert ts <= cutoff
    # And no row beyond the cutoff.
    assert df["timestamp_utc"].max() <= cutoff


def test_ingest_stooq_writes_schema():
    """T-INGEST-EQ-STOOQ: mocked HTTP, exact 9-column schema, offline-safe."""
    from signal_engine.data.ingest.stooq_equities import ingest_stooq_ohlcv
    from signal_engine.data.store import read_ohlcv

    csv_body = (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-02,100,105,99,104,1000000\n"
        "2024-01-03,101,106,100,105,1100000\n"
        "2024-01-04,102,107,101,106,1200000\n"
    )
    with mock.patch("urllib.request.urlopen") as mock_urlopen:
        mock_resp = mock.MagicMock()
        mock_resp.read.return_value = csv_body.encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp
        ingest_stooq_ohlcv("AAPL")

    df = read_ohlcv("AAPL")
    assert list(df.columns) == [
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
    assert df["source"][0] == "stooq"
    for row in df.iter_rows(named=True):
        assert row["as_of"] == row["timestamp_utc"] + datetime.timedelta(days=1)


def test_stooq_offline_fallback():
    """T-INGEST-EQ-STOOQ (offline): network failure → silent return, no crash, store empty."""
    from signal_engine.data.ingest.stooq_equities import ingest_stooq_ohlcv
    from signal_engine.data.store import read_ohlcv

    with mock.patch("urllib.request.urlopen", side_effect=OSError("no network")):
        ingest_stooq_ohlcv("ZZZZ")  # must not raise

    # No rows written for an unknown symbol after a failed fetch.
    df = read_ohlcv("ZZZZ")
    assert len(df) == 0


def test_t_bnd_still_green():
    """T-BND-EQ: the determinism-boundary guard still passes after M6."""
    from tests.test_import_boundary import test_numeric_core_has_no_llm_imports

    test_numeric_core_has_no_llm_imports()
