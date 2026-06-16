"""Hermetic tests for signal_engine/data/live_feed.py.

All tests mock network I/O. No real HTTP requests, no API keys, no ambient
dependencies. Adapter-level tests patch at the source library (ccxt, yfinance,
urllib).  Ingestor-level tests swap adapter entries in _ADAPTER_REGISTRY.

Run with: uv run pytest tests/test_live_feed.py -v
"""

from __future__ import annotations

import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from signal_engine.config import BackoffConfig, BreakerConfig, LiveFeedConfig
from signal_engine.data import live_feed as lf_module
from signal_engine.data.live_feed import (
    _ADAPTER_REGISTRY,
    _SOURCE_FOR_ASSET_CLASS,
    Backoff,
    FeedResult,
    FetchFailure,
    LiveFeedIngestor,
    _drop_forming_bar,
    _fetch_ccxt_crypto,
    _fetch_stooq,
    _fetch_yfinance,
    _last_fetched,
    _merge_write,
    _normalise_ts,
    _now_utc,
    _validate_schema,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_module_state():
    """Clear all module-level mutable state between tests."""
    _last_fetched.clear()
    yield


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime.datetime:
    return datetime.datetime(year, month, day, hour, minute, tzinfo=datetime.UTC)


def _naive(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime.datetime:
    return datetime.datetime(year, month, day, hour, minute)


def _df(
    *rows: tuple[str, datetime.datetime, float, float, float, float, float],
) -> pl.DataFrame:
    """Build a deterministic OHLCV DataFrame with UTC-aware timestamps."""
    return pl.DataFrame([
        {
            "symbol": r[0],
            "timestamp_utc": r[1],
            "open": r[2],
            "high": r[3],
            "low": r[4],
            "close": r[5],
            "volume": r[6],
            "source": "test",
            "as_of": r[1],
        }
        for r in rows
    ])


def _assert_utc_aware(ts: datetime.datetime, msg: str = "") -> None:
    """Assert a timestamp is UTC-aware (zoneinfo or datetime.timezone are both fine)."""
    assert ts.tzinfo is not None, f"{msg}: timestamp {ts!r} is naive"


# ---------------------------------------------------------------------------
# R15 — Timezone normalisation
# ---------------------------------------------------------------------------

class TestNormaliseTs:
    def test_naive_gets_tz(self):
        ts = _naive(2024, 1, 1, 12, 0)
        assert ts.tzinfo is None
        result = _normalise_ts(ts)
        assert result.tzinfo is not None

    def test_datetime_timezone_utc_preserved(self):
        ts = _utc(2024, 1, 1, 12, 0)
        assert _normalise_ts(ts) == ts

    def test_other_zone_converted_to_utc(self):
        eastern = datetime.timezone(datetime.timedelta(hours=-5))
        ts = datetime.datetime(2024, 1, 1, 7, 0, tzinfo=eastern)
        result = _normalise_ts(ts)
        assert result.tzinfo == datetime.UTC

    def test_zoneinfo_utc_accepted(self):
        """polars uses zoneinfo.ZoneInfo for named timezone strings."""
        import zoneinfo
        ts = datetime.datetime(2024, 1, 1, tzinfo=zoneinfo.ZoneInfo("UTC"))
        assert _normalise_ts(ts).tzinfo is not None


class TestNowUtc:
    def test_now_is_aware_utc(self):
        assert _now_utc().tzinfo == datetime.UTC


# ---------------------------------------------------------------------------
# R15 — Closed-bar filter (correctness — non-negotiable)
# ---------------------------------------------------------------------------

class TestDropFormingBar:
    def test_forming_bar_removed(self):
        """Last bar still forming → dropped."""
        now = _utc(2024, 6, 14, 10, 30)  # 1h bar closes at 11:00
        bar_time = _utc(2024, 6, 14, 10, 0)
        bars = _df(("BTC/USDT", bar_time, 100.0, 105.0, 99.0, 103.0, 1000.0))
        with patch.object(lf_module, "_now_utc", return_value=now):
            result = _drop_forming_bar(bars, "1h")
        assert result.height == 0

    def test_closed_bar_kept(self):
        """Closed bar → kept."""
        now = _utc(2024, 6, 14, 11, 5)  # 1h bar closed at 11:00
        bar_time = _utc(2024, 6, 14, 10, 0)
        bars = _df(("BTC/USDT", bar_time, 100.0, 105.0, 99.0, 103.0, 1000.0))
        with patch.object(lf_module, "_now_utc", return_value=now):
            result = _drop_forming_bar(bars, "1h")
        assert result.height == 1

    def test_multiple_bars_last_forming(self):
        """Only the last (forming) bar is dropped."""
        now = _utc(2024, 6, 14, 10, 30)
        closed = _utc(2024, 6, 14, 9, 0)
        forming = _utc(2024, 6, 14, 10, 0)
        bars = _df(
            ("BTC/USDT", closed, 100.0, 102.0, 99.0, 101.0, 500.0),
            ("BTC/USDT", forming, 101.0, 105.0, 100.0, 103.0, 1000.0),
        )
        with patch.object(lf_module, "_now_utc", return_value=now):
            result = _drop_forming_bar(bars, "1h")
        assert result.height == 1
        assert result["timestamp_utc"][0] == closed

    def test_tz_naive_input_normalised(self):
        """Naive timestamps normalised before comparison (L1 regression test)."""
        now = _utc(2024, 6, 14, 11, 5)
        naive_bar = _naive(2024, 6, 14, 10, 0)
        bars = _df(("BTC/USDT", naive_bar, 100.0, 105.0, 99.0, 103.0, 1000.0))
        with patch.object(lf_module, "_now_utc", return_value=now):
            result = _drop_forming_bar(bars, "1h")
        assert result.height == 1  # closed bar kept; no TypeError

    def test_zoneinfo_utc_normalised(self):
        """zoneinfo.ZoneInfo timestamps are also normalised."""
        import zoneinfo
        now = _utc(2024, 6, 14, 11, 5)
        zi_bar = datetime.datetime(2024, 6, 14, 10, 0, tzinfo=zoneinfo.ZoneInfo("UTC"))
        bars = _df(("BTC/USDT", zi_bar, 100.0, 105.0, 99.0, 103.0, 1000.0))
        with patch.object(lf_module, "_now_utc", return_value=now):
            result = _drop_forming_bar(bars, "1h")
        assert result.height == 1

    def test_empty_df_unchanged(self):
        result = _drop_forming_bar(pl.DataFrame(), "1h")
        assert result.height == 0

    def test_daily_closed_bar_kept(self):
        """Daily bar closed before now → kept."""
        now = _utc(2024, 6, 14, 10, 0)
        bar_time = _utc(2024, 6, 13, 0, 0)
        bars = _df(("AAPL", bar_time, 190.0, 192.0, 189.0, 191.0, 50_000.0))
        with patch.object(lf_module, "_now_utc", return_value=now):
            result = _drop_forming_bar(bars, "1d")
        assert result.height == 1


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class TestValidateSchema:
    def test_valid_bars_pass(self):
        bars = _df(("BTC/USDT", _utc(2024, 6, 14), 100.0, 105.0, 99.0, 103.0, 1000.0))
        result = _validate_schema(bars)
        assert result is not None and result.height == 1

    def test_missing_column_rejected(self):
        df = pl.DataFrame({"symbol": ["BTC/USDT"], "open": [100.0]})
        assert _validate_schema(df) is None

    def test_high_below_low_rejected(self):
        bars = _df(("BTC/USDT", _utc(2024, 6, 14), 105.0, 100.0, 99.0, 103.0, 1000.0))
        assert _validate_schema(bars) is None

    def test_close_above_high_rejected(self):
        bars = _df(("BTC/USDT", _utc(2024, 6, 14), 100.0, 105.0, 99.0, 106.0, 1000.0))
        assert _validate_schema(bars) is None

    def test_negative_volume_rejected(self):
        bars = _df(("BTC/USDT", _utc(2024, 6, 14), 100.0, 105.0, 99.0, 103.0, -10.0))
        assert _validate_schema(bars) is None

    def test_null_close_rejected(self):
        bars = pl.DataFrame({
            "symbol": ["BTC/USDT"],
            "timestamp_utc": [_utc(2024, 6, 14)],
            "open": [100.0],
            "high": [105.0],
            "low": [99.0],
            "close": [None],
            "volume": [1000.0],
        })
        assert _validate_schema(bars) is None


# ---------------------------------------------------------------------------
# Atomic merge-write
# ---------------------------------------------------------------------------

class TestMergeWrite:
    def test_new_file_written(self, tmp_path: Path):
        bars = _df(("ETH/USDT", _utc(2024, 6, 14), 200.0, 210.0, 195.0, 205.0, 2000.0))
        with patch("signal_engine.config.get_settings") as mock_settings:
            mock_settings.return_value.store_path = tmp_path
            n = _merge_write("ETH/USDT", "crypto", bars, max_history=2000)
        assert n == 1
        assert (
            tmp_path
            / "ohlcv/asset_class=crypto/symbol=ETH-USDT/timeframe=1d/data.parquet"
        ).exists()

    def test_existing_file_merged(self, tmp_path: Path):
        old_bar = _df(("BTC/USDT", _utc(2024, 6, 13), 100.0, 102.0, 99.0, 101.0, 500.0))
        new_bar = _df(("BTC/USDT", _utc(2024, 6, 14), 101.0, 103.0, 100.0, 102.0, 600.0))
        with patch("signal_engine.config.get_settings") as mock_settings:
            mock_settings.return_value.store_path = tmp_path
            _merge_write("BTC/USDT", "crypto", old_bar, max_history=2000)
            n = _merge_write("BTC/USDT", "crypto", new_bar, max_history=2000)
        assert n == 2

    def test_dedup_by_timestamp(self, tmp_path: Path):
        bar1 = _df(("BTC/USDT", _utc(2024, 6, 14), 100.0, 105.0, 99.0, 103.0, 1000.0))
        bar2 = _df(("BTC/USDT", _utc(2024, 6, 14), 100.0, 106.0, 99.0, 104.0, 1500.0))
        with patch("signal_engine.config.get_settings") as mock_settings:
            mock_settings.return_value.store_path = tmp_path
            _merge_write("BTC/USDT", "crypto", bar1, max_history=2000)
            n = _merge_write("BTC/USDT", "crypto", bar2, max_history=2000)
        assert n == 1  # same timestamp, last one wins

    def test_max_history_capped(self, tmp_path: Path):
        bars = pl.DataFrame({
            "symbol": ["BTC/USDT"] * 100,
            "timestamp_utc": [_utc(2024, 1, 1) + datetime.timedelta(hours=i) for i in range(100)],
            "open": [100.0] * 100,
            "high": [105.0] * 100,
            "low": [99.0] * 100,
            "close": [103.0] * 100,
            "volume": [1000.0] * 100,
            "source": ["test"] * 100,
            "as_of": [_utc(2024, 1, 1) + datetime.timedelta(hours=i) for i in range(100)],
        })
        with patch("signal_engine.config.get_settings") as mock_settings:
            mock_settings.return_value.store_path = tmp_path
            n = _merge_write("BTC/USDT", "crypto", bars, max_history=50)
        assert n == 50


# ---------------------------------------------------------------------------
# Backoff
# ---------------------------------------------------------------------------

class TestBackoff:
    def test_first_wait_is_base(self):
        b = Backoff(base_sec=1.0, cap_sec=10.0, max_retries=5)
        wait = b.wait("x")
        assert wait is not None and 0.75 <= wait <= 1.25

    def test_exponential_growth(self):
        b = Backoff(base_sec=1.0, cap_sec=100.0, max_retries=5)
        w1 = b.wait("x")
        w2 = b.wait("x")
        assert w2 > w1

    def test_exhausted_returns_none(self):
        b = Backoff(base_sec=0.01, cap_sec=1.0, max_retries=3)
        for _ in range(3):
            b.wait("x")
        assert b.wait("x") is None

    def test_reset_source_clears_counter(self):
        b = Backoff(base_sec=0.01, cap_sec=1.0, max_retries=3)
        for _ in range(3):
            b.wait("x")
        assert b.wait("x") is None  # exhausted
        b.reset_source("x")
        assert b.wait("x") is not None  # reset


# ---------------------------------------------------------------------------
# Ingestor — swap adapter entries in _ADAPTER_REGISTRY
#
# _ADAPTER_REGISTRY is a module-level dict.  Swapping its values lets the
# ingestor exercise its own logic (gate, backoff, circuit, merge) with
# deterministic fake adapters — no network, no mocking at the library level.
# ---------------------------------------------------------------------------

class TestLiveFeedIngestor:
    def _swap(self, asset_class: str, primary, fallback):
        """Temporarily replace (primary, fallback) for an asset class."""
        orig = _ADAPTER_REGISTRY[asset_class]
        _ADAPTER_REGISTRY[asset_class] = (primary, fallback)
        return orig

    def _restore(self, asset_class: str, orig: tuple):
        _ADAPTER_REGISTRY[asset_class] = orig

    # ---------------------------------------------------------------------------
    # Shared fixtures for ingestor tests
    # ---------------------------------------------------------------------------

    @staticmethod
    def _bars():
        return _df(("BTC/USDT", _utc(2024, 6, 14, 10, 0), 100.0, 105.0, 99.0, 103.0, 1000.0))

    # ---------------------------------------------------------------------------
    # Tests
    # ---------------------------------------------------------------------------

    def test_poll_returns_bars(self, tmp_path: Path):
        """Full cycle: fetch → drop forming → validate → write."""
        now = _utc(2024, 6, 14, 11, 5)
        fake = MagicMock(return_value=self._bars())
        orig = self._swap("crypto", fake, fake)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=3),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=now):
                with patch("signal_engine.config.get_settings") as ms:
                    ms.return_value.store_path = tmp_path
                    result = ingestor.poll([("BTC/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert result.n_fetched == 1
        assert result.n_written >= 1
        assert result.n_failed == 0

    def test_failed_adapter_records_failure(self):
        fake = MagicMock(return_value=pl.DataFrame())
        orig = self._swap("crypto", fake, fake)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 60},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=0),
                breaker=BreakerConfig(fail_threshold=2, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            result = ingestor.poll([("BTC/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert result.n_failed == 1
        assert result.failures[0].reason == "all adapters returned no data"

    def test_interval_gate_prevents_immediate_retry(self):
        """Same symbol can't be fetched twice within min_fetch_interval_sec."""
        call_count = 0
        def counting(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return self._bars()
        orig = self._swap("crypto", counting, counting)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=0),
                breaker=BreakerConfig(fail_threshold=2, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 11, 5)):
                ingestor.poll([("BTC/USDT", "crypto")])
                ingestor.poll([("BTC/USDT", "crypto")])  # same symbol, interval not elapsed
        finally:
            self._restore("crypto", orig)
        assert call_count == 1

    def test_failed_fetch_does_not_consume_interval_gate(self):
        """Failed fetch does not prevent retry in same cycle (R20 regression test)."""
        call_count = 0
        def fail_then_succeed(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return pl.DataFrame()
            return self._bars()
        orig = self._swap("crypto", fail_then_succeed, fail_then_succeed)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=3),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 11, 5)):
                result = ingestor.poll([("BTC/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert call_count >= 2
        assert result.n_fetched == 1

    def test_forming_bar_not_written(self, tmp_path: Path):
        forming = _df(("BTC/USDT", _utc(2024, 6, 14, 10, 0), 100.0, 105.0, 99.0, 103.0, 1000.0))
        orig = self._swap(
            "crypto", MagicMock(return_value=forming),
            MagicMock(return_value=forming),
        )
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=3),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 10, 30)):
                with patch("signal_engine.config.get_settings") as ms:
                    ms.return_value.store_path = tmp_path
                    result = ingestor.poll([("BTC/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert result.n_fetched == 1
        assert result.n_written == 0
        assert result.n_failed == 0

    def test_schema_validation_failure_recorded(self, tmp_path: Path):
        bad_bars = _df(("BTC/USDT", _utc(2024, 6, 14), 100.0, 90.0, 99.0, 95.0, 1000.0))  # H < L
        orig = self._swap(
            "crypto", MagicMock(return_value=bad_bars),
            MagicMock(return_value=bad_bars),
        )
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=3),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 12, 0)):
                with patch("signal_engine.config.get_settings") as ms:
                    ms.return_value.store_path = tmp_path
                    result = ingestor.poll([("BTC/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert result.n_failed == 1
        assert result.failures[0].reason == "schema validation failed"
        assert result.n_written == 0

    def test_fallback_used_when_primary_empty(self, tmp_path: Path):
        """When primary returns empty, fallback is tried (L4 regression test)."""
        primary_calls = 0
        fallback_calls = 0
        def primary(*args, **kwargs):
            nonlocal primary_calls
            primary_calls += 1
            return pl.DataFrame()
        def fallback(*args, **kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            return self._bars()
        orig = self._swap("crypto", primary, fallback)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=0),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 11, 5)):
                with patch("signal_engine.config.get_settings") as ms:
                    ms.return_value.store_path = tmp_path
                    result = ingestor.poll([("BTC/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert primary_calls == 1
        assert fallback_calls == 1
        assert result.n_fetched == 1

    def test_empty_universe_returns_empty_result(self):
        config = LiveFeedConfig(
            enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
            min_fetch_interval_sec={"crypto": 60},
            backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=0),
            breaker=BreakerConfig(fail_threshold=2, cooldown_sec=30),
        )
        ingestor = LiveFeedIngestor(config)
        result = ingestor.poll([])
        assert result.n_fetched == 0 and result.n_written == 0 and result.n_failed == 0

    def test_multiple_symbols_all_fetched(self, tmp_path: Path):
        orig = self._swap(
            "crypto",
            MagicMock(return_value=self._bars()),
            MagicMock(return_value=self._bars()),
        )
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=3),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 11, 5)):
                with patch("signal_engine.config.get_settings") as ms:
                    ms.return_value.store_path = tmp_path
                    result = ingestor.poll([("BTC/USDT", "crypto"), ("ETH/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        assert result.n_fetched == 2

    def test_skipped_interval_not_counted_as_failure(self):
        orig = self._swap(
            "crypto",
            MagicMock(return_value=self._bars()),
            MagicMock(return_value=self._bars()),
        )
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=3),
                breaker=BreakerConfig(fail_threshold=10, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            with patch.object(lf_module, "_now_utc", return_value=_utc(2024, 6, 14, 11, 5)):
                ingestor.poll([("BTC/USDT", "crypto")])
                result = ingestor.poll([("BTC/USDT", "crypto")])  # same symbol
        finally:
            self._restore("crypto", orig)
        assert result.n_skipped_interval == 1
        assert result.n_failed == 0

    def test_circuit_breaker_opens_after_threshold(self):
        """After fail_threshold failures, circuit opens and subsequent polls skip.

        The circuit requires 2 distinct failure events to open.  With 2 symbols:
        - BTC: primary fails (1), fallback fails (2) → circuit opens with cooldown=30s
        - ETH: circuit open → records circuit-open failure, skipped
        - SOL: same — records circuit-open failure, skipped
        """
        # Use two distinct mocks so fallback is not skipped (primary is not fallback).
        empty_primary = MagicMock(return_value=pl.DataFrame())
        empty_fallback = MagicMock(return_value=pl.DataFrame())
        orig = self._swap("crypto", empty_primary, empty_fallback)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                # max_retries=0: 1 call per adapter = 1 failure per symbol
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=0),
                # 2 failures needed to trip: primary fails + fallback fails
                breaker=BreakerConfig(fail_threshold=2, cooldown_sec=30),
            )
            ingestor = LiveFeedIngestor(config)
            # Mock datetime.datetime.now so _now_utc() returns a fixed UTC time.
            # _record_failure sets cooldown = mocked_now + 30s.
            # _circuit_open checks: mocked_now < mocked_now + 30s → circuit open.
            fixed_now = datetime.datetime(2024, 6, 14, 11, 0, tzinfo=datetime.UTC)
            with patch.object(lf_module, '_now_utc', return_value=fixed_now):
                r1 = ingestor.poll([("BTC/USDT", "crypto"), ("ETH/USDT", "crypto")])
                r2 = ingestor.poll([("SOL/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        # BTC: primary fails (1) + fallback fails (2) → circuit opens (cooldown=30s)
        # ETH: circuit open check at symbol-entry → records circuit-open failure, skipped
        # r1 has 2 symbols (BTC, ETH) = 2 failures.
        assert r1.n_failed == 2
        assert r1.n_skipped_interval == 0
        # SOL (poll 2): circuit still open → records circuit-open failure
        assert r2.n_failed == 1

    def test_circuit_recloses_after_cooldown(self):
        """After cooldown expires (cooldown=0s), circuit recloses and subsequent polls resume.

        cooldown=0s means the cooldown expires immediately.  The circuit opens after BTC's
        second failure but recloses before ETH checks it.  ETH therefore runs normally.
        """
        # Use two distinct mocks so fallback is not skipped (primary is not fallback).
        empty_primary = MagicMock(return_value=pl.DataFrame())
        empty_fallback = MagicMock(return_value=pl.DataFrame())
        orig = self._swap("crypto", empty_primary, empty_fallback)
        try:
            config = LiveFeedConfig(
                enabled=True, timeframe="1h", lookback_bars=5, max_history_bars=2000,
                min_fetch_interval_sec={"crypto": 10},
                backoff=BackoffConfig(base_sec=0.1, cap_sec=1.0, max_retries=0),
                breaker=BreakerConfig(fail_threshold=2, cooldown_sec=0),
            )
            ingestor = LiveFeedIngestor(config)
            fixed_now = datetime.datetime(2024, 6, 14, 11, 0, tzinfo=datetime.UTC)
            with patch.object(lf_module, '_now_utc', return_value=fixed_now):
                # Poll 1: BTC (2 failures → circuit opens with cooldown=0s, expires immediately)
                # ETH: cooldown expired → circuit closed → runs primary + fallback = 2 failures
                r1 = ingestor.poll([("BTC/USDT", "crypto"), ("ETH/USDT", "crypto")])
                # Poll 2: cooldown was 0s → circuit reclosed between polls. Backoff reset.
                # SOL: circuit closed → runs primary (1) + fallback (1) = 2 failures
                r2 = ingestor.poll([("SOL/USDT", "crypto")])
        finally:
            self._restore("crypto", orig)
        # Poll 1: cooldown=0s expires immediately (T+0). BTC opens circuit, cooldown set to T+0.
        # ETH: _circuit_open(T+0) < cooldown(T+0) is FALSE → circuit is closed → ETH runs normally.
        # Each symbol returns one FetchFailure, regardless of internal _record_failure calls.
        # r1: 2 symbols = 2 failures (BTC, ETH).
        assert r1.n_failed == 2
        assert r1.n_skipped_interval == 0
        # Poll 2: cooldown was 0s → circuit reclosed between polls. Backoff reset.
        # SOL: 1 symbol = 1 failure.
        assert r2.n_failed == 1


# ---------------------------------------------------------------------------
# CCXT adapter — patch ccxt.binance at the ccxt module
# ---------------------------------------------------------------------------

class TestCCXT:
    def test_parsed_columns_utc_aware(self):
        """ccxt returns [[ts_ms, O, H, L, C, V]]; timestamps must be UTC-aware."""
        mock_ohlcv = [
            [1718304000000, 100.0, 105.0, 99.0, 103.0, 1000.0],
            [1718307600000, 103.0, 108.0, 102.0, 106.0, 1200.0],
        ]
        import ccxt
        with patch.object(ccxt, "binance") as mock_cls:
            mock_exchange = MagicMock()
            mock_exchange.fetch_ohlcv.return_value = mock_ohlcv
            mock_cls.return_value = mock_exchange
            df = _fetch_ccxt_crypto("BTC/USDT", "crypto", "1h", 5)
        assert df.columns == [
            "symbol", "timestamp_utc", "open", "high", "low", "close",
            "volume", "source", "as_of",
        ]
        assert df.height == 2
        assert df["symbol"][0] == "BTC/USDT"
        assert df["source"][0] == "binance"
        _assert_utc_aware(df["timestamp_utc"][0], "ccxt timestamp_utc")

    def test_empty_on_fetch_error(self):
        import ccxt
        with patch.object(ccxt, "binance") as mock_cls:
            mock_exchange = MagicMock()
            mock_exchange.fetch_ohlcv.side_effect = Exception("rate limited")
            mock_cls.return_value = mock_exchange
            df = _fetch_ccxt_crypto("BTC/USDT", "crypto", "1h", 5)
        assert df.is_empty()

    def test_empty_on_no_data(self):
        import ccxt
        with patch.object(ccxt, "binance") as mock_cls:
            mock_exchange = MagicMock()
            mock_exchange.fetch_ohlcv.return_value = []
            mock_cls.return_value = mock_exchange
            df = _fetch_ccxt_crypto("BTC/USDT", "crypto", "1h", 5)
        assert df.is_empty()


# ---------------------------------------------------------------------------
# yfinance adapter — patch yfinance.Ticker at the yfinance module
# ---------------------------------------------------------------------------

class TestYfinance:
    def test_daily_date_column_parsed(self):
        """yfinance daily returns Date column (not Datetime) — L2 regression test."""
        import pandas as pd
        import yfinance as yf
        mock_hist = pd.DataFrame({
            "Date": [datetime.date(2024, 6, 13), datetime.date(2024, 6, 14)],
            "Open": [190.0, 191.0],
            "High": [192.0, 193.0],
            "Low": [189.0, 190.0],
            "Close": [191.0, 192.0],
            "Volume": [50_000, 48_000],
        })
        with patch.object(yf, "Ticker") as mock_cls:
            mock_ticker = MagicMock()
            mock_ticker.history.return_value = mock_hist
            mock_cls.return_value = mock_ticker
            df = _fetch_yfinance("AAPL", "us_equities", "1d", 5)
        assert "timestamp_utc" in df.columns
        assert df.height == 2
        _assert_utc_aware(df["timestamp_utc"][0], "yfinance daily timestamp_utc")

    def test_intraday_datetime_column_parsed(self):
        """yfinance intraday returns Datetime column."""
        import pandas as pd
        import yfinance as yf
        mock_hist = pd.DataFrame({
            "Datetime": pd.date_range("2024-06-14 09:30", periods=2, freq="h", tz="UTC"),
            "Open": [190.0, 191.0],
            "High": [192.0, 193.0],
            "Low": [189.0, 190.0],
            "Close": [191.0, 192.0],
            "Volume": [50_000, 48_000],
        })
        with patch.object(yf, "Ticker") as mock_cls:
            mock_ticker = MagicMock()
            mock_ticker.history.return_value = mock_hist
            mock_cls.return_value = mock_ticker
            df = _fetch_yfinance("AAPL", "us_equities", "1h", 5)
        assert "timestamp_utc" in df.columns
        assert df.height == 2
        _assert_utc_aware(df["timestamp_utc"][0], "yfinance intraday timestamp_utc")

    def test_empty_on_error(self):
        import yfinance as yf
        with patch.object(yf, "Ticker", side_effect=Exception("network error")):
            df = _fetch_yfinance("AAPL", "us_equities", "1d", 5)
        assert df.is_empty()


# ---------------------------------------------------------------------------
# Stooq adapter — patch urllib.request.urlopen
# ---------------------------------------------------------------------------

class TestStooq:
    def test_parses_csv_timestamp_utc_aware(self):
        csv = b"Date,Open,High,Low,Close,Volume\n2024-06-13,190,192,189,191,50000\n"
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = csv
            mock_response.__enter__ = MagicMock(return_value=mock_response)
            mock_response.__exit__ = MagicMock(return_value=False)
            mock_urlopen.return_value = mock_response
            df = _fetch_stooq("AAPL", "us_equities", "1d", 5)
        assert "timestamp_utc" in df.columns
        assert df.height == 1
        _assert_utc_aware(df["timestamp_utc"][0], "stooq timestamp_utc")

    def test_empty_on_connection_error(self):
        with patch("urllib.request.urlopen", side_effect=Exception("refused")):
            df = _fetch_stooq("AAPL", "us_equities", "1d", 5)
        assert df.is_empty()

    def test_empty_on_error_response(self):
        with patch("urllib.request.urlopen") as mock_urlopen:
            mock_response = MagicMock()
            mock_response.read.return_value = b"Error,Symbol not found"
            mock_response.__enter__ = MagicMock(return_value=mock_response)
            mock_response.__exit__ = MagicMock(return_value=False)
            mock_urlopen.return_value = mock_response
            df = _fetch_stooq("AAPL", "us_equities", "1d", 5)
        assert df.is_empty()


# ---------------------------------------------------------------------------
# FeedResult dataclass
# ---------------------------------------------------------------------------

class TestFeedResult:
    def test_n_failed_property(self):
        result = FeedResult(
            n_fetched=3, n_written=2, n_skipped_interval=1,
            failures=[FetchFailure(symbol="X", asset_class="crypto", reason="test")],
        )
        assert result.n_failed == 1

    def test_defaults(self):
        result = FeedResult()
        assert result.n_fetched == 0 and result.n_written == 0
        assert result.n_skipped_interval == 0 and result.n_failed == 0


# ---------------------------------------------------------------------------
# Adapter registry correctness
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_crypto_primary_is_ccxt_fallback_is_yfinance(self):
        primary, fallback = _ADAPTER_REGISTRY["crypto"]
        assert primary.__name__ == "_fetch_ccxt_crypto"
        assert fallback.__name__ == "_fetch_yfinance"

    def test_equities_primary_is_yfinance_fallback_is_stooq(self):
        """Stooq is the equities fallback (L4 regression test)."""
        primary, fallback = _ADAPTER_REGISTRY["us_equities"]
        assert primary.__name__ == "_fetch_yfinance"
        assert fallback.__name__ == "_fetch_stooq"

    def test_source_mapping_crypto_is_ccxt(self):
        assert _SOURCE_FOR_ASSET_CLASS["crypto"] == "ccxt.binance"

    def test_source_mapping_equities_is_yfinance(self):
        assert _SOURCE_FOR_ASSET_CLASS["us_equities"] == "yfinance.api"
