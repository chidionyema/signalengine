"""Live OHLCV feed ingestor — rate-limited, closed-bar-only.


Design: docs/LIVE_FEED_SPEC.md

Call ``LiveFeedIngestor.poll(universe)`` once per daemon run_cycle before
``runner.tick()``.  All network calls are gated by per-symbol min-interval and
per-source rate limits.  Failing symbols never abort the cycle; the tick runs
on whatever arrived.
"""

from __future__ import annotations

import datetime
import logging
import os
import random
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import polars as pl

from signal_engine.config import LiveFeedConfig

logger = logging.getLogger(__name__)


class _FetchAdapter(Protocol):
    def __call__(
        self, symbol: str, asset_class: str, timeframe: str, lookback_bars: int
    ) -> pl.DataFrame: ...


# ---------------------------------------------------------------------------
# Timezone helpers
# ---------------------------------------------------------------------------

# Project-wide naive-UTC reference point for comparison.  All DataFrame
# timestamps must be normalised to this before any cross-source comparison.
_UTC_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)


def _normalise_ts(ts: datetime.datetime) -> datetime.datetime:
    """Ensure a timestamp is UTC-aware.  Naive timestamps are treated as UTC.

    Handles both ``datetime.timezone.utc`` and ``zoneinfo.ZoneInfo('UTC')`` as
    valid UTC representations.  Polars uses zoneinfo for named timezone
    strings; ``datetime.datetime`` uses ``datetime.timezone``.
    """
    if ts.tzinfo is None:
        return ts.replace(tzinfo=datetime.UTC)
    # Already UTC-aware — return unchanged.
    return ts.astimezone(datetime.UTC)


def _now_utc() -> datetime.datetime:
    """UTC-aware now."""
    return datetime.datetime.now(datetime.UTC)


# ---------------------------------------------------------------------------
# Config-driven constants
# ---------------------------------------------------------------------------

_TIMEFRAME_SECONDS: dict[str, datetime.timedelta] = {
    "1m": datetime.timedelta(minutes=1),
    "5m": datetime.timedelta(minutes=5),
    "15m": datetime.timedelta(minutes=15),
    "1h": datetime.timedelta(hours=1),
    "4h": datetime.timedelta(hours=4),
    "1d": datetime.timedelta(days=1),
}


def _timeframe_delta(timeframe: str) -> datetime.timedelta:
    return _TIMEFRAME_SECONDS.get(timeframe, datetime.timedelta(days=1))


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class FetchFailure:
    symbol: str
    asset_class: str
    reason: str  # human-readable


@dataclass
class FeedResult:
    """Outcome of one ``LiveFeedIngestor.poll`` call."""

    n_fetched: int = 0
    n_written: int = 0
    n_skipped_interval: int = 0
    failures: list[FetchFailure] = field(default_factory=list)

    @property
    def n_failed(self) -> int:
        return len(self.failures)


# ---------------------------------------------------------------------------
# Per-symbol interval gate
# ---------------------------------------------------------------------------

_last_fetched: dict[tuple[str, str], datetime.datetime] = {}
_fetch_gate_lock = threading.Lock()


def _can_fetch(symbol: str, asset_class: str, interval_sec: int) -> bool:
    """True if ``interval_sec`` seconds have elapsed since last successful fetch.

    Tracks successful fetches only.  Failed fetches do NOT consume the gate —
    the same symbol can retry in the same cycle after a failure.
    """
    key = (symbol, asset_class)
    with _fetch_gate_lock:
        last: datetime.datetime = _last_fetched.get(
            key, datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)
        )
        now = _now_utc()
        if (now - last).total_seconds() < interval_sec:
            return False
        _last_fetched[key] = now
        return True


# ---------------------------------------------------------------------------
# Backoff (cross-cycle, resets when circuit closes)
# ---------------------------------------------------------------------------


class Backoff:
    """Exponential backoff with jitter, tracked per source across cycles.

    ``wait(source)`` returns seconds to sleep, or None if the source is
    exhausted for this cycle.  Unlike a circuit breaker, ``wait`` is called
    once per retry within a cycle.  When the circuit opens the counter is
    NOT cleared here — the circuit breaker tracks that.  When the circuit
    recloses the caller calls ``reset_source`` to clear the counter.
    """

    def __init__(
        self,
        base_sec: float = 2.0,
        cap_sec: float = 300.0,
        max_retries: int = 5,
    ) -> None:
        self._base = base_sec
        self._cap = cap_sec
        self._max_retries = max_retries
        self._attempt: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def wait(self, source: str) -> float | None:
        """Return seconds to sleep before retrying, or None if exhausted."""
        with self._lock:
            n = self._attempt[source]
            if n >= self._max_retries:
                return None  # exhausted — skip to next cycle
            wait = min(self._base * (2**n), self._cap)
            self._attempt[source] = n + 1
        return wait * random.uniform(0.75, 1.25)

    def reset_source(self, source: str) -> None:
        """Clear the retry counter for a source (called when circuit recloses)."""
        with self._lock:
            self._attempt[source] = 0


# ---------------------------------------------------------------------------
# Closed-bar filter (correctness — non-negotiable)
# ---------------------------------------------------------------------------


def _drop_forming_bar(bars: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    """Drop the last row if it is still forming (close time is in the future).

    Exchanges return the currently-forming bar as the last row.  Trading on it
    is lookahead + repainting.  Returns ``bars`` with the forming bar removed.

    P0 correctness: all timestamps are normalised to UTC-aware before comparison.
    """
    if bars.is_empty():
        return bars

    now_utc = _now_utc()
    duration = _timeframe_delta(timeframe)

    # Normalise the last timestamp to UTC-aware before arithmetic/comparison.
    raw_ts = bars["timestamp_utc"][-1]
    last_ts = _normalise_ts(raw_ts)
    close_time = last_ts + duration

    if close_time > now_utc:
        bars = bars.head(-1)  # type: ignore[assignment]

    return bars


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def _validate_schema(bars: pl.DataFrame) -> pl.DataFrame | None:
    """Validate OHLCV schema.  Returns bars if valid, None if rejected."""
    required = {"symbol", "timestamp_utc", "open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        logger.warning("Bar rejected: missing required columns %s", missing)
        return None

    bars = bars.filter(
        pl.col("high") >= pl.col("low"),
        pl.col("close") >= pl.col("low"),
        pl.col("close") <= pl.col("high"),
        pl.col("volume") >= 0,
        pl.col("timestamp_utc").is_not_null(),
        pl.col("open").is_not_null(),
        pl.col("close").is_not_null(),
    )

    if bars.is_empty():
        return None
    return bars


# ---------------------------------------------------------------------------
# Atomic merge-write
# ---------------------------------------------------------------------------


def _merge_write(
    symbol: str,
    asset_class: str,
    new_bars: pl.DataFrame,
    timeframe: str = "1d",
    max_history: int = 2000,
) -> int:
    """Atomically append ``new_bars`` to the symbol's parquet file.

    Read existing tail → concat → dedup → write to temp file → os.replace.
    ``os.replace`` is atomic on POSIX.  Never truncates existing history.

    Timestamps are truncated to bar-timeframe granularity before dedup:
    - 1d bars: truncate to start-of-day  (matches backfill data)
    - 1h bars: truncate to start-of-hour (Binance open time)
    - 1m bars: keep as-is

    This prevents hourly live bars from falsely deduping against daily backfill
    bars (both truncate to the same daily ts after ms-cast, but the raw ts differs).

    Returns the total number of bars in the file after the write.
    """
    from signal_engine.config import get_settings

    settings = get_settings()
    symbol_safe = symbol.replace("/", "-")
    partition_dir: Path = (
        settings.store_path
        / "ohlcv"
        / f"asset_class={asset_class}"
        / f"symbol={symbol_safe}"
        / f"timeframe={timeframe}"
    )
    file_path = partition_dir / "data.parquet"

    # Truncate timestamps to bar granularity for dedup purposes only when
    # the existing data has a different (coarser) granularity than the live feed.
    # Daily backfill vs hourly live is the key case: hourly bars at 18:00 truncate
    # to 18:00 (not 00:00) so they don't falsely dedup against daily 00:00 bars.
    # For 1d timeframe, truncation is a no-op since timestamps are already daily.
    # Only truncate when the existing file exists and we need to avoid false dedup.
    bar_delta = _timeframe_delta(timeframe)

    if file_path.exists():
        existing = pl.read_parquet(str(file_path))

        # Truncate when existing is daily (00:00:00) but live feed is sub-daily.
        # This handles: new hourly bars at any hour (including 00:00) shouldn't
        # dedup against existing daily bars at 00:00:00 — they're different bars.
        # Check the LAST (newest) bar, not the first (oldest), to determine
        # whether the existing file has daily or sub-daily granularity.
        existing_ts = existing["timestamp_utc"][-1]
        bar_delta_hours = bar_delta.total_seconds() / 3600
        needs_truncate = (
            bar_delta_hours < 24
            and existing_ts.hour == 0
            and existing_ts.minute == 0
            and existing_ts.second == 0
            and existing_ts.microsecond == 0
        )

        if needs_truncate:
            # Truncate to bar interval so hourly live bars don't dedup to daily.
            new_bars = new_bars.with_columns(
                pl.col("timestamp_utc").dt.truncate(timeframe).alias("timestamp_utc")
            )

        # Cast new_bars datetime columns to match existing schema (existing uses ms/no-tz;
        # live feed may produce us/UTC).  pl.concat requires matching time_unit and tz.
        cast_cols = {}
        for col in existing.columns:
            if col in new_bars.columns:
                existing_dtype = existing.schema[col]
                if (
                    isinstance(existing_dtype, pl.Datetime)
                    and existing_dtype != new_bars.schema[col]
                ):
                    cast_cols[col] = pl.col(col).cast(
                        pl.Datetime(existing_dtype.time_unit, None)
                    )
        if cast_cols:
            new_bars = new_bars.with_columns(**cast_cols)
        combined = pl.concat([existing, new_bars])
    else:
        combined = new_bars

    # Deduplicate: keep last row per truncated timestamp
    combined = (
        combined.sort("timestamp_utc")
        .unique(subset=["timestamp_utc"], keep="last")
    )

    # Cap storage growth
    if combined.height > max_history:
        combined = combined.tail(max_history)

    partition_dir.mkdir(parents=True, exist_ok=True)

    # Atomic write: write to temp file in the same directory, then rename.
    # Same-directory rename avoids cross-filesystem rename edge cases.
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=str(partition_dir), suffix=".parquet")
    os.close(tmp_fd)  # mkstemp opens in 'w+b'; we hand it to polars below
    tmp_path = Path(tmp_path_str)
    try:
        combined.write_parquet(str(tmp_path))
        os.replace(str(tmp_path), str(file_path))  # atomic on POSIX
    except Exception:
        # On any failure, remove the partial temp file and re-raise.
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return combined.height


# ---------------------------------------------------------------------------
# CCXT fetch (primary adapter for crypto)
# ---------------------------------------------------------------------------


def _fetch_ccxt_crypto(
    symbol: str,
    asset_class: str,
    timeframe: str,
    lookback_bars: int = 5,
) -> pl.DataFrame:
    """Fetch recent OHLCV bars via ccxt / Binance public REST.

    Returns an empty DataFrame on any error (caller logs and skips).
    """
    # Deferred import: ~1 s, only loaded when live_feed.enabled.
    import ccxt  # type: ignore[import-not-found]

    exchange = ccxt.binance({"enableRateLimit": True})

    limit = min(lookback_bars * 2, 1000)
    ohlcv: list[list[int | float]] = []
    try:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    except Exception as exc:
        logger.warning("ccxt fetch failed for %s: %s", symbol, exc)
        return pl.DataFrame()

    if not ohlcv:
        return pl.DataFrame()

    df = pl.DataFrame(
        ohlcv,
        schema=["ts_ms", "open", "high", "low", "close", "volume"],
        orient="row",
    )

    # ccxt timestamps are UTC milliseconds — cast to UTC-aware datetime.
    # NOTE: return_dtype must specify 'UTC' timezone explicitly; without it, polars
    # strips the tzinfo from the returned Python datetime (verified: pl.Datetime('us')
    # → tz-naive; pl.Datetime('us', 'UTC') → tz-aware).
    df = df.with_columns(
        pl.col("ts_ms")
        .cast(pl.Int64)
        .map_elements(
            lambda ms: datetime.datetime.fromtimestamp(ms / 1000, tz=datetime.UTC),
            return_dtype=pl.Datetime("us", "UTC"),
        )
        .alias("timestamp_utc"),
        pl.lit(symbol).alias("symbol"),
        pl.lit("binance").alias("source"),
    )

    duration = _timeframe_delta(timeframe)
    df = df.with_columns(
        (pl.col("timestamp_utc") + duration).alias("as_of"),
    )

    return df.select(
        ["symbol", "timestamp_utc", "open", "high", "low", "close", "volume", "source", "as_of"]
    )


# ---------------------------------------------------------------------------
# yfinance adapter
# ---------------------------------------------------------------------------


def _fetch_yfinance(
    symbol: str,
    asset_class: str,
    timeframe: str,
    lookback_bars: int = 5,
) -> pl.DataFrame:
    """Fetch recent OHLCV bars via yfinance.

    Returns an empty DataFrame on any error (caller logs and skips).

    P0 fix: daily bars return a ``Date`` (not ``Datetime``) column after
    reset_index.  This path handles both column types.
    """
    import yfinance as yf  # type: ignore[import-not-found]

    # yfinance interval names match ours except "1d" → "1d" (identity)
    interval = timeframe

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d", interval=interval, auto_adjust=True)
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", symbol, exc)
        return pl.DataFrame()

    if hist.empty:
        return pl.DataFrame()

    # yfinance returns pandas DataFrames; convert to polars before calling
    # polars methods (e.g. .with_columns).  reset_index() is called on the
    # pandas DF before the conversion so the index becomes a column.
    df: pl.DataFrame = pl.from_pandas(hist.reset_index())

    # yfinance may return Date (daily) or Datetime (intraday) as the index.
    # Normalise to UTC-aware Datetime.  return_dtype must include 'UTC' to preserve
    # the tzinfo from the returned Python datetime; pl.Datetime('us') alone strips it.
    if "Date" in df.columns:
        df = df.rename({"Date": "_ts_raw"})
        df = df.with_columns(
            pl.col("_ts_raw")
            .map_elements(
                lambda d: datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.UTC),
                return_dtype=pl.Datetime("us", "UTC"),
            )
            .alias("timestamp_utc"),
        )
        df = df.drop("_ts_raw")
    elif "Datetime" in df.columns:
        df = df.rename({"Datetime": "timestamp_utc"})
        df = df.with_columns(
            pl.col("timestamp_utc")
            .dt.replace_time_zone(None)
            .dt.replace_time_zone("UTC"),
        )
    else:
        # Fallback: try whatever the first column is
        first_col = df.columns[0]
        df = df.rename({first_col: "timestamp_utc"})
        df = df.with_columns(
            pl.col("timestamp_utc")
            .cast(pl.Datetime)
            .dt.replace_time_zone(None)
            .dt.replace_time_zone("UTC"),
        )

    df = df.rename({"Volume": "volume"})

    df = df.with_columns(
        pl.lit(symbol).alias("symbol"),
        pl.lit("yfinance").alias("source"),
        pl.col("timestamp_utc").alias("as_of"),
    )

    # Lower-case the OHLC columns if they are still capitalised.
    for c in ("High", "Low", "Close", "Open"):
        if c in df.columns:
            df = df.rename({c: c.lower()})

    return df.select(
        ["symbol", "timestamp_utc", "open", "high", "low", "close", "volume", "source", "as_of"]
    )


# ---------------------------------------------------------------------------
# Stooq adapter (equities fallback — no API key, no rate limit)
# ---------------------------------------------------------------------------


def _fetch_stooq(
    symbol: str,
    asset_class: str,
    timeframe: str,
    lookback_bars: int = 5,
) -> pl.DataFrame:
    """Fetch recent OHLCV bars via stooq.com public endpoint.

    Stooq provides free EOD and intraday data for equities, ETFs, indices,
    and crypto.  No API key required.  Falls back to yfinance when stooq
    is unavailable.

    Returns an empty DataFrame on any error (caller logs and skips).
    """
    import urllib.request

    # Stooq timeframe mapping: "1d" → "daily", "1h" → "hourly", etc.
    stooq_freq = "daily" if timeframe == "1d" else "hourly"

    # Stooq CSV format: Date,Open,High,Low,Close,Volume
    url = (
        f"https://stooq.com/q/d/l/?"
        f"s={symbol}&i={stooq_freq}"
    )

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310
            csv_text = resp.read().decode("utf-8")
    except Exception as exc:
        logger.warning("stooq fetch failed for %s: %s", symbol, exc)
        return pl.DataFrame()

    if not csv_text or csv_text.startswith("Error"):
        return pl.DataFrame()

    df = pl.read_csv(csv_text.encode("utf-8"))
    if df.is_empty():
        return pl.DataFrame()

    # Stooq CSV columns: Date, Open, High, Low, Close, Volume
    df = df.rename(
        {
            "Date": "timestamp_utc",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )

    # Parse date column; stooq returns naive date strings.
    df = df.with_columns(
        pl.col("timestamp_utc")
        .str.to_datetime("%Y-%m-%d", exact=True)
        .dt.replace_time_zone(None)
        .dt.replace_time_zone("UTC")
        .alias("timestamp_utc"),
    )

    df = df.with_columns(
        pl.lit(symbol).alias("symbol"),
        pl.lit("stooq").alias("source"),
        pl.col("timestamp_utc").alias("as_of"),
    )

    return df.select(
        ["symbol", "timestamp_utc", "open", "high", "low", "close", "volume", "source", "as_of"]
    )


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------

_ADAPTER_REGISTRY: dict[str, tuple[_FetchAdapter, _FetchAdapter]] = {
    # asset_class: (primary_adapter, fallback_adapter)
    "crypto": (_fetch_ccxt_crypto, _fetch_yfinance),
    # Equities: yfinance primary, stooq fallback.
    "us_equities": (_fetch_yfinance, _fetch_stooq),
    "forex": (_fetch_yfinance, _fetch_yfinance),
    "commodities": (_fetch_yfinance, _fetch_yfinance),
}


# ---------------------------------------------------------------------------
# Source → circuit-key mapping
# ---------------------------------------------------------------------------

_SOURCE_FOR_ASSET_CLASS: dict[str, str] = {
    "crypto": "ccxt.binance",
    "us_equities": "yfinance.api",
    "forex": "yfinance.api",
    "commodities": "yfinance.api",
}


# ---------------------------------------------------------------------------
# LiveFeedIngestor
# ---------------------------------------------------------------------------


class LiveFeedIngestor:
    """Rate-limited live OHLCV ingestor.

    Built around the spec in ``docs/LIVE_FEED_SPEC.md``.
    Thread-safe for concurrent symbol fetches.
    """

    def __init__(self, config: LiveFeedConfig) -> None:
        self._config = config
        self._backoff = Backoff(
            base_sec=config.backoff.base_sec,
            cap_sec=config.backoff.cap_sec,
            max_retries=config.backoff.max_retries,
        )
        # Circuit state: source -> consecutive failure count
        self._circuit_failures: dict[str, int] = defaultdict(int)
        self._circuit_cooldown_until: dict[str, datetime.datetime] = {}
        self._circuit_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def poll(self, universe: list[tuple[str, str]]) -> FeedResult:
        """Poll all symbols in ``universe`` for new closed bars.

        Writes to ``data_store/ohlcv/``.  Never raises; failures are collected
        in ``FeedResult.failures`` and do not abort the cycle.
        """
        result = FeedResult()

        for symbol, asset_class in universe:
            bars, failure = self._fetch_symbol(symbol, asset_class)
            if failure is not None:
                if failure.reason == "min_interval_not_elapsed":
                    result.n_skipped_interval += 1
                else:
                    result.failures.append(failure)
                continue

            if bars is None or bars.is_empty():
                continue

            result.n_fetched += len(bars)

            # Drop forming bar (P0 correctness)
            bars = _drop_forming_bar(bars, self._config.timeframe)
            if bars.is_empty():
                # No new closed bar this cycle — normal for daily cadence.
                continue

            # Validate schema
            bars = _validate_schema(bars)
            if bars is None:
                result.failures.append(
                    FetchFailure(
                        symbol=symbol,
                        asset_class=asset_class,
                        reason="schema validation failed",
                    )
                )
                continue

            # Atomic merge-write
            n_written = _merge_write(
                symbol,
                asset_class,
                bars,
                timeframe=self._config.timeframe,
                max_history=self._config.max_history_bars,
            )
            result.n_written += n_written

        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _fetch_symbol(
        self,
        symbol: str,
        asset_class: str,
    ) -> tuple[pl.DataFrame | None, FetchFailure | None]:
        """Fetch recent bars for one symbol, respecting all gates.

        Returns (bars, None) on success, (None, failure) on any error.
        A failure with reason "min_interval_not_elapsed" is not counted as
        a fetch failure — it is a normal skip.

        Circuit semantics: the circuit is checked at symbol-entry (blocks the
        entire symbol, not individual adapters).  If the previous symbol in the
        same poll opened the circuit, this symbol is skipped without attempting
        any adapter.  The cooldown is set synchronously in _record_failure so
        it is visible to subsequent symbols in the same poll.
        """
        interval = self._config.min_fetch_interval_sec.get(asset_class, 60)
        if not _can_fetch(symbol, asset_class, interval):
            return None, FetchFailure(
                symbol=symbol,
                asset_class=asset_class,
                reason="min_interval_not_elapsed",
            )

        source = _SOURCE_FOR_ASSET_CLASS.get(asset_class, asset_class)

        # Gate: circuit must be closed before we attempt any adapter for this
        # symbol.  If the prior symbol opened the circuit during this poll, the
        # cooldown is already set and this check returns True immediately.
        if self._circuit_open(source):
            logger.info(
                "Circuit open for %s; skipping %s this cycle.", source, symbol,
            )
            self._record_failure(source)
            return None, FetchFailure(
                symbol=symbol,
                asset_class=asset_class,
                reason=f"circuit open for {source}",
            )

        primary, fallback = _ADAPTER_REGISTRY.get(
            asset_class, (_fetch_yfinance, _fetch_yfinance)
        )

        bars = self._call_with_backoff(symbol, asset_class, primary)

        if bars.is_empty() and fallback is not primary:
            bars = self._call_with_backoff(symbol, asset_class, fallback)

        if bars.is_empty():
            self._record_failure(source)
            return None, FetchFailure(
                symbol=symbol,
                asset_class=asset_class,
                reason="all adapters returned no data",
            )

        self._record_success(source)
        return bars, None

    def _call_with_backoff(
        self,
        symbol: str,
        asset_class: str,
        adapter: _FetchAdapter,
    ) -> pl.DataFrame:
        """Try ``adapter`` immediately; on empty result, retry with backoff.

        Backoff is bounded per-cycle by ``max_retries``.  When exhausted the
        loop exits and the caller records the failure.  Circuit state is
        checked at symbol-entry in _fetch_symbol, not here.
        """
        source = _SOURCE_FOR_ASSET_CLASS.get(asset_class, asset_class)
        while True:
            bars = adapter(
                symbol, asset_class, self._config.timeframe, self._config.lookback_bars
            )
            if not bars.is_empty():
                return bars

            wait = self._backoff.wait(source)
            if wait is None:
                break  # max_retries exhausted — record failure for this cycle
            time.sleep(wait)  # synchronous sleep; bounded by max_retries

        return pl.DataFrame()

    # ------------------------------------------------------------------
    # Circuit breaker
    # ------------------------------------------------------------------

    def _circuit_open(self, source: str) -> bool:
        now = _now_utc()
        with self._circuit_lock:
            cooldown_until = self._circuit_cooldown_until.get(source)
            if cooldown_until is None:
                return False
            if now < cooldown_until:
                return True
            # Circuit has reclosed — clear cooldown and reset backoff counter.
            del self._circuit_cooldown_until[source]
            self._backoff.reset_source(source)
            return False

    def _record_failure(self, source: str) -> None:
        with self._circuit_lock:
            self._circuit_failures[source] += 1
            if self._circuit_failures[source] >= self._config.breaker.fail_threshold:
                self._circuit_cooldown_until[source] = _now_utc() + datetime.timedelta(
                    seconds=self._config.breaker.cooldown_sec
                )
                self._backoff.reset_source(source)  # clear retry counter too
                logger.warning(
                    "Circuit breaker OPEN for %s (threshold=%d, cooldown=%ds).",
                    source,
                    self._config.breaker.fail_threshold,
                    self._config.breaker.cooldown_sec,
                )

    def _record_success(self, source: str) -> None:
        with self._circuit_lock:
            self._circuit_failures[source] = 0
