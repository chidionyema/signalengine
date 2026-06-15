# Live OHLCV Feed Ingest — Specification

**Status**: designed, not built. Open decisions in §10 require user call before implementation.

---

## §0. The Cadence Trap (read first)

Strategies are fit on daily bars (`universe.bar: 1d`, 1991 bars BTC/ETH/SOL from 2021). A daily bar closes once per day. With a 60-second daemon cycle, `runner.tick()` polls `read_ohlcv_many(symbols, as_of=now)` — it sees at most one new bar per day.

This is **correct**, but watching a live demo do nothing for 24 hours is unsatisfying. Two paths:

- **Daily path** (`1d`): Realistic production cadence. One decision per symbol per day. `runner.tick()` returns early with `n_orders=0` when no new bar has closed. Correct but slow to observe.
- **Intraday path** (`1m`/`1h` via ccxt/Binance): Crypto trades 24/7. Watch real decisions form in minutes. Same strategy logic, faster feedback loop.

The architecture below supports both via `config.yaml`. The intraday path is the recommended demo path. Only `config.yaml` changes between them.

---

## §1. Goal and Non-Goal

### Goal
During `run_cycle`, write fresh closed OHLCV bars to `data_store` so that the immediately following `runner.tick()` (run_forward.py:335) sees genuinely new bars and produces signals.

### Non-Goals
- Historical backfill (already handled by `run_basket` + `run_forward.warmup()`).
- Order-book / trade ticks (spec v2).
- Any API key dependency (zero-budget constraint holds throughout).

---

## §2. Integration Point

In `daemon.py:run_cycle()`, insert one call before `runner.tick()`:

```python
# daemon.py ~line 178
if settings.live_feed.enabled:
    live_feed.poll(universe, settings.live_feed)
```

`universe` is the same `[(symbol, asset_class), ...]` list already built in `run_cycle` from config. Zero change to `runner.tick()` itself — it already polls `read_ohlcv_many` correctly.

---

## §3. Architecture — `LiveFeedIngestor`

```
LiveFeedIngestor.poll(universe, config)
│
├── for (symbol, asset_class) in universe:
│   │
│   ├── if not _can_fetch(symbol, asset_class, config):
│   │       log_skipped(symbol, "min_interval_not_elapsed")
│   │       continue
│   │
│   ├── adapter = ADAPTER_REGISTRY[asset_class]
│   │
│   ├── raw_bars = adapter.fetch_recent(symbol, config.timeframe, lookback=config.lookback_bars)
│   │
│   ├── validated = _validate_schema(raw_bars)        # §6
│   │
│   ├── closed = _drop_forming_bar(validated)       # §4 — non-negotiable
│   │
│   ├── if closed.is_empty():
│   │       continue                               # no new closed bar this cycle
│   │
│   └── _merge_write(symbol, asset_class, closed)   # §5 — idempotent, never truncates
│
└── return FeedResult(n_fetched=N, n_written=N, n_skipped=N, failures=[...])
```

### Adapter registry (mirrors existing ingest functions — no new API clients)

| asset_class | Primary adapter | Fallback adapter |
|---|---|---|
| `crypto` | `ccxt_crypto.ingest_binance_ohlcv` | `ccxt_kraken.ingest_kraken_ohlcv` |
| `us_equities` | `yfinance_equities.ingest_yfinance_ohlcv` | `stooq_equities.ingest_stooq_ohlcv` |
| `forex` | `yfinance_macro.ingest_forex_ohlcv` | — |
| `commodities` | `yfinance_macro.ingest_commodity_ohlcv` | — |

Each adapter wraps the existing ingest function. The only new behavior is: recent-tail fetch + rate-limit governance + closed-bar filtering + merge-write. No new API client code.

---

## §4. Closed-Bar Rule (correctness — non-negotiable)

Exchanges return the currently-forming bar as the last row. Trading on it = lookahead + repainting.

**Rule**: a bar is tradeable only when its close time is confirmed.

```
def _drop_forming_bar(bars: pl.DataFrame, timeframe: str) -> pl.DataFrame:
    """Drop the last row if its close time is in the future."""
    if bars.is_empty():
        return bars

    now_utc = datetime.datetime.now(datetime.UTC)

    # Bar duration from config; default "1d" → 86400s
    bar_duration = _timeframe_to_seconds(timeframe)
    last_ts = bars["timestamp_utc"][-1]

    # Bar is forming if its close time > now
    if last_ts + bar_duration > now_utc:   # type: ignore[operator]
        bars = bars.head(-1)  # drop last row

    return bars
```

Test cases:
1. Last bar closes exactly now → keep (close time == now)
2. Last bar closes 1s in future → drop
3. Last bar closed 1s ago → keep
4. All bars are forming → return empty DataFrame (tick skips this symbol)

---

## §5. Write Path — CRITICAL finding on `write_ohlcv`

**Finding**: `write_ohlcv` (store.py:44) writes the **entire** input DataFrame to `data.parquet`. A live ingest that passes the full 1991-bar history every cycle would rewrite ~6KB per symbol per tick — acceptable at 1/min, wasteful at 1/sec.

**Required approach** — read existing tail, merge, write:

```python
def _merge_write(symbol: str, asset_class: str, new_bars: pl.DataFrame) -> None:
    """
    Read existing tail, merge new bars, deduplicate, write.
    NEVER passes the full history to write_ohlcv — only the tail.
    """
    settings = get_settings()
    store_path = settings.store_path
    symbol_safe = symbol.replace("/", "-")
    partition_dir = (
        store_path
        / "ohlcv"
        / f"asset_class={asset_class}"
        / f"symbol={symbol_safe}"
    )
    file_path = partition_dir / "data.parquet"

    if file_path.exists():
        existing = pl.read_parquet(str(file_path))
        combined = pl.concat([existing, new_bars])
    else:
        combined = new_bars

    # Deduplicate: keep last row per timestamp
    combined = (
        combined
        .sort("timestamp_utc")
        .unique(subset=["timestamp_utc"], keep="last")
    )

    # Optional: trim very old history beyond max_history_bars (configurable)
    max_history = settings.live_feed.max_history_bars  # e.g. 2000
    if combined.height > max_history:
        combined = combined.tail(max_history)

    combined.write_parquet(str(file_path))
```

**`max_history_bars`** in config caps storage growth: 2000 bars × 9 cols × 3 symbols = ~540KB per cycle worst-case. With the intraday path (`1m` bars = 1440/day), a 1-year history = ~525K rows — still fine for local parquet.

---

## §6. Rate-Limit Governance

Rate limits are per **source host**, not per symbol. A shared `RateLimiter` instance governs each source.

### 6a. Token bucket (per source)

```python
class RateLimiter:
    def __init__(self, min_interval_sec: float, burst: int = 1):
        self._interval = min_interval_sec
        self._last_fetch: dict[str, datetime.datetime] = {}
        self._lock = threading.Lock()

    def can_fetch(self, source: str) -> bool:
        with self._lock:
            now = datetime.datetime.now(datetime.UTC)
            last = self._last_fetch.get(source, datetime.datetime.min)
            if (now - last).total_seconds() < self._interval:
                return False
            self._last_fetch[source] = now
            return True
```

### 6b. Per-source limits

| Source | Primary limit | Mechanism |
|---|---|---|
| ccxt/Binance public REST | ~1200/min (weight-based) | `enableRateLimit=True` in ccxt; per-symbol interval gate |
| ccxt/Kraken | ~60/min | Same as above |
| yfinance | ≤1 req/2s | Token bucket |
| stooq | ≤1 req/5s | Token bucket |

### 6c. Exponential backoff (on HTTP 429, 5xx, network error)

```python
class Backoff:
    def __init__(self, base_sec: float = 2.0, cap_sec: float = 300.0, max_retries: int = 5):
        self.base = base_sec
        self.cap = cap_sec
        self.max_retries = max_retries
        self._attempt: dict[str, int] = defaultdict(int)

    def backoff(self, source: str) -> float | None:
        """Return seconds to wait, or None if exhausted."""
        n = self._attempt[source]
        if n >= self.max_retries:
            return None  # circuit open
        wait = min(self.base * (2 ** n), self.cap)
        self._attempt[source] = n + 1
        # Jitter: ±25%
        return wait * random.uniform(0.75, 1.25)
```

Honors `Retry-After` header when present. Falls through to fallback source (yfinance → stooq) after exhaustion.

### 6d. Per-symbol min-fetch interval gate

The daemon ticks every 60 seconds. A daily bar can only close once per day. The primary defense against bans:

```python
_last_fetched: dict[str, datetime.datetime] = {}  # keyed by (symbol, asset_class)

def _can_fetch(symbol: str, asset_class: str, config) -> bool:
    key = (symbol, asset_class)
    interval = config.min_fetch_interval_sec.get(asset_class, 60)
    last = _last_fetched.get(key, datetime.datetime.min)
    elapsed = (datetime.datetime.now(datetime.UTC) - last).total_seconds()
    if elapsed < interval:
        return False
    _last_fetched[key] = datetime.datetime.now(datetime.UTC)
    return True
```

This means **most ticks make zero network calls** — the feed sleeps between bar closes.

### 6e. Circuit breaker

After `config.breaker.fail_threshold` consecutive failures for a source, skip that source for `config.breaker.cooldown_sec` seconds. Log loudly (not silently):

```python
logger.warning(
    "Circuit open for %s (%s failures). Falling back to %s for %.0fs.",
    source, n_failures, fallback, cooldown_sec
)
```

---

## §7. Schema Validation (reject bad bars before writing)

Before merge, validate each bar:

```python
def _validate_schema(bars: pl.DataFrame) -> pl.DataFrame | None:
    required = {"symbol", "timestamp_utc", "open", "high", "low", "close", "volume"}
    if not required.issubset(set(bars.columns)):
        return None  # reject

    bars = bars.filter(
        (pl.col("high") >= pl.col("low")),
        (pl.col("close") >= pl.col("low")),
        (pl.col("close") <= pl.col("high")),
        (pl.col("volume") >= 0),
        pl.col("timestamp_utc").is_not_null(),
    )

    # Reject NaN/None prices
    bars = bars.filter(
        pl.col("open").is_not_null(),
        pl.col("close").is_not_null(),
    )
    return bars
```

A bar failing validation is **logged and skipped** — it does not abort the cycle. The trading loop degrades gracefully to "no new bar → no trade."

---

## §8. Config Additions (config.yaml)

```yaml
live_feed:
  enabled: false                    # off by default; opt-in per §10
  timeframe: "1d"                  # "1d" = daily (production); "1h"/"1m" = intraday (demo)
  lookback_bars: 5                 # recent tail only; merged before write (§5)
  max_history_bars: 2000           # cap storage growth

  min_fetch_interval_sec:          # per asset_class throttle floor (§6d)
    crypto: 60                     # Binance/Kraken; 1 tick/min is fine
    us_equities: 120              # market-hours only; 2 ticks/min
    forex: 120
    commodities: 120

  backoff:
    base_sec: 2                   # exponential backoff base
    cap_sec: 300                  # 5-minute cap
    max_retries: 5                # then circuit breaker opens

  breaker:
    fail_threshold: 4             # consecutive failures before circuit opens
    cooldown_sec: 600             # 10-minute cooldown
```

---

## §9. Health Surface

`run_cycle` returns a `FeedResult` that the daemon logs and surfaces in the heartbeat:

```
LiveFeed: fetched=N, written=N, skipped=N, failed=[{symbol, reason}, ...]
```

A non-zero `failed` count triggers a WARNING log — never silent failure. The heartbeat also records this into `obs.duckdb`.

---

## §10. Open Decisions (require user call — do not build until resolved)

### 10a. Cadence: daily vs intraday
- **Daily** (`timeframe: "1d"`): Realistic production path. One decision/symbol/day. `runner.tick()` correctly returns `n_orders=0` most cycles. Correct but slow to observe.
- **Intraday** (`timeframe: "1h"`): Recommended for demo. Binance/ccxt provides free OHLCV at `1h` without API keys. Same strategy logic. Config change only — no code change.
- **Recommendation**: intraday for demo, daily preserved as production config. Both via same `live_feed` path.

### 10b. Equities fallback: yfinance + stooq, or stooq-only?
- **yfinance + stooq**: yfinance has intraday (1m, last 7 days); stooq is EOD only but IP-bans less aggressively.
- **stooq-only**: No API key, cannot ban IP, but no intraday for equities. Fallback only.
- **Recommendation**: yfinance primary, stooq fallback. Implement stooq adapter when yfinance 429s.

### 10c. Enable flag
- `live_feed.enabled: false` by default (current safe behavior).
- Gate the flag flip on the OMS founder-fence review (parallel workstream).
- When enabled with `timeframe: "1h"`, the intraday demo path is live immediately — no other changes required.

---

## §11. Test Plan (when built)

All tests use mocked HTTP responses — hermetic, no ambient network dependency.

### Unit tests

| Test | Input | Expected |
|---|---|---|
| `_drop_forming_bar` | Last bar closes 1s in future | Last bar removed |
| `_drop_forming_bar` | All bars closed | All bars kept |
| `_validate_schema` | `high < low` | Bar rejected → None |
| `_validate_schema` | Valid bar | Bar passed through |
| Rate limiter | Two calls within interval | Second rejected |
| Backoff | 429 response × 5 | Exponential wait, then None |
| Circuit breaker | 4 failures | Source skipped, fallback used |
| `_can_fetch` | Symbol fetched 30s ago, interval=60s | False |
| `_can_fetch` | Symbol fetched 120s ago, interval=60s | True |
| `_merge_write` | Existing 100 rows + 5 new (1 dup) | 104 rows written |

### Integration tests (mocked adapters)

| Test | Setup | Expected |
|---|---|---|
| New closed bar arrives | Mock adapter returns 1 new closed bar | Bar written; tick() sees exactly 1 new bar |
| Only forming bar arrives | Mock adapter returns 1 forming bar | No bar written; tick() sees 0 new bars |
| Adapter returns 429 | Retry → fallback succeeds | Fallback bar written |
| Adapter exhausted | All sources fail | Cycle completes; warning logged; tick() runs |
| `_merge_write` idempotency | Same bar written twice | 1 row (deduped by timestamp) |
