# Live OHLCV Feed Ingest — Specification

**Status**: built and tested. Implementation in `signal_engine/data/live_feed.py`.
Integration in `daemon.py:run_cycle` (live ingest before `runner.tick()`).

---

## §1. Goal and Non-Goal

### Goal
During `run_cycle`, write fresh closed OHLCV bars to `data_store` so that the immediately following `runner.tick()` sees genuinely new bars and produces signals.

### Non-Goals
- Historical backfill (handled by `run_basket` + `run_forward.warmup()`).
- Order-book / trade ticks.
- Any API key dependency (zero-budget constraint throughout).

---

## §2. Integration Point

In `daemon.py:run_cycle()`, one call before `runner.tick()`:

```python
# daemon.py ~run_cycle()
if settings.live_feed.enabled:
    if _live_feed_ingestor is None:
        _live_feed_ingestor = LiveFeedIngestor(settings.live_feed)
    feed_result = _live_feed_ingestor.poll(_universe())
```

`_universe()` is the same `[(symbol, asset_class), ...]` list already built from config. Zero change to `runner.tick()`.

---

## §3. Architecture — `LiveFeedIngestor`

```
LiveFeedIngestor.poll(universe)
│
├── for (symbol, asset_class) in universe:
│   │
│   ├── _can_fetch(symbol, asset_class, interval_sec)  # per-symbol gate
│   │       if False: return FetchFailure("min_interval_not_elapsed")
│   │
│   ├── _circuit_open(source)                           # circuit breaker gate
│   │       if True: _record_failure(); return FetchFailure("circuit open")
│   │
│   ├── bars = _call_with_backoff(primary_adapter)     # retry with backoff
│   │
│   ├── if bars.empty and fallback != primary:
│   │       bars = _call_with_backoff(fallback_adapter)
│   │
│   ├── if bars.empty: _record_failure(); return FetchFailure("all adapters")
│   │
│   ├── _drop_forming_bar(bars)                        # §5 — non-negotiable
│   │
│   ├── _validate_schema(bars)                           # §6
│   │
│   └── _merge_write(symbol, asset_class, bars)        # §7 — atomic
│
└── return FeedResult(n_fetched, n_written, n_skipped_interval, failures)
```

### Adapter registry

| asset_class | Primary | Fallback |
|---|---|---|
| `crypto` | `_fetch_ccxt_crypto` (Binance) | `_fetch_yfinance` |
| `us_equities` | `_fetch_yfinance` | `_fetch_stooq` |
| `forex` | `_fetch_yfinance` | `_fetch_yfinance` (identity) |
| `commodities` | `_fetch_yfinance` | `_fetch_yfinance` (identity) |

Source key used for circuit breaker: `ccxt.binance` for crypto, `yfinance.api` for others.

---

## §4. Per-Symbol Interval Gate

Prevents fetching faster than bar cadence. Tracks successful fetches only — failed fetches do **not** consume the gate (same symbol can retry in the same cycle).

```python
# keyed by (symbol, asset_class), module-level dict
_last_fetched: dict[tuple[str, str], datetime]

def _can_fetch(symbol, asset_class, interval_sec) -> bool:
    key = (symbol, asset_class)
    last = _last_fetched.get(key, UTC_EPOCH)
    if (now_utc() - last).total_seconds() < interval_sec:
        return False
    _last_fetched[key] = now_utc()
    return True
```

Config (`config.yaml`):
```yaml
min_fetch_interval_sec:
  crypto: 60       # Binance/Kraken; 1 tick/min
  us_equities: 120
  forex: 120
  commodities: 120
```

---

## §5. Closed-Bar Rule (correctness — non-negotiable)

Exchanges return the currently-forming bar as the last row. Trading on it = lookahead + repainting. **Always drops the forming bar before any validation or write.**

```python
def _drop_forming_bar(bars, timeframe):
    if bars.is_empty(): return bars
    now_utc = _now_utc()
    last_ts = _normalise_ts(bars["timestamp_utc"][-1])
    close_time = last_ts + _timeframe_delta(timeframe)
    if close_time > now_utc:
        bars = bars.head(-1)
    return bars
```

**Timezone rule**: all timestamps normalized to UTC-aware before comparison. `_normalise_ts()` treats naive timestamps as UTC and converts any timezone to UTC.

---

## §6. Schema Validation

Before merge-write, reject bars that fail OHLCV invariants:

```python
required = {"symbol", "timestamp_utc", "open", "high", "low", "close", "volume"}
bars.filter(
    pl.col("high") >= pl.col("low"),
    pl.col("close") >= pl.col("low"),
    pl.col("close") <= pl.col("high"),
    pl.col("volume") >= 0,
    pl.col("timestamp_utc").is_not_null(),
    pl.col("open").is_not_null(),
    pl.col("close").is_not_null(),
)
```

Failed validation → logged and skipped. Does **not** abort the cycle.

---

## §7. Atomic Merge-Write

Never passes full history to `write_ohlcv`. Pattern: read tail → concat → dedup → write.

```python
def _merge_write(symbol, asset_class, new_bars, max_history=2000):
    file_path = partition_dir / "data.parquet"

    if file_path.exists():
        existing = pl.read_parquet(str(file_path))
        combined = pl.concat([existing, new_bars])
    else:
        combined = new_bars

    combined = (
        combined.sort("timestamp_utc")
        .unique(subset=["timestamp_utc"], keep="last")  # dedup
    )
    if combined.height > max_history:
        combined = combined.tail(max_history)

    # Atomic write: temp file in same directory + os.replace (POSIX atomic)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=partition_dir, suffix=".parquet")
    os.close(tmp_fd)
    combined.write_parquet(tmp_path)
    os.replace(tmp_path, file_path)
```

---

## §8. Rate-Limit Governance

### 8a. Per-source rate limits

| Source | Limit | Mechanism |
|---|---|---|
| ccxt/Binance | ~1200 weight units/min | `enableRateLimit=True` in ccxt |
| yfinance | ≤1 req/2s | Per-symbol interval gate |
| stooq | ≤1 req/5s | Per-symbol interval gate |

### 8b. Exponential backoff (on empty adapter response)

```python
class Backoff:
    def wait(source) -> float | None:
        # Bounded retries per cycle; jitter ±25%; resets when circuit closes
```

Honors `Retry-After` header when present. Exhaustion → `_record_failure()`.

### 8c. Circuit breaker

After `fail_threshold` consecutive failures, circuit opens. All symbols using that source are skipped for `cooldown_sec`.

**Key semantics**:
- Circuit is checked at **symbol-entry** in `_fetch_symbol` — blocks the **entire symbol** before any adapter runs.
- Cooldown is set **synchronously** in `_record_failure` — visible to subsequent symbols in the same poll.
- Backoff counter resets when circuit **recloses** (after cooldown expires).
- Circuit-open skips are counted as **failures** (`n_failed`), not interval skips.

```python
def _record_failure(source):
    with lock:
        self._failures[source] += 1
        if self._failures[source] >= threshold:
            self._cooldown_until[source] = now_utc() + timedelta(cooldown_sec)
            self._backoff.reset_source(source)

def _circuit_open(source) -> bool:
    now = now_utc()
    with lock:
        cooldown = self._cooldown_until.get(source)
        if cooldown is None: return False
        if now < cooldown: return True   # circuit open
        # reclosed — clear state and reset backoff
        del self._cooldown_until[source]
        self._backoff.reset_source(source)
        return False
```

Config:
```yaml
backoff:
  base_sec: 2
  cap_sec: 300
  max_retries: 5
breaker:
  fail_threshold: 4
  cooldown_sec: 600
```

---

## §9. Config (`config.yaml`)

```yaml
live_feed:
  enabled: false           # off by default; flip after §10 review
  timeframe: "1h"         # 1m/1h for demo; 1d for daily production
  lookback_bars: 5        # recent tail only; merged before write
  max_history_bars: 2000  # cap storage growth

  min_fetch_interval_sec:
    crypto: 60
    us_equities: 120
    forex: 120
    commodities: 120

  backoff:
    base_sec: 2
    cap_sec: 300
    max_retries: 5

  breaker:
    fail_threshold: 4
    cooldown_sec: 600
```

Cadence: change `timeframe` only — `1d` for daily production, `1h`/`1m` for intraday demo.

---

## §10. Enabling the Feed

**§10a. Cadence**: set `timeframe` in config.yaml.
- `1d` — daily production. One poll/day. `runner.tick()` sees ≤1 new bar/day. **Correct but slow to observe.**
- `1h` — intraday demo. Binance provides free OHLCV at `1h` without API keys.

**§10b. Enable flag**: flip `live_feed.enabled: true` in config.yaml.
- Gate on OMS founder-fence review before `enabled: true` in production.

---

## §11. Test Coverage

All tests are hermetic — mocked HTTP at the adapter layer, no network, no ambient key dependency. Run with:

```bash
pytest tests/test_live_feed.py -v
```

**53 tests covering:**
- Timezone normalization (R15)
- Closed-bar filter
- Schema validation
- Atomic merge-write (new file, merge, dedup, max_history cap)
- Per-symbol interval gate
- Backoff (exponential, jitter, retry exhaustion)
- Circuit breaker (opens after threshold, cooldown, reclose, backoff reset)
- All three adapters: CCXT, yfinance (daily/intraday), stooq
- End-to-end poll with multiple symbols

---

## Appendix: Known Behaviors

1. **Circuit-open = failure, not interval-skip**: When the circuit blocks a symbol, it calls `_record_failure()` and returns a `FetchFailure`. This is counted in `n_failed`, not `n_skipped_interval`. Only the interval gate produces `n_skipped_interval`.

2. **One FetchFailure per symbol**: `_fetch_symbol` returns exactly one `FetchFailure` regardless of how many internal `_record_failure` calls fired. So `n_failed` = number of symbols that failed.

3. **Fallback skipped when same as primary**: If `fallback is primary`, the fallback branch is skipped entirely. For `forex` and `commodities`, both adapters are `yfinance`.

4. **`datetime.timezone.utc` required**: Python 3.10 compatible. Do not use `datetime.UTC` (added in 3.11).

5. **`_now_utc()` is project-wide "now"**: Used everywhere UTC-aware timestamps are needed. Patching target for tests: `signal_engine.data.live_feed._now_utc`.
