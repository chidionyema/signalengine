# Tick-Path Performance Audit — 2026-06-15

## Measured Latencies

### Daemon Startup
| Phase | Time |
|---|---|
| Cold import | 1.54s |
| ForwardRunner warmup (455 bars × 3 symbols × 13 strategies) | 0.38s |
| Total to first cycle | ~2.0s |

### Per-Tick (daily bar, 3 symbols, 13 strategies)
| Operation | Cost | Notes |
|---|---|---|
| OHLCV read (persistent DuckDB conn) | 27ms | `_duckdb_con` reused |
| Worldview batch (persistent conn) | 5ms | worldview_state has 0 rows; returns defaults |
| Strategy step() all syms | 0.5ms | Pre-resolved; 0.03ms/strategy/bar |
| OMS submit (sync) | 113ms | Blocks tick; worst case 6s (retry) |
| Metrics record (sync) | 43ms | Blocks tick |
| Venue account | 0.1ms | In-memory |
| **Total** | **~190ms** | Before: ~340ms (83% slower) |

---

## Optimizations Applied (2026-06-15)

### 1. Persistent DuckDB connections
**Files**: `run_forward.py`, `data/store.py`, `data/ingest/worldview_state.py`, `features/read_worldview.py`

ForwardRunner stores two persistent connections:
- `_duckdb_con`: reused for every `read_ohlcv_many` call (~27ms vs 54ms fresh)
- `_wv_con`: reused for every worldview read (~5ms vs 3000ms cold)

Both warmed with no-op queries immediately after opening to avoid DuckDB's ~3s first-query catalog initialization penalty.

`read_ohlcv_many` and `read_worldview` accept an optional `con=` parameter.

### 2. worldview_for_symbols batch
**File**: `run_forward.py`

Moved worldview read outside the per-symbol loop. Single DuckDB query for all symbols instead of N connections.

### 3. `_ensure_schema` path.exists() guard
**File**: `data/ingest/worldview_state.py`

`_ensure_schema(path)` now checks `path.exists()` before opening DuckDB. Reduces overhead from ~100ms to ~0.1ms per call when file exists.

### 4. DuckDB datetime → string literal conversion
**File**: `research/fit_store.py`

DuckDB on this file is ~1000x slower with `?` parameters vs f-string ISO string literals for datetime comparisons. All `FitStore` queries converted.

### 5. Pre-resolved strategy objects
**File**: `run_forward.py`

`StrategyLiveState` now carries pre-resolved `.strategy` and `.model` fields set during warmup. Eliminates 17,784 `registry.get()` calls per warmup (~250ms).

### 6. Lazy module loading
**Files**: `validation/__init__.py`, `execution/__init__.py`, `data/ingest/news_ingest.py`, `data/ingest/ccxt_crypto.py`, `obs/alerts.py`, `scheduler/fit_universe.py`, `scheduler/run_paper.py`

Heavy imports (yfinance, ccxt, requests, fitter, validation) deferred to first use. Saves ~2.4s on daemon cold-start.

### 7. Inline `_universe()` in daemon
**File**: `daemon.py`

Inlined 5-line `_universe()` function to avoid importing `run_basket.py` (which pulls in yfinance/numpy). Saves ~4s.

---

## Remaining Backlog

### HIGH: Async OMS writes
**File**: `execution/oms.py:43`
**Current**: `submit` synchronously opens DuckDB read-write on every order. `write_with_retry` retries up to 120×50ms = **6s worst-case blocking**. Typical: ~113ms.
**Fix**: Queue orders to a background thread. Tick only reads venue state; writes fire-and-forget.
**Savings**: Eliminates worst-case 6s blocking. ~113ms typical.
**Risk**: Low — non-destructive, adds threading.

### HIGH: Metrics buffer flush
**File**: `obs/metrics_sink.py`
**Current**: One DuckDB INSERT per tick (~43ms, synchronous).
**Fix**: In-memory circular buffer; flush every N ticks or T seconds via background thread.
**Savings**: ~43ms/tick eliminated from critical path.
**Risk**: Low — add buffering with configurable flush interval.

### MEDIUM: OMS idempotency check uses read-write lock
**File**: `execution/oms.py:67`
**Current**: `SELECT status FROM oms_ledger WHERE client_order_id = ?` opens DuckDB read-write (exclusive) — blocks all readers.
**Fix**: Use `read_only=True` connection for idempotency SELECT; only upgrade to read-write for the INSERT.
**Savings**: Removes reader-writer contention. ~10ms per order.
**Risk**: Medium — must ensure the read-only and read-write paths don't race.

### MEDIUM: DuckDB write connection reuse
**File**: `obs/_dbio.py`
**Current**: `write_with_retry` opens a fresh connection per write attempt.
**Fix**: One persistent read-write connection per DuckDB file, reused with proper locking.
**Savings**: ~50ms × N writes per tick.
**Risk**: Medium — DuckDB single-writer constraint requires synchronization.

### LOW: worldview_state write path
**File**: `data/ingest/worldview_state.py`
**Current**: `_ensure_schema` + `write_worldview_batch` both open fresh connections.
**Fix**: Reuse writer connection; batch writes into single transaction.
**Savings**: Depends on write frequency (3600s LLM pipeline cadence).
**Risk**: Low.

### INFO: Daily cadence note
Tick runs once per day. Most optimizations only matter at daemon startup and warmup. The per-tick ~35ms is dominated by OHLCV parquet scan (27ms) — further gains require either DuckDB connection pooling across processes or a shared-memory table.

---

## DuckDB Connection Architecture

```
Tick Path (ForwardRunner)
  _duckdb_con  → in-memory DuckDB process, reused for all read_ohlcv_many calls
  _wv_con      → llm_features.duckdb (read-only), reused for worldview reads

OMS (separate process writes to oms.duckdb)
  write_with_retry → fresh read-write connection per call
  Idempotency check: SELECT ... (should be read-only)
  INSERT: ... (needs read-write)

Metrics (same process as tick)
  DuckDB INSERT per record → blocks tick

LLM Pipeline (background thread)
  Writes worldview_state to llm_features.duckdb
  Runs every 3600s
```

## Key Measurement Commands

```bash
# Profile tick latency
uv run python -c "
from signal_engine.scheduler.run_forward import ForwardRunner
import time
r = ForwardRunner(); r.warmup()
t0 = time.perf_counter()
for _ in range(10): r.tick()
print(f'10 ticks: {(time.perf_counter()-t0)*1000:.1f}ms ({(time.perf_counter()-t0)/10*1000:.1f}ms avg)')
"

# Profile per-step costs
uv run python -c "
from signal_engine.scheduler.run_forward import ForwardRunner
import time, datetime
r = ForwardRunner(); r.warmup()
now = datetime.datetime.now(datetime.UTC)
from signal_engine.data.store import read_ohlcv_many
from signal_engine.features.read_worldview import worldview_for_symbols
# OHLCV
t0 = time.perf_counter(); read_ohlcv_many(r.symbols, as_of=now, con=r._duckdb_con)
print(f'OHLCV: {(time.perf_counter()-t0)*1000:.1f}ms')
# Worldview
t0 = time.perf_counter(); worldview_for_symbols(r.symbols, now, con=r._wv_con)
print(f'Worldview: {(time.perf_counter()-t0)*1000:.1f}ms')
"
```
