# Signal Engine — Agent Rules

> These rules exist because each one caught a real bug that shipped or would have shipped.
> They are not stylistic preferences — they each have a concrete failure mode from this codebase.

---

## Type Safety

### R1 — Never annotate a return type you haven't verified against actual returns
**Prevents:** B3 — `_scope_weights` annotated `-> dict[str, float]` but actually returned
`tuple[dict[str, float], dict[tuple[str,str],float]]`. Runtime crash in the regression test.

**How:** After writing any function that returns a non-None value, immediately verify:
1. What does `return` actually say? (grep the function)
2. Does the annotation match? (read the `->` line)
3. Does every call site unpack correctly? (grep all call sites)

```python
# BAD
def weights() -> dict[str, float]:
    ...
    return combined, strategy_contrib   # tuple!

# GOOD
def weights() -> tuple[dict[str, float], dict[tuple[str,str],float]]:
    ...
    return combined, strategy_contrib
```

---

### R2 — Every name in a type annotation must appear in an import
**Prevents:** B4 — `Path` used in `Path | None` but not imported. Crashes mypy; works at
runtime only because `from __future__ import annotations` defers evaluation.

**How:** After any new `from typing import X` or `from pathlib import X`, grep the file for
that name. If it appears only in annotations, the import is present. If it appears in
annotations AND in runtime expressions, verify the import exists.

```python
# BAD  (fitter.py)
def fit_pooled(..., store_path: Path | None = None, ...) -> ...:
    ...

# GOOD
from pathlib import Path
def fit_pooled(..., store_path: Path | None = None, ...) -> ...:
    ...
```

---

### R3 — Always cast Polars arithmetic to float before division
**Prevents:** `_compute_oos_metrics` had `rets.mean() / rets.std()` — mypy saw the result as
`float | timedelta | Decimal | None | ...` (a ~20-error cascade). The fix: `float(rets.std())`.

**How:** Any time you divide a Polars expression by another Polars expression, one or both
operands must be explicitly cast.

```python
# BAD
sharpe = float(rets.mean() / rets.std()) * ANN_FACTOR

# GOOD  (extract to typed intermediate)
std_val: float = float(rets.std())  # type: ignore[arg-type]
sharpe = float(rets.mean()) / std_val * ANN_FACTOR  # type: ignore[arg-type]
```

---

### R4 — Never use a DuckDB connection object as a pickle-able argument
**Prevents:** H1 — `store._db` (DuckDBPyConnection) passed as ProcessPoolExecutor initarg.
DuckDB connections are not picklable. Workers silently receive broken connections → crash
with `duckdb.IOException` (not OSError, so even `except OSError` didn't catch it).

**How:** Always pass the **path string** (`str(path)`) across process boundaries. Re-open
the connection inside the worker initializer.

```python
# BAD
initargs=(..., store._db, ...)  # DuckDBPyConnection — NOT picklable

# GOOD
initargs=(..., str(store._db), ...)  # str — picklable
# Then in _init_worker:
_store_path = Path(ctx["store_path"])
if _store_path:
    _WORKER_CTX["store"] = FitStore(_store_path)  # fresh connection in worker
```

---

### R5 — Validate return-type contracts at every call site
**Prevents:** When B3 regressed, the test `test_panel_vectorization.py` immediately failed
with `TypeError: unhashable type: 'dict'` because it expected `dict` but got `tuple`.
The test was the correct guard; the issue was that the test wasn't updated when the
function signature changed.

**How:** Every time you change a function's return type, grep all call sites and update
them. Run the affected tests before marking done.

```bash
# Find every call site after changing _scope_weights return type
grep -n "_scope_weights(" signal_engine/ tests/
```

---

## Logging

### R6 — Never pass kwargs to stdlib logging.Logger
**Prevents:** B1 — `logger.warning("msg", error=str(e))` crashes with `TypeError` because
stdlib's `Logger.warning` signature is `warning(msg, *args)` — no `**kwargs`. The LLM
error path would silently raise instead of falling back to Gemini.

**How:** Only use positional `%s`-style formatting OR structlog (which does accept kwargs).
Do NOT mix them.

```python
# BAD  (stdlib Logger — crashes)
logger.warning("Anthropic exhausted", error=str(e))

# GOOD  (positional formatting — stdlib safe)
logger.warning("Anthropic exhausted: %s", e)

# GOOD  (structlog bound Logger — kwargs accepted)
logger.warning("Anthropic exhausted", error=str(e))
```

> **Check:** What logging library does this project use? grep for `import structlog`.
> If structlog, kwargs are fine. If stdlib `logging.getLogger(__name__)`, use `%s` formatting.

---

## Data Integrity

### R7 — The content hash must include every field that distinguishes data
**Prevents:** H2 — `fit_data_hash` looked up `last.get("timestamp", "ts", "date")` but all
production data uses `timestamp_utc`. Two universes with identical symbols/row-count/
last-close but different time ranges hashed identically → needed refits were skipped.

**How:** The hash must be a **sufficient statistic** for "is this data the same?". Always
include the actual timestamp column used in production (`timestamp_utc`), as the first key.

```python
# BAD  (checks wrong column names)
ts = last.get("timestamp", last.get("ts", last.get("date")))  # always "None"!

# GOOD  (checks the actual column used in production)
ts = last.get(
    "timestamp_utc",      # ← production column FIRST
    last.get("timestamp", last.get("ts", last.get("date")))
)
```

---

### R8 — Cache invalidation keys must include every dimension that affects correctness
**Prevents:** M1 — `_cached_symbols` had no `model` in the SQL WHERE. Switching models
silently returned cached values from the previous model. Also: M2 — `has_fit(data_hash=h)`
checked only hash but not `as_of`, so `store.latest(scope)` could return a different
batch.

**How:** A cache key is the conjunction of ALL discriminators. If two reads with different
keys could return different values, the key is incomplete.

```python
# BAD  (missing model — M1)
SELECT ... WHERE feature_name = ? AND as_of <= ?

# GOOD  (includes model — M1)
SELECT ... WHERE feature_name = ? AND model = ? AND as_of <= ?

# BAD  (missing as_of — M2)
has_fit(data_hash=h)  →  any batch with matching hash, any as_of

# GOOD  (includes as_of — M2)
has_fit(data_hash=h, as_of=as_of)  →  exact match on both
```

---

### R9 — Optional return values must be handled explicitly; no silent defaults
**Prevents:** promotion_gate.py — `slippage_gap` was `float | None`. The code used:
`slippage_tolerance = (slippage_gap <= cfg.slippage_tolerance if slippage_gap is not None else True)`
No slippage data → strategy always passes the criterion. Should fail-safe.

**How:** `None` means "I don't know" — treat it as the conservative (fail) case, not the
optimistic one. For a promotion gate, conservative = don't promote.

```python
# BAD  (optimistic default)
reasons["slippage_tolerance"] = (
    slippage_gap <= cfg.slippage_tolerance if slippage_gap is not None else True
)

# GOOD  (conservative default — fail-safe)
reasons["slippage_tolerance"] = (
    slippage_gap is not None and slippage_gap <= cfg.slippage_tolerance
)
```

---

## DuckDB / Polars

### R10 — Never mix LazyFrame and DataFrame in the same return type
**Prevents:** `leaderboard.py` `_equity_df` declared `-> pl.DataFrame | pl.LazyFrame`.
Methods like `.is_empty()`, `.pivot()`, and `.sort()` behave differently on each,
and mypy emits ~20 errors on the union. duckdb's `.pl()` can return LazyFrame in some
versions, silently causing runtime AttributeErrors.

**How:** Always materialize to DataFrame before returning. The `collect()` call is explicit
and searchable.

```python
# BAD
def _equity_df(self) -> pl.DataFrame | pl.LazyFrame:
    ...
    return con.execute("...").pl()  # may be LazyFrame!

# GOOD
def _equity_df(self) -> pl.DataFrame:
    ...
    result = con.execute("...").pl()
    return result.collect() if hasattr(result, "collect") else result
```

---

### R11 — Unsafe indexing must guard against None
**Prevents:** `cli.py` — `fetchone()[0]` without checking if fetchone returned None.
If the query returns no rows, `fetchone()` returns `None`, and `None[0]` raises `TypeError`.

**How:** Always check before indexing. Pattern: `row = cur.fetchone(); value = row[0] if row else default`.

```python
# BAD
spend = con.execute("SELECT sum(usd) FROM llm_spend").fetchone()[0] or 0.0

# GOOD
row = con.execute("SELECT sum(usd) FROM llm_spend").fetchone()
spend = float(row[0]) if row else 0.0
```

---

## File Structure

### R12 — All imports at the top of the file; no mid-file imports
**Prevents:** `cli.py` — `from signal_engine.obs.leaderboard import Leaderboard` was placed
mid-file between function definitions. Ruff E402. Makes static analysis and import
graph tools produce incorrect results.

**How:** Every `import` and `from` statement goes at the top of the file, after the
module docstring and `from __future__` directives. No exceptions.

---

### R13 — No bare `except:`, always `except Exception:` or `except SpecificError:`
**Prevents:** `cli.py` — bare `except:` catches everything including `KeyboardInterrupt`
and `SystemExit`. Silences bugs that should propagate. Also: ruff E722.

**How:** Be specific. `except Exception` for recoverable errors. `except` alone only for
re-reraise patterns (and even then prefer `except Exception`).

---

### R14 — Never change a test import to hide a broken contract
**Prevents:** Two silent regressions in one session — both times the suite went green
while behavior was broken.

**Why it happens:** A module rewrite deleted `alert(level, msg)`. The test import was
changed to `send_alert as alert` so it would pass. The test was testing nothing —
`send_alert` has no level validation, no structured JSON contract. The suite was green.
The M1 alerting behavior was gone.

**How:** Before changing any `from ... import` in a test file, answer:
- What did the original import provide?
- Is the replacement functionally equivalent?
- Is the test still testing the same contract?

If any answer is "I don't know" → re-read the original module before touching the test.

```python
# BAD  (reconcile test to broken code)
# alerts.py: `alert()` was deleted
# test: `from alerts import send_alert as alert`
# Result: test passes, M1 contract is gone

# GOOD  (test the actual contract)
from signal_engine.obs.alerts import alert  # restore the original import
# If alert() was deleted, restore it in alerts.py, don't alias around it
```

---

### R15 — Normalise all timestamps to a single timezone before any comparison or arithmetic
**Prevents:** L1 — `_drop_forming_bar` compared `now_utc` (tz-aware) against
`last_ts` (tz-naive from ccxt's `pl.Datetime("ms")`) and yfinance's
`replace_time_zone(None)`. Python raises `TypeError` on naive vs aware comparison;
the error propagated into `run_cycle`'s `try` block, silently skipping the
trading tick every cycle.

**How:** Define one canonical timezone for the entire data layer (UTC). Every
DataFrame timestamp column is normalised to UTC-aware before any arithmetic or
comparison. A helper `_normalise_ts(datetime.datetime) -> datetime.datetime`
handles the strip-and-replace pattern. The project-wide "now" is always
`_now_utc()` returning a UTC-aware datetime.

```python
# BAD  (mixed timezones — TypeError on comparison)
now_utc = datetime.datetime.now(datetime.UTC)          # aware
last_ts = df["timestamp_utc"][-1]                   # naive
if last_ts + duration > now_utc:                      # TypeError!
    bars = bars.head(-1)

# GOOD  (both sides UTC-aware)
def _normalise_ts(ts: datetime.datetime) -> datetime.datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=datetime.UTC)
    return ts.astimezone(datetime.UTC)

now_utc = datetime.datetime.now(datetime.UTC)
last_ts = _normalise_ts(df["timestamp_utc"][-1])
if last_ts + duration > now_utc:
    bars = bars.head(-1)
```

> **Check:** After any DataFrame timestamp construction, grep for `.now(`,
> `datetime(`, `str.to_datetime`, `.fromtimestamp`. Verify each is UTC-aware.

---

### R16 — Handle the full output schema range of each data source, not just the common case
**Prevents:** L2 — yfinance's `ticker.history(interval="1d")` returns a
`Date` column (not `Datetime`) after `reset_index()`. The rename only mapped
`"Datetime"` → `"timestamp_utc"`, so the daily-equities path raised
`ColumnNotFoundError` on every invocation. The intraday (1h) path worked fine,
hiding the failure.

**How:** Before building a data-source adapter, document every schema variant
the source produces. Build a "schema map" test or a table of variants.
Pattern: handle column presence by name, not by position.

```python
# BAD  (only handles Datetime, not Date)
df = hist.reset_index()
df = df.rename({"Datetime": "timestamp_utc"})
# → KeyError on daily bars

# GOOD  (handles both column types)
df = hist.reset_index()
if "Date" in df.columns:
    df = df.rename({"Date": "timestamp_utc"})
    df = df.with_columns(
        pl.col("timestamp_utc").map_elements(
            lambda d: datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.UTC),
            return_dtype=pl.Datetime("us"),
        ),
    )
elif "Datetime" in df.columns:
    df = df.rename({"Datetime": "timestamp_utc"})
    df = df.with_columns(pl.col("timestamp_utc").dt.replace_time_zone(None).dt.replace_time_zone("UTC"))
```

---

### R17 — No synchronous blocking I/O on money-rail hot paths; all retry loops must be bounded by cycle time
**Prevents:** L3 — `_call_with_backoff` did `time.sleep(wait)` (up to 300 s × 5 retries)
synchronously inside `poll()`, which runs before `runner.tick()`. A flaky yfinance
request froze the entire trading cycle for minutes per symbol.

The spec requires "failures do not block the loop" — retry within a cycle is fine,
but each retry must be bounded by a short timeout, not the full backoff cap.

**How:** For any function called from a daemon cycle (tick loop, ingest loop):
- Retry with backoff is acceptable only if each retry has a **network timeout ≤ 10 s**.
- If total retry time (base × 2^n) exceeds the daemon's poll interval, the sleep
  must be reduced or eliminated — prefer "skip this cycle, retry next" over
  blocking this cycle.
- Use `threading.Thread` for long-running network calls rather than blocking the
  cycle.

```python
# BAD  (unbounded sleep inside daemon cycle)
def _call_with_backoff(self, adapter):
    while True:
        bars = adapter(...)
        if not bars.is_empty():
            return bars
        wait = self._backoff.wait(source)  # may be 300 s
        if wait is None:
            break
        time.sleep(wait)  # ← blocks the entire tick for up to 5 × 300 s

# GOOD  (bounded retry; skip if next backoff exceeds cycle budget)
def _call_with_backoff(self, adapter, cycle_budget_sec=5):
    while True:
        bars = adapter(...)
        if not bars.is_empty():
            return bars
        wait = self._backoff.wait(source)
        if wait is None or wait > cycle_budget_sec:
            break  # skip to next cycle rather than block this one
        time.sleep(wait)
```

---

### R18 — All writes to money-rail data files must be atomic (temp file + rename)
**Prevents:** L5 — `_merge_write` wrote directly to `data.parquet`. A crash
mid-write truncates the symbol's entire OHLCV history — the exact corruption the
merge wrapper was designed to prevent.

**How:** Write to a temp file in the **same directory**, then `os.replace()`.
Same-directory rename is atomic on POSIX (this codebase runs on POSIX only).
Always clean up the temp file on failure.

```python
# BAD  (non-atomic)
combined.write_parquet(str(file_path))  # crash mid-write → corrupted file

# GOOD  (atomic)
tmp_fd, tmp_path_str = tempfile.mkstemp(dir=str(partition_dir), suffix=".parquet")
os.close(tmp_fd)  # mkstemp opens in 'w+b'; polars will overwrite
try:
    combined.write_parquet(tmp_path_str)
    os.replace(tmp_path_str, str(file_path))  # atomic on POSIX
except Exception:
    try:
        Path(tmp_path_str).unlink(missing_ok=True)
    except OSError:
        pass
    raise
```

> **Check:** Any function that writes a data file that a trading decision depends on
> must use this pattern. grep for `write_parquet\|write_csv\|to_parquet` and verify
> each is behind a temp-file rename.

---

### R19 — Retry/backoff counters must reset when the governing circuit closes
**Prevents:** L6 — After the circuit breaker opened and cooled down, the backoff
retry counter (`_attempt[source]`) stayed at `max_retries`. The next call to
`wait()` immediately returned `None` again, re-opening the circuit. The source
was permanently dead until process restart.

**How:** Any stateful retry mechanism that tracks attempt counts across cycles
must have a `reset_source()` call when the circuit recloses. The circuit
breaker's `_circuit_open()` method is the natural place to call it.

```python
# BAD  (counter persists after cooldown)
def _record_failure(self, source):
    self._circuit_failures[source] += 1
    if ...:  # open circuit
        self._circuit_cooldown_until[source] = _now() + timedelta(...)
    # backoff counter NOT cleared → source dead after cooldown expires

# GOOD  (counter resets when circuit recloses)
def _circuit_open(self, source) -> bool:
    cooldown = self._circuit_cooldown_until.get(source)
    if cooldown is None:
        return False
    if _now_utc() < cooldown:
        return True
    # Circuit reclosed — clear cooldown AND reset backoff
    del self._circuit_cooldown_until[source]
    self._backoff.reset_source(source)
    return False
```

---

### R20 — Gates that track "last successful operation" must be consumed on success only, not on failure
**Prevents:** L7 — `_can_fetch()` was called before the fetch attempt. If the
fetch failed, the symbol's last-fetched time was still updated, preventing any
retry until the interval elapsed. The symbol was skipped for an entire interval
on a transient failure.

**How:** The interval gate records the time of a **successful** fetch. A failed
fetch does not update the gate — the symbol is eligible for immediate retry
in the same cycle (subject to backoff and circuit breaker).

```python
# BAD  (gate consumed before attempt)
def _fetch_symbol(symbol):
    if not _can_fetch(symbol, interval):  # ← consumed even if fetch fails
        return None
    bars = _call_adapter(symbol)
    if bars.is_empty():
        return None  # symbol can't retry until interval elapses
    return bars

# GOOD  (gate consumed only on success)
def _fetch_symbol(symbol):
    if not _can_fetch(symbol, interval):  # only consumed on success below
        return None
    bars = _call_adapter(symbol)
    if bars.is_empty():
        return None  # symbol can retry in this same cycle (backoff)
    _record_fetch_time(symbol)  # ← gate consumed here, on success
    return bars
```

---

### R21 — Every item in a design decision log (§10 or equivalent) must have a corresponding code change before the PR is marked done
**Prevents:** L4 — Stooq was listed as the equities fallback in §10 of the spec,
and appeared in the summary. The `_ADAPTER_REGISTRY` still showed
`(ccxt, ccxt)` for crypto and `(yfinance, yfinance)` for equities. No stooq
code existed. The gap was invisible because there were no tests.

**How:** A design decision is not done until the code implements it. Use a
checklist in the PR description:

```
- [ ] §10 item: Cadence (daily vs intraday) → implemented in config.yaml
- [ ] §10 item: Stooq fallback → implemented in live_feed.py:_fetch_stooq
- [ ] §10 item: Equities enable gate → implemented in daemon.py:run_cycle
```

Before marking a task done, grep the codebase for each spec item. If the string
does not appear in the code, the item is not implemented.

---

### R22 — Every change must be verified with empirical proof before completion
**Prevents:** Silently shipping mathematically broken risk logic or blocking I/O that
degrades performance under load. Assumptions of correctness are the primary source of
regressions.

**How:** A task is not complete until it has been **proven** correct through executable logic:
1. **New Features:** Must include at least one new passing unit test or integration test.
2. **Bug Fixes:** Must include a reproduction script or test case that fails without the fix
   and passes with it.
3. **Performance Fixes:** Must include a benchmark or log-based proof of reduced latency/resource usage.

Every final report to the user must cite the specific test file or shell command output that
serves as the **executable proof** of the work.

```bash
# Example: Prove the fix for divide-by-zero in risk.py
uv run pytest tests/test_risk_primitives.py -k "test_zero_vol"
```

---

## Pre-commit Verification

Run these before marking any PR or task done:

```bash
# 1. Type check every modified file
uv run mypy signal_engine/

# 2. Lint every modified file
uv run ruff check signal_engine/

# 3. Run affected tests (minimum: the tests for the module you changed)
uv run pytest tests/test_<module_you_touched>.py -v

# 4. Verify imports are clean
uv run ruff check --select=E402,F401 signal_engine/   # top-of-file + unused imports
```

**Additional for any multiprocessing change (H1):**
```bash
# Verify pool initargs are picklable (no DuckDB connections, no open file handles)
python3 -c "import pickle; pickle.dumps(your_initarg)"  # must not raise TypeError
```

**Additional for any return-type change (R5):**
```bash
# Find every call site before marking done
grep -n "your_function_name(" signal_engine/ tests/
```
