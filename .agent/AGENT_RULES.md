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
