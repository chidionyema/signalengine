# Signal Engine — AGENTS.md

> This file is the single source of truth for all AI coding agents (pi, Aider, MiniMax, DeepSeek, or any other) operating on this codebase.
> Read it before writing any code. Follow it exactly.

---

## TL;DR Checklist

### Before writing code
- [ ] What names/APIs am I using? **grep the codebase to verify.**
- [ ] What does this function return? **Write the return statement first.**
- [ ] What am I assuming? **Write assumptions as comments.**
- [ ] What must this NOT do? **Is there a test for that?**
- [ ] Am I about to change a test because my code broke it? **STOP. P8 applies.**
- [ ] Have I run `uv run ruff check <file>` → 0 errors?
- [ ] Have I run `uv run mypy <file>` → 0 errors?
- [ ] Have I run `uv run pytest tests/<module>.py` → all pass?

### Fenced areas — DO NOT EDIT
These directories/modules are the core harness. You may only **read** them:
- `signal_engine/validation/` — acceptance harness
- `signal_engine/costs/` — execution cost model
- `signal_engine/execution/` — OMS and fill simulation
- `signal_engine/reconciliation/` — worldview consistency
- `signal_engine/scheduler/` — orchestration
- `signal_engine/signals/` — signal emission
- `signal_engine/portfolio/risk.py` — portfolio risk primitives
- `signal_engine/learning/lifecycle.py` — strategy lifecycle
- `signal_engine/strategies/base.py` — strategy protocol
- `signal_engine/strategies/registry.py` — strategy registry

You **may** add strategy modules to `signal_engine/strategies/library/`, feature primitives to `signal_engine/features/numeric.py`, and test rows to `tests/test_m3_library.py`.

---

## What This Project Is

A systematic signal engine that runs many trading strategies as honestly-measured experiments. The validation harness is the spine; strategies plug into it. **Every reported number is out-of-sample.** The codebase uses:
- **Python 3.11** via `uv`
- **Polars** for data manipulation (DuckDB for persistence)
- **structlog** for logging
- **pytest**, **ruff**, **mypy** for verification
- **pydantic** for config

---

## The 5 Rules That Catch 90% of Bugs

### R1 — Annotations are code, not comments
Every name in a type annotation must appear in an import. Every return statement must match the declared type. Run `uv run mypy` after every change.

### R2 — Never change a test to fix broken code
When a test fails, the test is telling you the code broke a contract. **Fix the code.** The only exception: you can prove the test was testing wrong behavior, and you update it alongside an intentional contract change. Never silently reconcile a test to broken code. (This caught two silent regressions in one session.)

### R3 — Use trailing operations only (no-lookahead rule)
Features at time *t* may use only rows with `timestamp_utc <= t`. No forward shift, no centred window, no `.reverse()`. Every primitive in `features/numeric.py` uses `_filtered_sorted(df, as_of)` first.

### R4 — No network/LLM imports in deterministic paths
`features/`, `strategies/`, `costs/`, `validation/`, `portfolio/`, `learning/` must not import any LLM, agent, or network client. These are pure deterministic code. (Test `T-BND` enforces this.)

### R5 — Pass path strings, not connection objects, across process boundaries
DuckDB connections, open file handles, and lambdas cannot be pickled. Always pass `str(path)`.

---

## Core Error Patterns → Root Cause Reference

| What you see | Root cause | Rule |
|---|---|---|
| `TypeError: unhashable type: 'dict'` | Return type mismatch (tuple vs dict) | R1 |
| `Name 'Path' is not defined` (mypy) | Annotation name not imported | R1 |
| DuckDB crash in pool workers | Connection passed across process boundary | R5 |
| `logger.warning(..., key=val)` crash | stdlib Logger doesn't accept kwargs | Use `logger.warning("msg %s", val)` |
| Cache hit but wrong model value | `model` missing from cache WHERE clause | Include ALL discriminators in key |
| Hash collision on same data, different dates | Wrong timestamp column name | Use `timestamp_utc` — first |
| `None` treated as optimistic default | Silent `None → True` fallback | Fail safe; None = conservative |
| `df.is_empty()` errors | LazyFrame/DataFrame union return type | Always `.collect()` before returning |
| `fetchone()[0]` crash | Unsafe None indexing | Guard: `row = cur.fetchone(); val = row[0] if row else default` |
| Test import changed after code broke it | P8/R2 violation — test reconciled to broken code | **Do not touch the test.** Fix the code. |
| `time.sleep(300)` inside daemon cycle | Unbounded retry blocking the hot path | Bound retries by cycle time; prefer skip-next over block |
| Direct write to data file | Non-atomic writes corrupt on crash | Write to temp file in same dir, then `os.replace()` |
| tz-aware vs tz-naive comparison crash | Mixed timezone columns | Normalise all timestamps to UTC-aware before comparison |
| Different schema variants on same source | Only handles common case | Handle all column name variants the source produces |

---

## Pre-commit Verification Sequence

Run in order after **every** edit. Stop and fix if any step fails:

```bash
# 1. Lint
uv run ruff check signal_engine/ tests/

# 2. Type check
uv run mypy signal_engine/

# 3. Affected tests
uv run pytest tests/test_<module_you_touched>.py -v

# 4. Full suite (before marking done)
uv run pytest -q
```

For multiprocessing changes:
```bash
python3 -c "import pickle; pickle.dumps(your_initarg)"
```
Must not raise `TypeError`. DuckDB connections, open file handles, and lambdas cannot cross process boundaries.

---

## Strategy Development Contract

When adding strategies to `signal_engine/strategies/library/`:

1. **Follow the template** in `docs/HANDOVER_AIDER_STRATEGIES.md` §6
2. **Real thesis** — `meta.thesis` must be a specific economic rationale ≥80 chars (risk premium, microstructure quirk, behavioural bias + why tradeable + at what horizon)
3. **No-lookahead** — Use `_filtered_sorted(df, as_of)`, then trailing ops only (`.shift()`, `.ewm_mean()`, `.rolling_*()`)
4. **Register** — Add import line to `signal_engine/strategies/library/__init__.py`
5. **Param sweep** — `features()` must compute columns for the whole `param_ranges` grid, not just default values
6. **Weights** — Return `{symbol: weight}` with each weight in [-1, 1]; return `{}` if needed columns absent

For each new feature primitive, add its output column to `@pytest.mark.parametrize` in `tests/test_m3_library.py::test_feature_no_lookahead`.

---

## Multi-Model Verification Pattern

For complex features or risky refactors, run the same task in two models and compare:

```bash
# Model A: MiniMax M3
aider . --model openai/MiniMax-M3 --openai-api-base https://api.minimax.io/v1 --openai-api-key $MINIMAX_API_KEY --yes-always

# Model B: DeepSeek
aider . --model deepseek/deepseek-coder --openai-api-base https://api.deepseek.com --openai-api-key $DEEPSEEK_API_KEY --yes-always
```

Compare diffs. Keep the cleaner, more conservative approach. When in doubt, prefer the approach that:
- Passes ruff + mypy with fewer changes
- Has fewer assumptions (check each function's ASSUMPTIONS comment)
- Returns `{}` rather than guessing when data is absent

---

## Shell Aliases (add to ~/.zshrc)

```zsh
# API Keys
export ANTHROPIC_API_KEY="sk-ant-api03-..."
export DEEPSEEK_API_KEY="sk-ecfa17e5..."
export MINIMAX_API_KEY="sk-cp-..."
export OPENROUTER_API_KEY="sk-or-v1-..."
export OPENAI_API_BASE="https://api.minimax.io/v1"

# Core aliases
alias p="pi"
alias pc="pi -c"
alias pr="pi -r"
alias pd="aider . --architect --model deepseek/deepseek-coder --openai-api-base https://api.deepseek.com --openai-api-key $DEEPSEEK_API_KEY --yes-always"
alias pm="aider . --architect --model openai/MiniMax-M3 --openai-api-base https://api.minimax.io/v1 --openai-api-key $MINIMAX_API_KEY --yes-always"

# Verification
alias se-verify="uv run ruff check signal_engine/ tests/ && uv run mypy signal_engine/ && uv run pytest -q"
```
