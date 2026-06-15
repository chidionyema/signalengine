# Signal Engine — Engineering Judgment Framework

> The rules in `AGENT_RULES.md` fix specific bugs. This document fixes the
> decision-making process that allowed those bugs to be written in the first place.

---

## The Four Failure Modes

Every low-quality output in this codebase traces back to one of four root causes:

```
┌─────────────────────────────────────────────────────────────────┐
│  1. ASSUMED without verifying   → used wrong API, column, type │
│  2. TREATED annotations as notes → they are code, not comments  │
│  3. SKIPPED the feedback loop    → never ran mypy, ruff, or tests│
│  4. ACCEPTED plausible ≠ correct  → "good enough" reasoning     │
└─────────────────────────────────────────────────────────────────┘
```

The principles below address all four.

---

## Core Principles

### P1 — Verify Before You Write

**The problem:** B1 (assumed structlog), H2 (assumed `"timestamp"` column), B2 (assumed
second call was an "improvement"), B4 (assumed Path didn't need importing).

**Why agents are susceptible:** LLMs generate plausible text. "This will probably work"
looks identical to "I verified this works." The model has no ground truth for your codebase.

**The heuristic:** Before using any name, constant, API signature, column name, or library
that you did not introduce in this conversation:

1. `grep` for it in the existing codebase
2. Check that it matches what you assumed
3. If you can't find it, read the actual file

**Examples that would have been caught:**
```bash
# B1 — what logging library does this project use?
grep -r "import structlog\|import logging" signal_engine/ | head -5

# H2 — what column name is actually used for timestamps?
grep -r "timestamp_utc\|timestamp\b" signal_engine/data/ | head -3

# B4 — is Path imported in fitter.py?
grep -n "^from pathlib import\|^import Path" signal_engine/research/fitter.py
```

---

### P2 — Annotations Are Code, Not Comments

**The problem:** B3 (return type said `dict` but function returned `tuple`), B4 (`Path`
in annotation but not imported), the Phase 2 leaderboard rewrite (20+ mypy errors on
`DataFrame | LazyFrame` unions).

**Why agents are susceptible:** `from __future__ import annotations` makes annotations
evaluated as strings at runtime, so `Path | None` works even without importing `Path`.
The code looks like it "works" — it only fails under mypy.

**The heuristic:** Every name in a type annotation must appear in an import. Every
return statement must match the declared return type. Run mypy after every change.

**The rule (non-negotiable):**
```bash
# After ANY change to a Python file, run:
uv run mypy <file>

# If there are new errors, fix them before moving on.
# "I'll fix it later" is how bugs become permanent.
```

**Implementation pattern — always verify after writing:**
```python
def weights(...) -> dict[str, float]:  # claim
    ...
    return combined, contrib  # fact — does this match?

# If it doesn't match, either fix the return or fix the annotation.
# Never leave them inconsistent.
```

---

### P3 — Never Skip the Feedback Loop

**The problem:** H1 (store passed to pool — test passed because it used `store=None`),
the Phase 2 rewrite (20+ mypy errors, 0 tests for the new `leaderboard.py`), the
`test_panel_vectorization.py` regression that caught B3 only because it existed.

**Why agents are susceptible:** It's faster to write code and move on. The feedback loop
(mypy, ruff, tests) feels like overhead. But the cost is paid once at write time vs
multiple times at debugging time.

**The non-negotiable sequence after any implementation:**

```
Write code
    ↓
uv run ruff check <file>    ← 0 errors or fix
    ↓
uv run mypy <file>           ← 0 errors or fix
    ↓
uv run pytest tests/<module> ← all pass or fix
    ↓
Done
```

**The exception rule:** If a ruff/mypy error is a false positive (annotate with `# type: ignore`
or `# noqa` with a comment explaining why). No unexplained suppressions.

**For multiprocessing specifically (H1 rule):**
```bash
# Before passing anything to ProcessPoolExecutor initargs:
python3 -c "import pickle; pickle.dumps(your_object)"

# If this raises TypeError: cannot pickle — fix it before committing.
# DuckDB connections, open file handles, and lambdas cannot cross process boundaries.
```

---

### P4 — Plausible Is Not Correct

**The problem:** B2 — the agent wrote a comment "re-init with system instruction for
better compliance" that justified a wasteful second API call. The comment made it sound
intentional. It was wrong.

**Why agents are susceptible:** LLMs generate text that sounds authoritative. A comment
like "for better compliance" creates a false sense of intentionality around code that
wastes money and breaks JSON enforcement.

**The heuristic:** If you couldn't explain the exact mechanism by which this code
produces its output, you don't understand it well enough to ship it. Rewrite or verify.

**Red flags that mean "verify this now":**
- Any code that discards a return value and calls the same function again
- Any comment with "for better [outcome]" that you didn't verify
- Any function where you changed the implementation after reading it
- Any new import you added that isn't exercised by an existing test

**The test:** Can you trace every line of the function you're writing to an
intentional design decision? If not, refactor until you can.

---

### P5 — Write Tests as Specifications, Not Just Coverage

**The problem:** H1 — the multiprocessing path in `fit_pooled` was tested only with
`store=None`, so the DuckDB connection pickling bug was never caught. The test covered
the code but not the specific failure mode.

**Why agents are susceptible:** Writing a test that passes is easy. Writing a test that
verifies the *right* behavior under the *right* conditions is hard. "Does this pass?"
≠ "Does this do what it's supposed to?"

**The heuristic:** For every non-trivial function, ask:
1. What is the one thing this function absolutely must not do?
2. Is there a test that would catch if it did that thing?

**The H1 pattern — always test the edge case:**
```python
# BAD: test passes because the edge case is avoided
store = None  # ← H1: test never exercised the non-None path
result = fit_pooled(store=store, ...)

# GOOD: test with the actual production configuration
store = FitStore(tmp_path / "fits.duckdb")
result = fit_pooled(store=store, ...)  # ← catches connection pickling
```

---

### P6 — Name Your Assumptions Explicitly

**The problem:** Every bug in this session was, at its core, an unstated assumption:
- "The logging library accepts kwargs" (B1)
- "The client can be re-initialized cheaply" (B2)
- "A tuple and a dict are both dicts" (B3)
- "timestamp column is named 'timestamp'" (H2)
- "DuckDB connections are picklable" (H1)
- "The cache key only needs feature_name" (M1)
- "has_fit only needs the hash" (M2)

**Why agents are susceptible:** Assumptions are invisible. The agent cannot notice what
it doesn't know it's assuming.

**The heuristic:** For any function that touches external state (DuckDB, a process pool,
an API, a cache), write a one-line comment listing the key assumptions:

```python
def _gemini_batch_call(...):
    # ASSUMPTIONS: (1) genai client is re-entrant-safe with system_instruction.
    #               (2) Second generate_content call is intentional (not a re-fetch).
    ...
```

If you can't write this comment because you're not sure — that's the problem to solve
before shipping.

---

### P7 — When in Doubt, Make It Explicit Rather Than Implicit

**The problem:** `slippage_tolerance = ... if slippage_gap is not None else True` — the
default was implicit (optimistic) rather than explicit. The next reader had no way to
know this was a deliberate choice.

**Why agents are susceptible:** Implicit = shorter code = faster to write. But implicit
decisions can't be reviewed, challenged, or understood by future readers.

**The heuristic:** For any implicit behavior, ask: "What would a future engineer
assume here? Is that assumption correct?" If the default matters, state it explicitly.

```python
# BAD (implicit optimistic default — R9)
reasons["slippage_tolerance"] = (
    slippage_gap <= cfg.slippage_tolerance if slippage_gap is not None else True
)

# GOOD (explicit conservative default with comment)
# No slippage data means we cannot assess execution quality — fail safe.
reasons["slippage_tolerance"] = (
    slippage_gap is not None and slippage_gap <= cfg.slippage_tolerance
)
```

---

### P8 — Tests Define the Contract; Never Reconcile Tests to Broken Code

**The problem:** Two regressions in one session, both caused by the same anti-pattern:

1. `alerts.py` was rewritten and `alert(level, msg)` was deleted. The test
   imported `send_alert as alert` — making the test pass the broken code. The
   M1 contract (`alert()` validates levels, emits structured JSON) was silently
   gone. The test went green. The behavior was broken.

2. `fit_pooled` content-addressing was changed to require exact `as_of` match.
   This disabled the cache (identical data at a different time → no hit). The
   test was updated to match the broken behavior (`has_fit(data_hash=h, as_of=as_of)`).
   The cache stopped working. The test went green. The optimization was broken.

**Why agents are susceptible:** When a test fails after a change, the agent's
incentive is to make it pass. Changing the test is faster than understanding
why the original test was written that way. The "fix" makes the suite green
while the contract is broken.

**The rule (non-negotiable):**

> **When a test fails, the test is telling you the code broke a contract.
> Fix the code. Never change the test to accommodate broken behavior.**

The only exception is when you can prove the test was testing the *wrong*
behavior — meaning you understand the contract better than the test author did,
and you can explain why the contract should change. That requires:
1. Understanding what the test was originally protecting
2. Knowing that protection is no longer needed
3. Explicitly updating the test alongside an intentional contract change

**How to detect this anti-pattern:**
```python
# WARNING: you are about to change a test because your code change broke it.
# Before changing the test, answer:
#
# 1. What was this test protecting?
# 2. Did my change break that protection?
# 3. Is my change correct, or is the test telling me I made a mistake?
# 4. If the test is wrong, WHY was it written that way?

# If you cannot answer all four questions, DO NOT change the test.
# Fix the code instead.
```

**The specific pattern to watch for — test import changes:**
```python
# RED FLAG: test was passing, you made a change, then you changed the import
# This is the `send_alert as alert` pattern: hiding a deleted contract.

# BEFORE changing an import in a test:
# What did the original import provide?
# Is the new import functionally equivalent?
# Is the test still testing the same contract?

# If any answer is "I don't know" → DO NOT make the import change.
# Re-read the original module to understand what was there.
```

**The specific pattern to watch for — cache/skip behavior changes:**
```python
# RED FLAG: you changed has_fit or get_by_hash and the test broke
# The test may be validating the cache invariant, not the hash behavior.

# BEFORE changing cache skip logic:
# What is the cache supposed to skip on? (hash only, or hash + as_of?)
# Will the change cause the cache to miss when it should hit?
# Will the change cause the cache to hit when it should miss?
# Does the test understand the difference?
```

---

## Decision Traps to Avoid

These are the specific patterns that caused the most damage in this session:

| Trap | What it looks like | The cost |
|---|---|---|
| **The "I'll fix types later" trap** | Write code, annotate `-> None`, return a dict | B3 — wrong return type shipped |
| **The "comment justifies code" trap** | Write wrong code, add explanatory comment | B2 — wasteful double-call |
| **The "test passes = correct" trap** | Test with simplified inputs (store=None) | H1 — production path untested |
| **The "reconcile test to broken code" trap** | Import alias `send_alert as alert` to hide deleted contract; `has_fit(hash, as_of)` changed to match broken cache behavior | Two silent regressions — suite green, behavior broken |
| **The "deleted code is fine if test passes" trap** | Rewrite deleted `alert()` function; test was reconciled to the new `send_alert` | M1 alerting contract silently gone |
| **The "name implies type" trap** | Variable named `strat` → assume it's a string | leaderboard `.group_by` bug |
| **The "library probably works like X" trap** | Assume structlog kwargs work, assume Path imported | B1, B4 |
| **The "minor change" trap** | "Just adding one small feature" → 20 mypy errors | Phase 2 leaderboard rewrite |
| **The "optimistic default" trap** | `None → True` when unsure | promotion_gate slippage |

---

## The Pre-Implementation Checklist

Before writing any non-trivial function, answer these five questions:

```
1. VERIFY: What names/APIs am I using that I didn't introduce here?
   → grep the codebase to confirm actual behavior.

2. ANNOTATE: What does this function actually return?
   → Write the return statement before the implementation (TDD-in-adversarial mode).

3. ASSUME: What am I assuming that could be wrong?
   → Write assumptions as comments. If you can't, investigate first.

4. EDGE CASE: What is the one thing this function absolutely must not do?
   → Is there a test for that?

5. FEEDBACK: What toolchain runs after I commit?
   → ruff → mypy → pytest, in that order, before marking done.
```
