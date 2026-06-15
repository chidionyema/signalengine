---
name: signal-engine-rules
description: Signal Engine coding rules and engineering judgment. Load this before any Python implementation, refactor, or PR. Covers reactive rules (R1-R13), proactive principles (P1-P8), and the critical test contract anti-pattern.
---

# Signal Engine — Agent Rules + Engineering Judgment

Two documents work together:
- **`AGENT_RULES.md`** — 13 reactive rules: specific patterns to avoid
- **`DECISION_FRAMEWORK.md`** — 8 proactive principles: how to think before writing

**Read both before any non-trivial implementation.**

---

## ⚠️ The Most Important Rule (P8)

```
When a test fails, the test is telling you the code broke a contract.
Fix the code. NEVER change the test to accommodate broken behavior.
```

This caught two silent regressions in one session:
- `send_alert as alert` import alias → M1 alerting contract silently deleted
- `has_fit(hash, as_of)` changed → cache disabled, suite still green

**Before changing ANY test import or assertion because your code broke it, answer:**
1. What was this test protecting?
2. Did my change break that protection?
3. Is my change correct, or is the test telling me I made a mistake?
4. If the test is wrong — *why* was it written that way?

If you cannot answer all four → **do not change the test. Fix the code.**

---

## TL;DR Checklist

### Before writing code
- [ ] What names/APIs am I using? **grep the codebase to verify.**
- [ ] What does this function return? **Write the return statement first.**
- [ ] What am I assuming? **Write assumptions as comments.**
- [ ] What must this NOT do? **Is there a test for that?**
- [ ] Am I about to change a test because my code broke it? **STOP. P8 applies.**

### After writing code
- [ ] `uv run ruff check <file>` → 0 errors
- [ ] `uv run mypy <file>` → 0 errors
- [ ] `uv run pytest tests/<module>` → all pass
- [ ] If any test failed and I changed the test to fix it → **revert the test change, fix the code instead**

---

## Quick-Reference

### Error pattern → root cause

| What you see | Root cause | Rule |
|---|---|---|
| `TypeError: unhashable type: 'dict'` | Return type mismatch | P2 + R5 |
| `Name 'Path' is not defined` (mypy) | Annotation name not imported | R2 |
| DuckDB connection in pool | Pass `str(path)`, not the connection | R4 |
| `logger.warning(..., key=val)` crash | stdlib Logger doesn't accept kwargs | R6 |
| Cache hit but wrong model value | model missing from WHERE clause | R8 |
| Hash collision on same data, different dates | Wrong timestamp column name | R7 |
| `None` treated as "pass" in a gate | Optimistic default | R9 |
| `.is_empty()` errors (Polars) | LazyFrame/DataFrame union | R10 |
| `fetchone()[0]` crash | Unsafe None indexing | R11 |
| Import mid-file | Move to top of file | R12 |
| Bare `except:` | Use `except Exception:` | R13 |
| Test import changed after code broke it | P8 violation — test reconciled to broken code | **P8** |

---

## Full Documents

```bash
cat .agent/AGENT_RULES.md        # 13 specific rules, failure examples, code patterns
cat .agent/DECISION_FRAMEWORK.md # 8 proactive principles, P8 anti-pattern, decision traps
```
