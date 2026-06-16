# Signal Engine — Engineering Standards

> Foundations for the "M7-Live" readiness state. Every change to this repository
> must adhere to these standards to ensure the mathematical and operational
> integrity of the trading engine.

## 1. Always Test, Verify, and Prove
- **Mandatory Empirical Proof:** Assumptions of correctness are not permitted. Every code change must be accompanied by an executable proof (e.g., passing `pytest` output or a reproduction script).
- **Test-Driven Corrections:** Bug fixes must include a reproduction case that demonstrates the failure before the fix is applied.
- **Verification Integrity:** Fulfilling a request without citing the specific test or command output that verifies the work is a violation of these standards.

## 2. No-Lookahead Invariant
- **Point-in-Time Enforcement:** Every data read and strategy step must use explicit `as_of` parameters.
- **Deterministic Boundary:** Strategies must remain pure functions of their `state` and the `row` provided by the runner. Mid-loop I/O or global state lookups are forbidden.

## 3. Operational Resilience
- **Reconciliation-as-a-Halt:** Mandatory reconciliation must occur before every trading tick. Mismatches between internal ledgers and exchange state must halt execution.
- **Non-Blocking Hot Path:** All disk and network I/O must be decoupled from the primary tick loop via asynchronous queues or background threads.

## 4. Engineering Standards Checklist
- [ ] Run `uv run pytest` (All tests green).
- [ ] Run `uv run ruff check .` (No lint errors).
- [ ] Run `uv run mypy signal_engine/` (No type errors).
- [ ] Add new test case for specific feature/bug.
