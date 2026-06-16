# Agent Coordination & Verification Standards

> This file establishes the collective mandate for all AI agents working on the Signal Engine.
> It ensures that every agent operates under the same "M7-Live" safety and engineering standards.

## 1. The Prime Mandate: "Always Test, Verify, and Prove"
Every agent, regardless of their role (Quant, ML, or SE), must adhere to the following:
- **No Unverified Changes:** Never assume a change is correct. Every modification must be validated by running the project's test suite or a targeted reproduction script.
- **Mandatory Empirical Proof:** Fulfilling a request without providing evidence of a passing test (e.g., `uv run pytest` output) is a violation of project standards.
- **Test-Driven Bug Fixes:** For any bug fix, you must first create a reproduction case that demonstrates the failure, then prove the fix resolves it.

## 2. Shared Architectural Constraints
All agents must respect the system's foundational pillars:
- **Determinism Boundary:** Do not introduce non-deterministic logic (like live LLM calls) into the hot tick loop.
- **No-Lookahead Invariant:** Ensure all data reads and strategy logic use explicit `as_of` timestamping.
- **Non-Blocking Hot Path:** Never perform synchronous I/O or long-running network calls inside `run_forward.py`. Use the background OMS or async worldview caches.

## 3. Verification Protocol for All Agents
Before marking any task as complete, an agent MUST:
1. Run `uv run pytest` to ensure no regressions were introduced.
2. Run `uv run ruff check .` and `uv run mypy signal_engine/`.
3. Provide the user with the specific command and output that serves as **executable proof** of the work.

---
**Verification Status:** Mandatory | **Audit Trail:** Required | **Safety Gate:** Active
