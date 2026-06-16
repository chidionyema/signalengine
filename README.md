# Signal Engine

A high-fidelity systematic strategy lab and signal generator. It is designed to bridge the gap between backtest idealism and live-market reality through a strict **Determinism Boundary** and a decoupled **Worldview Engine**.

**The core principle:** Every number the system reports is an out-of-sample number. The validation harness is built first, and a correct verdict of *"no edge here"* is considered a successful output.

## 🏗 System Architecture

The engine is built on three foundational pillars:

1.  **The Determinism Boundary (Hot Loop):** A purely functional, O(1) tick loop that maintains a no-lookahead invariant. It performs point-in-time reads from DuckDB caches and executes strategy logic without any blocking I/O.
2.  **The Worldview Engine (Cognitive Layer):** An asynchronous AI pipeline that synthesizes macro narratives and news sentiment using Anthropic Claude and Google Gemini models (configured per `worldview.model`). It declares "narrative shifts" that allow numeric strategies to filter their signals based on global context. LLMs run only in ingestion/research and write cached features — the numeric core never calls an LLM live (the Determinism Boundary).
3.  **The Shadow Tracker & Recon:** A mandatory safety layer that monitors the "Tracking Ratio" (Paper vs. Backtest) and performs "Reconciliation-as-a-Halt" before every tick to prevent trading on ghost positions or corrupted state.

## 🛡 Engineering Standards: "Always Test, Verify, and Prove"

Every change to this codebase must be accompanied by an **executable proof of correctness**. This is a foundational requirement (see `GEMINI.md`).

-   **Empirical Proof:** Fulfilling a request without evidence of a passing test or reproduction script is a violation of project standards.
-   **No-Lookahead Invariant:** Explicit `as_of` timestamping is mandatory for all data and logic.
-   **Non-Blocking Hot Path:** Disk and network I/O must be decoupled from the `ForwardRunner` tick loop via asynchronous workers.

## 🧪 Verification & Regression

To ensure the integrity of the "M7-Live" readiness state, run the full verification suite before any deployment:

```bash
# 1. Run full test suite (230+ tests)
uv run pytest

# 2. Run high-fidelity M7 readiness tests
uv run pytest tests/test_m7_readiness.py

# 3. Static Analysis
uv run ruff check .
uv run mypy signal_engine/
```

### Key Regression Guards
-   `tests/test_determinism.py`: Guards against lookahead bias.
-   `tests/test_import_boundary.py`: Guards against circular or heavy imports in the hot loop.
-   `tests/test_risk_primitives.py`: Guards against mathematical regressions in portfolio math.
-   `tests/test_m7_readiness.py`: Guards the mandatory reconciliation and audit layers.

## 🚀 Performance Targets

| Operation | Target | Current |
|---|---|---|
| Daemon cold-start import | < 2s | 1.54s |
| ForwardRunner warmup | < 1s | 0.38s |
| Per-tick latency (daily bar) | < 50ms | ~12ms (O(1) optimized) |
| OMS Submission latency | < 1ms | < 1ms (Async) |

See `docs/PERFORMANCE_AUDIT.md` for the full tick-path breakdown and the
remaining optimization backlog.

## 🏃 Running the System

```bash
uv sync                                  # create venv + install (deps incl. dev)
```

The live stack is three long-running processes. Run each in its own terminal
(or background them):

```bash
# 1. Trading daemon — runs the ForwardRunner tick loop, persists the PaperVenue
#    book + equity to data_store/venue_state.json and writes obs/oms DuckDBs.
#    Starts fresh at $10,000 when no venue_state.json is present.
uv run signal-engine daemon

# 2. Command Center dashboard — http://127.0.0.1:8501
#    Live equity/positions, real-time mark-to-spot P&L, trade history.
uv run streamlit run dashboard/app.py --server.port 8501

# 3. Read-only API / health endpoints — http://127.0.0.1:8000
uv run python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

> **Single writer:** run exactly one `signal-engine daemon` at a time. DuckDB is
> single-writer-per-file; a second daemon double-trades the paper account and
> contends on the ledger. The dashboard and API are read-only and safe to run
> alongside it.
>
> **Fresh start:** to reset to a clean $10,000 balance, stop the daemon, delete
> `data_store/venue_state.json` (back it up first), optionally clear the
> `oms_ledger` / `equity` history, then restart the daemon.

The live ingest design (rate limiting, closed-bar rule, merge-write, integration
point) is documented in `docs/LIVE_FEED_SPEC.md`.

## 📚 Docs

- `signal-engine-spec.pdf` — the full vision (Parts 0–17).
- `PLAN.md` — milestones M0–M7, principal decisions (D1–D9), risks.
- `docs/HANDOVER_M1.md` — the executable contract for the first vertical slice.
- `docs/LIVE_FEED_SPEC.md` — rate-limited live ingest design.
- `docs/PERFORMANCE_AUDIT.md` — tick-path latency breakdown + backlog.
- `GEMINI.md` — the "Always Test, Verify, and Prove" engineering contract.

---
