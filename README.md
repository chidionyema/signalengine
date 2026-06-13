# Signal Engine

A free/open-source systematic strategy lab + signal generator. It generates strategies,
validates them against out-of-sample evidence, runs survivors on paper money against live
markets, reconciles simulation against reality, and outputs signals carrying their own track
record and risk bounds.

**The one principle:** every number the system reports is an out-of-sample number, and the
validation harness is built first. A correct verdict of *"no edge here"* is a useful output.

Two hard rules:
1. **Determinism boundary** — the numeric backtest/validation core never calls an LLM live.
   LLMs run only in ingestion/research and write cached features. A backtest re-run is identical.
2. **Single cost model** — one `CostModel`, imported everywhere. Every P&L is net of cost.

## Docs
- `signal-engine-spec.pdf` — the full vision (Parts 0–17).
- `PLAN.md` — milestones M0–M7, principal decisions (D1–D9), risks.
- `docs/HANDOVER_M1.md` — the executable contract for the first vertical slice.

## Status
- **M0 (this commit):** repo scaffold + structured-JSON observability + CI guard tests
  (import-boundary, determinism placeholder). The vertical slice (M1) is in progress per
  `docs/HANDOVER_M1.md`.

## Quickstart (uv)
```bash
uv sync                            # create venv + install (deps incl. dev)
uv run ruff check .                # lint
uv run mypy                        # typecheck
uv run pytest                      # tests (incl. determinism-boundary guard)
uv run signal-engine-run           # M0 smoke: JSON log line + heartbeat -> data_store/obs.duckdb
```
