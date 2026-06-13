# Signal Engine — Implementation Plan (Principal Hand-off)

> Source of truth: `signal-engine-spec.pdf` (16 pages, Parts 0–17). This plan does not
> replace the spec — it sequences it, makes the open architectural decisions, and points the
> implementing agent at the first executable slice (`docs/HANDOVER_M1.md`).

---

## 1. The one principle (do not lose this)

**Every number the system reports is an out-of-sample number, and the validation harness is
built first.** Strategies plug into the harness; the harness is the spine. A correct verdict of
"no edge here" is a *useful* output. Profit is the hope; trustworthy measurement is the
deliverable.

Two hard rules that constrain every design choice:

1. **Determinism boundary (Part 7).** The numeric backtest/validation core *never* calls an
   LLM live. LLMs run only in ingestion/research and write **cached features**; the core
   consumes those deterministically. A backtest re-run must give *identical* results.
2. **Single cost model (Part 5).** One `CostModel` object, imported everywhere — backtest,
   forward-test, paper. No surface estimates cost differently. Every P&L is net-of-cost.
   Costs start pessimistic; calibrated *down* only by reconciliation evidence, never up by hope.

If a proposed change violates either rule, it is wrong regardless of how good it looks.

---

## 2. Principal decisions (made now, so the agent isn't guessing)

These resolve the spec's open choices. Each is reversible; rationale given so they can be
revisited with cause.

| # | Decision | Choice | Rationale |
|---|----------|--------|-----------|
| D1 | Backtest engine | **Custom thin vectorized core** (pandas/numpy/polars). *Not* Backtrader/Zipline/Nautilus/LEAN. | Heavyweight frameworks ship their own fill + cost models and event loops that fight the "single source of truth cost model" and "determinism" requirements. A thin core gives full control over OOS discipline and the determinism boundary. VectorBT can be added *later* purely for fast param sweeps, never as the system of record. |
| D2 | Language / runtime | **Python 3.11+** | Spec stack (yfinance, ccxt, duckdb, statsmodels) is Python-native. 3.11+ for performance + typing. |
| D3 | Package / env manager | **uv** (`pyproject.toml`, locked) | Fast, reproducible, single tool. Venv is mandatory (user standing rule). Falls back to plain venv+pip if uv unavailable. |
| D4 | Storage | **DuckDB + Parquet**, partitioned by `(asset_class, symbol)` | Per spec Part 3/13. Local, free, point-in-time helpers in `data/store.py`. |
| D5 | First asset class | **Crypto via CCXT (Binance)**; paper via **Binance testnet** | Per spec `universe.start_with: crypto` — free data, 24/7, real testnet. No equity-market-hours complexity in M1. |
| D6 | First strategy | **Time-series momentum** on **one instrument** (BTC/USDT, daily bars) | Spec's named first milestone. Simple, well-understood, has a real economic thesis (trend/under-reaction risk premium). |
| D7 | Observability sink (M1) | **Structured JSON logs to file + DuckDB metrics table** | Prometheus/Grafana is overkill for the vertical slice; spec allows "even DuckDB behind a small dashboard". Grow later. |
| D8 | Config | **Single `config.yaml`** loaded into a typed settings object | Per spec Part 13A. One file drives universe, costs, validation, paper, llm, risk. |
| D9 | Determinism enforcement | **Hard CI guard**: numeric core packages forbidden from importing the `agents/`/`llm` runtime client; backtest re-run hash-checked in tests | Makes rule #1 mechanically enforced, not just documented. |

**Open question for the user (non-blocking):** D1 (custom core vs adopting VectorBT/Nautilus)
is the one decision that materially reshapes the build. I recommend custom; flag now if you'd
rather adopt a framework before the agent starts.

---

## 3. Build sequence (from spec Part 14, sequenced into shippable milestones)

The rule: **prove the loop before scaling.** Each milestone ends with a green acceptance gate.

- **M0 — Observability + repo scaffold (day 0).** Structured JSON logging, a metrics sink,
  health heartbeats, alert stub. Thin, but in place so everything after is observable. Repo
  layout (Part 12), `config.yaml`, `pyproject.toml`, CI with the determinism guard (D9).
- **M1 — The vertical slice (THE milestone).** Harness + cost model + one momentum strategy
  on BTC/USDT, end to end: ingest → store → features → strategy → **walk-forward + CPCV +
  deflated Sharpe + trial log** → paper execution (Binance testnet) → **ledger + cost
  reconciliation** → provenance-carrying signal. **Detailed spec: `docs/HANDOVER_M1.md`.**
  *Nothing else is built until this loop is sound and honest.*
- **M2 — Validation depth.** Robustness (parameter plateau, sub-periods, regimes,
  bootstrap/Monte-Carlo), min track-record length, reality-check/SPA test. Promotion gate fully
  enforced.
- **M3 — Strategy library + LLM features.** Grow to ~50 strategies across families (technical /
  fundamental / event). Add cached LLM news/filing features and hypothesis-gen — *cached,
  gated, determinism boundary respected*.
- **M4 — Portfolio/risk + live information loop.** Correlation-aware combine, vol-target,
  kill-switches, dedup of correlated bets. News/fundamental ingestion, economic calendar,
  regime overlay (Part 15 — the three loops kept strictly apart).
- **M5 — Self-learning lifecycle.** candidate → backtest_validated → paper_forward →
  live_signal → retired. Safe-to-learn loops (cost calib, vol/regime, sizing, hypothesis-meta)
  vs gated-hard (price-prediction params, forward-only promotion).
- **M6 — Expand basket.** US equities (Alpaca paper) → FX (OANDA practice) → commodities.
- **M7 — Live execution path.** ExecutionVenue interface battle-tested on paper: pre-trade
  gate, OMS (idempotency/partial fills/retries), kill-switch, recon-as-halt-condition. Then the
  gated capital ramp: paper-forward → tiny real → scaled-within-caps. **Last, only with money
  you can lose.**

---

## 4. Acceptance — how we know it's useful (not self-deluding)

Carry these through every milestone (spec Part 14):

1. The harness reports **out-of-sample** numbers (walk-forward + deflated), never raw in-sample.
2. **Reconciliation matches**: internal ledger and broker paper account agree; cost gaps are
   explained and fed back into the cost model.
3. **Paper-forward tracks the backtest** within tolerance for a promoted strategy — the overfit
   detector is green.
4. A strategy becomes a **live signal only after surviving forward paper on unseen data**.
5. **"No edge" outcomes are recorded honestly** and retire the strategy, rather than tuned away.

---

## 5. Top risks the agent must actively defend against

- **Lookahead leakage** — a feature at time *t* using data not available at *t*. This single bug
  fakes most "great" backtests. Enforce point-in-time alignment and an explicit `as_of` on every
  feature call (Part 3).
- **Survivorship bias** — historical universes must include delisted/renamed instruments.
- **Multiple-testing illusion** — many strategies × params produces lucky winners. Every config
  ever evaluated goes in the **trial log**; scoring uses **Deflated Sharpe**, not raw Sharpe.
- **Cost-model drift across surfaces** — if backtest and paper compute cost differently, the
  overfit detector lies. One object, imported everywhere (D-rule #2).
- **Determinism erosion** — any LLM call sneaking into the numeric path breaks reproducibility.
  CI guard (D9) is mandatory, not optional.
- **Knife-edge params** — a real edge sits on a broad plateau, not a sharp peak. Robustness in M2.

---

## 6. What the agent does next

1. Read `docs/HANDOVER_M1.md` end to end.
2. Build **M0** (scaffold + observability + CI determinism guard) and stop at its gate.
3. Build **M1** as a single vertical slice; do **not** broaden scope (more strategies, more
   assets, LLMs) until the M1 acceptance gate is green.
4. Report the M1 acceptance evidence (the OOS numbers, the recon match, the determinism hash)
   before requesting promotion to M2.
