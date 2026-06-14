# Hand-off — Finish the build (M6 data · C9 basket · C10 LLM features · M7 money rail)

> Audience: an autonomous coding agent (Aider/DeepSeek/Gemini) working **without** the design
> conversation. This is a self-contained, executable contract. Build the four milestones **in the
> order given**. After each milestone, run **its** gate (each section ends with one) and only move
> on when it is green. Do not broaden scope. When in doubt about a rule, **stop and report** — do
> not invent a workaround.
>
> This is the same project whose strategy library you (or a sibling agent) already expanded. The
> one failure mode that batch hit: **confusing a strategy's registered `meta.name` with its module
> filename in an `__init__.py` import.** The import name is always the **filename**. Don't repeat it.

---

## 0. What this project is, and the prime directive

A systematic signal engine that runs economically-motivated strategies as **honestly-measured**
experiments, then (M7) can route the surviving signals to a real venue. The validation harness is
the spine. The prime directive, which every milestone below serves:

> **Every reported number is out-of-sample and net-of-cost, nothing looks ahead, and nothing can
> move real money by accident.**

You are extending a working system, not starting one. **§1 lists what already exists — USE those
interfaces, do not recreate them.**

---

## 1. What already exists (use these — do NOT rebuild)

| Thing | Where | Signature you must call |
|-------|-------|-------------------------|
| OHLCV store (read/write) | `signal_engine/data/store.py` | `write_ohlcv(df, symbol, asset_class) -> None` · `read_ohlcv(symbol, start=None, end=None, as_of=None) -> pl.DataFrame` |
| Crypto ingest (the adapter to MIRROR) | `signal_engine/data/ingest/ccxt_crypto.py` | `ingest_binance_ohlcv(symbol, timeframe="1d", start_date=...) -> None` → ends in `write_ohlcv(df, symbol, "crypto")` |
| OHLCV schema (exact columns) | enforced in `store.py` | `symbol, timestamp_utc, open, high, low, close, volume, source, as_of` |
| Strategy registry | `signal_engine/strategies/registry.py` | `load_library()`, `all_names(family=None)`, `get(name)`, `instantiate_all(family=None)` |
| Portfolio combine | `signal_engine/portfolio/risk.py` | `correlation_combine(strategy_returns, *, target_vol, max_leverage, dup_threshold) -> CombineResult` (`.weights`, `.gross`) |
| Cost model (single source of truth) | `signal_engine/costs/cost_model.py` | `CostModel(cfg).cost(*, notional, side, price, volatility, adv=None) -> CostBreakdown` (`.total`) |
| Execution venue (abstract) | `signal_engine/execution/venue.py` | `ExecutionVenue` ABC: `place_order(client_order_id, symbol, side, notional) -> Order`, `cancel_order(id) -> bool`, `positions() -> list[Position]`, `account() -> dict[str,float]` |
| Paper venue (concrete, working) | `signal_engine/execution/paper.py` | `PaperVenue(cost_model, initial_cash=10000.0)` + `process_fills(symbol, price, volatility, adv=0.0)` |
| Live venue STUB to fill | `signal_engine/execution/brokers/binance_testnet.py` | `BinanceTestnetVenue(api_key="", secret="")` — mock today, real in M7 |
| Reconciliation | `signal_engine/reconciliation/recon.py` | `run_full_reconciliation(internal_cash, internal_positions, venue, modelled_cost, realised_cost, backtest_expected_return, paper_forward_return) -> ReconReport` |
| Lifecycle state machine | `signal_engine/learning/lifecycle.py` | `evaluate_transition(state, *, promotion=None, paper=None, decay=None, start_paper=False)` |
| Signal output | `signal_engine/signals/output.py` | `Signal(instrument: str, direction, size, ...)` — one per instrument |
| Config root | `signal_engine/config.py` | `Settings`: `.universe .data .costs .validation .paper .risk .llm .obs`; `get_settings()` |
| Orchestrator (single-symbol today) | `signal_engine/scheduler/run_m1.py` | line ~52 `symbol = settings.universe.instruments[0]` is the bottleneck C9 fixes |

`config.py` already has `RiskConfig.caps` = `{leverage, per_instrument, portfolio_dd_killswitch}`
and `LLMConfig` = `{policy, used_in, cache, spend_budget:{daily_cap_usd, alarm}}`. **Reuse them.**

---

## 2. Binding ground rules (every milestone)

1. **Determinism boundary (CI test `T-BND`, `tests/test_import_boundary.py`).** The numeric core —
   `features/ strategies/ costs/ validation/ portfolio/ signals/` — must import **no** LLM/agent/
   network client (`openai`, `anthropic`, `google.generativeai`, `langchain`, `litellm`,
   `signal_engine.agents`, …). Any code that talks to an LLM lives **only** in
   `signal_engine/agents/` (reserved, outside the boundary). The test fails the build if violated.
2. **No lookahead.** A value at time *t* uses only rows with `timestamp_utc <= t`. Every feature
   takes an explicit `as_of` and filters to it (mirror `features/numeric.py::_filtered_sorted`).
3. **Single cost model, net-of-cost only.** All P&L is after `CostModel` costs. Never add a second
   cost path; never report gross.
4. **Module import name = filename.** In any `__init__.py`, import the **file**, not the registered
   name. (The bug the last batch hit.)
5. **Credentials are env-vars ONLY.** Never hardcode a key/secret in code, config YAML, or a test.
   Read live keys from environment (e.g. `os.environ["BINANCE_API_KEY"]`). If a key is ever pasted
   into a file, that is a defect — fail and report.
6. **Default to safe.** Anything that can move real money is **off by default** and must be armed by
   explicit config + env credentials (see §6).
7. **Git:** never `git add -A`. Stage only files you created/edited. All commands via `uv run`.

---

## 3. Milestone M6 — Equities data adapters

**Goal:** ingest US-equities OHLCV into the existing store, identical schema to crypto, so the rest
of the engine (already asset-class-partitioned) runs on equities with zero downstream change.

**Files to create:**
- `signal_engine/data/ingest/yfinance_equities.py`
- `signal_engine/data/ingest/stooq_equities.py` (no-API-key fallback)
- extend `tests/test_data_layer.py` (or add `tests/test_equities_ingest.py`)

**Tasks:**
1. `ingest_yfinance_ohlcv(symbol: str, start_date: str = "2015-01-01", bar: str = "1d") -> None`
   — mirror `ingest_binance_ohlcv`. Fetch via `yfinance`, build a `pl.DataFrame` with EXACTLY the
   nine schema columns, `source="yfinance"`, and `as_of = timestamp_utc + bar_duration` (one day for
   `1d`, same rule the crypto adapter uses — the bar is only knowable after it closes). End with
   `write_ohlcv(df, symbol, "us_equities")`.
2. `ingest_stooq_ohlcv(symbol: str, start_date: str = "2015-01-01") -> None` — same contract,
   `source="stooq"`, pulls Stooq CSV (no key). This is the offline/no-quota fallback.
3. Config: extend `UniverseConfig` (in `config.py`) additively so instruments can be tagged by asset
   class without breaking crypto. Add `equities: list[str] = []` (default empty → crypto path
   unchanged). Document in `config.yaml` under `universe:`.
4. **Do not** put network calls in the numeric core; ingest modules under `data/ingest/` may use the
   network (they are not in `T-BND`'s NUMERIC_CORE list — verify they aren't).

**M6 acceptance gate (all true):**
- `uv run ruff check signal_engine/ tests/` clean · `uv run mypy signal_engine/` clean.
- A mocked-`yfinance` test (no live network in CI) calls `ingest_yfinance_ohlcv("AAPL")`, then
  `read_ohlcv("AAPL")` returns rows with the exact schema, `source=="yfinance"`, and
  `as_of == timestamp_utc + 1 day`. (Mirror `test_data_layer.py::test_ingest_crypto`.)
- `read_ohlcv("AAPL", as_of=<mid>)` filters out future bars (no-lookahead), proven by a test.
- `uv run pytest -q` fully green.

---

## 4. Milestone C9 — Basket orchestration (the spine; highest care)

**Goal:** run the **whole registry of strategies across the whole universe**, combine them with the
existing correlation-aware combiner, and emit **one Signal per instrument** — replacing the
single-symbol path in `run_m1.py`. This is where lookahead and cost bugs do the most damage; hold
the line on §2.1–2.3.

**Files:**
- new `signal_engine/scheduler/run_basket.py` (do NOT delete `run_m1.py`; leave it as the proven
  single-symbol reference). `run_basket.py` may import helpers from `run_m1.py`.
- `tests/test_c9_basket.py`

**Tasks:**
1. Loop over the full universe (`settings.universe.instruments` + `settings.universe.equities`), not
   `instruments[0]`. For each instrument: ingest (idempotent) → `read_ohlcv(symbol)` → thread a
   single `as_of` (the last closed bar) through everything.
2. For each instrument, evaluate **every** registered strategy via `registry.instantiate_all()`
   (call `registry.load_library()` first). Build each strategy's out-of-sample net-of-cost return
   series exactly as `run_m1.py` does for one strategy — reuse that code, do not fork the cost or
   validation logic.
3. Feed the per-strategy OOS return series into `correlation_combine(...)` (params from
   `settings.risk`: `target_vol`, `max_leverage` from `caps.leverage`). Use the returned
   `.weights` to size the per-strategy contribution.
4. Emit one `Signal` per instrument (net direction/size after combine). `Signal.instrument` is a
   `str`, so produce a **list** of `Signal`s, one per instrument. Respect the experimental-sizing
   rule already in `signals/output.py` (`status="experimental"` ⇒ `size == 0.0`).
5. **No lookahead across the basket:** the combine at decision time *t* may use only returns with
   `timestamp_utc <= t`. Assert this in the test.

**C9 acceptance gate:**
- ruff + mypy clean.
- `tests/test_c9_basket.py`: on synthetic multi-symbol data, `run_basket` produces ≥1 `Signal` per
  instrument; combined gross leverage ≤ `caps.leverage`; a strategy fed future-only data does not
  change a past decision (no-lookahead assertion); two identical strategies do not double-count
  (combine de-dup holds).
- `uv run pytest -q` fully green; `T-BND` still green.

---

## 5. Milestone C10 — LLM feature cache (boundary-safe)

**Goal:** add LLM-derived features (e.g. news sentiment) **without** breaking the determinism
boundary. The rule: LLM calls happen **at build time inside `signal_engine/agents/`**, results are
cached to disk keyed by `as_of`; the numeric `features/` layer only ever **reads the cache** and
imports no LLM client.

**Files:**
- new package `signal_engine/agents/` (this is the ONLY place an LLM client may be imported).
  - `signal_engine/agents/__init__.py`
  - `signal_engine/agents/llm_features.py` — build-time fetch + cache writer.
- `signal_engine/features/llm_cache.py` — pure reader: `calculate_llm_sentiment(df, as_of) ->
  pl.DataFrame` that reads cached values, never calls an LLM. (Lives in `features/`, so it MUST stay
  client-free or `T-BND` fails.)
- `tests/test_c10_llm_features.py`

**Tasks:**
1. In `agents/llm_features.py`, fetch the LLM feature (use the **Anthropic** API, model from config,
   key from `os.environ["ANTHROPIC_API_KEY"]`). Respect `settings.llm.spend_budget.daily_cap_usd`
   (stop when exceeded; honor `cache=True`). Write results to a cache (DuckDB table or parquet under
   the data store) keyed `(symbol, timestamp_utc, feature_name, model)`; the cached row's `as_of`
   equals the bar's `as_of` so the reader stays point-in-time.
2. In `features/llm_cache.py`, `calculate_llm_sentiment(df, as_of)` reads only cached rows with
   `timestamp_utc <= as_of` and joins them onto `df`. **No network, no LLM import here.**
3. Provide an offline test path: the test injects a fake cache (writes rows directly) and asserts the
   reader is no-lookahead and deterministic — **no live API call in CI**.

**C10 acceptance gate:**
- ruff + mypy clean.
- `T-BND` green — `features/llm_cache.py` imports no forbidden client; the LLM client appears only
  under `signal_engine/agents/`.
- `tests/test_c10_llm_features.py`: appending future cache rows does not change a past `as_of`
  value (no-lookahead); same inputs → same output (determinism); reader returns `df` unchanged when
  the cache is empty (graceful absence).
- `uv run pytest -q` fully green.

---

## 6. Milestone M7 — Live execution money rail (build it; ship it INERT)

**Goal:** complete the path from signal → real order, built on the existing `ExecutionVenue` ABC.
You ARE building the live path. The non-negotiable: it is **off by default and explicitly armed** —
the spec's rule is "going live is a config switch, not a rewrite," paper-first, money you can lose.

**Files:**
- `signal_engine/execution/pretrade.py` — pre-trade risk gate.
- `signal_engine/execution/oms.py` — order management state machine.
- `signal_engine/execution/killswitch.py` — drawdown / halt control.
- fill in `signal_engine/execution/brokers/binance_testnet.py` (testnet, real API shape) and add
  `signal_engine/execution/brokers/binance_live.py` (live; real keys from env).
- extend `config.py` with `ExecutionConfig`; extend `reconciliation/recon.py` for halt.
- `tests/test_m7_execution.py`

**Tasks:**
1. **`ExecutionConfig`** (new nested config, default-safe):
   `mode: Literal["internal_sim","testnet","live"] = "internal_sim"` (DEFAULT paper),
   `pre_trade_checks: list[str]`, `order_timeout_sec: int = 30`, `retry_max: int = 3`. Credentials
   are **NOT** in config — they come from env (`BINANCE_API_KEY`, `BINANCE_API_SECRET`, etc.). Add
   `execution:` to `config.yaml` with `mode: internal_sim`.
2. **Pre-trade gate** (`pretrade.py`): a function/decorator wrapping `place_order` that REJECTS an
   order breaching `settings.risk.caps` — `per_instrument` notional, portfolio `leverage`, and the
   `portfolio_dd_killswitch` drawdown. Also a fat-finger absolute-notional check. Rejected orders
   return an `Order` with `status="rejected"`, never reach the venue.
3. **OMS** (`oms.py`): order state machine (pending → submitted → filled/rejected/canceled),
   idempotent by `client_order_id` (reuse the venue's idempotency), timeout + bounded retry
   (`retry_max`), and a persisted order ledger for audit.
4. **Kill-switch** (`killswitch.py`): trips on `portfolio_dd_killswitch` breach (or manual flag);
   once tripped, all `place_order` calls are blocked until explicitly reset. Wire it into the gate.
5. **Reconciliation-as-halt:** change the recon path so a `ledger_match == False` (or a
   position/cash mismatch beyond tolerance) **halts trading** — broker is source of truth — instead
   of only logging (today `run_m1.py` only `logger.error`s). Surface via the kill-switch.
6. **LiveVenue:** implement `binance_testnet.py` against the real testnet REST shape and
   `binance_live.py` against live, both `ExecutionVenue` subclasses, keys from env. Selected by
   `ExecutionConfig.mode`. **`mode="live"` must require BOTH the config flag AND the env keys
   present — missing either ⇒ refuse to start, do not silently fall back.**
7. **Gated capital ramp:** encode the stages `paper_forward → tiny_real → scaled` as an explicit,
   ordered gate that cannot skip a stage; promotion between stages requires the live-vs-backtest
   tracking evidence (reuse `learning/lifecycle.py` evidence types). It must NOT auto-arm — moving to
   a real-money stage is an explicit operator action recorded in config/state, never inferred.

**M7 acceptance gate (safety is the gate):**
- ruff + mypy clean; `uv run pytest -q` fully green.
- **Default is paper:** with stock `config.yaml`, `mode == "internal_sim"`; no code path reaches a
  live broker. Test asserts this.
- **No secrets in repo:** grep the diff — no API key/secret literal in any file (test or otherwise);
  live venues read env only. Test asserts live venue raises if env keys absent while `mode="live"`.
- **Pre-trade gate test:** an order over `per_instrument` / over `leverage` / during a tripped
  kill-switch is `status="rejected"` and never hits the venue.
- **Kill-switch test:** a drawdown past `portfolio_dd_killswitch` trips it; subsequent orders blocked
  until reset.
- **Recon-as-halt test:** a forced ledger mismatch halts trading (kill-switch trips), not just logs.
- **Ramp test:** the ramp refuses to jump `paper_forward → scaled` without passing `tiny_real`, and
  refuses to arm a real-money stage without the explicit operator flag.

---

## 7. Master verify (run at the very end, after all four)

```bash
uv run ruff check signal_engine/ tests/
uv run mypy signal_engine/
uv run pytest -q                      # ALL tests, incl. T-BND, T-LOOK, the new M6/C9/C10/M7 suites
```
Then the real-data smoke (must not all-zero):
```bash
uv run python -c "
from signal_engine.scheduler import run_basket
run_basket.main()   # or the documented entry point; must emit >=1 Signal per instrument
"
```

---

## 8. Build order (strict)

1. **M6** (smallest, unblocks equities) → gate green.
2. **C9** (basket; depends on the library already present) → gate green.
3. **C10** (LLM features; isolated behind the boundary) → gate green.
4. **M7** (money rail; last, safety-gated) → gate green.

Do them in this order. Run each milestone's gate before starting the next, so a failure in M7 never
calls M6–C10 into question. If any rule in §2 forces a strategy/feature/venue to be unbuildable
within the rules, **stop and report** rather than working around it.

---

## 9. Hard guardrails recap (violating any = failed job)

- Determinism boundary intact (`T-BND` green; LLM code only in `agents/`).
- No lookahead anywhere (explicit `as_of`, trailing-only).
- Net-of-cost only, single `CostModel`.
- Credentials env-only, never in repo; live path off by default, explicitly armed.
- Import the filename, not the registered name, in every `__init__.py`.
- Never `git add -A`; everything via `uv run`.
- Stop-and-report on ambiguity. Correctness beats coverage.
