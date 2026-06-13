# Hand-off Spec — M0 + M1 (the vertical slice)

> Audience: the implementing agent. Read `../PLAN.md` first for the principal decisions
> (D1–D9) and the two hard rules. This document is the executable contract for the first two
> milestones. Build M0, stop at its gate, then build M1 as one vertical slice. **Do not broaden
> scope** (extra strategies, assets, or any live LLM call in the numeric path) until M1's
> acceptance gate is green.

---

## 0. Ground rules (binding)

- **Determinism boundary.** Nothing under `features/numeric.py`, `strategies/`, `costs/`,
  `validation/`, `portfolio/`, `signals/` may import an LLM/agent client. A re-run of any
  backtest must produce a byte-identical result hash. Enforced by a CI test (§7, T-DET).
- **Single cost model.** `costs/cost_model.py` is the *only* place cost is computed. Backtest,
  forward-test and paper all import the same instance built from `config.yaml`. No second
  estimate anywhere.
- **No lookahead.** Every feature function takes an explicit `as_of` timestamp and may read
  only rows with `timestamp_utc <= as_of`. A feature that peeks is a P0 bug.
- **Net-of-cost only.** No surface ever displays a gross-only P&L number.
- **Venv mandatory.** All commands run inside the project venv. No global installs.

---

## 1. Tech & layout

- Python 3.11+, managed by **uv** (`pyproject.toml` + `uv.lock`). Core deps: `polars`,
  `pandas`, `numpy`, `scipy`, `statsmodels`, `duckdb`, `pyarrow`, `ccxt`, `pyyaml`,
  `pydantic` (typed config), `structlog` (JSON logs), `pytest`, `ruff`, `mypy`.
- Repo layout — create exactly this (subset of spec Part 12 needed for M0/M1; stub the rest
  with a `__init__.py` so imports resolve):

```
signal-engine/
  README.md                  # condensed spec + run instructions
  config.yaml                # Part 13A — typed-loaded
  pyproject.toml
  signal_engine/             # importable package root
    config.py                # loads + validates config.yaml -> Settings (pydantic)
    data/
      ingest/ccxt_crypto.py  # fetch OHLCV from Binance via ccxt; idempotent ingestion job
      store.py               # DuckDB + Parquet read/write; point-in-time helpers
    features/numeric.py      # deterministic technical features (momentum)
    strategies/base.py       # Strategy protocol (uniform interface)
    strategies/ts_momentum.py
    costs/cost_model.py      # single source of truth
    validation/
      walkforward.py
      cpcv.py                # purged + embargoed CV
      deflated_sharpe.py     # DSR + min track-record length
      trial_log.py           # every config evaluated -> DuckDB
      metrics.py             # sharpe, dd, hit_rate, turnover (net-of-cost)
    execution/
      venue.py               # abstract ExecutionVenue
      paper.py               # PaperVenue: internal sim OR binance testnet
      brokers/binance_testnet.py
    reconciliation/recon.py  # ledger + cost reconciliation
    signals/output.py        # provenance-carrying Signal
    obs/
      logging.py             # structured JSON logger factory
      metrics_sink.py        # write run metrics to DuckDB
      health.py              # heartbeat emitter
      alerts.py              # stub: log-level alert (Telegram/email later)
    scheduler/run_m1.py      # orchestrates the end-to-end M1 loop
  tests/
  data_store/                # gitignored; DuckDB file + parquet land here
```

---

## 2. M0 — Observability + scaffold (day 0)

**Goal:** thin observability and a working skeleton, so everything in M1 is observable from the
first line.

Tasks:
- **M0.1** `pyproject.toml` + `uv.lock`; `ruff`, `mypy`, `pytest` configured. `make`/`uv`
  scripts: `lint`, `typecheck`, `test`, `ingest`, `run`.
- **M0.2** `config.py`: load `config.yaml` into a typed `Settings` (pydantic). Fail loudly on
  missing/invalid keys. Provide `get_settings()` (cached).
- **M0.3** `obs/logging.py`: `structlog` JSON logger. Every log line carries context
  (`run_id`, `strategy`, `instrument`, `ts`). One `get_logger(name)` factory.
- **M0.4** `obs/metrics_sink.py`: append run metrics to a DuckDB table `metrics(run_id, ts,
  name, value, tags)`. `obs/health.py`: `heartbeat(job)` writes to `heartbeats` table.
- **M0.5** `obs/alerts.py`: `alert(level, msg, **ctx)` — for M0 just logs at WARN/ERROR; real
  channels later.
- **M0.6** CI workflow (`.github/workflows/ci.yml` or local `uv run` make target): lint +
  typecheck + tests, **including the determinism guard test (T-DET) and the import-boundary
  test (T-BND)** from §7.

**M0 gate:** `uv run lint && uv run typecheck && uv run test` green; a hello-world run writes a
JSON log line and a heartbeat row to DuckDB.

---

## 3. M1 — Interfaces (build to these contracts exactly)

### 3.1 Data contract (per bar)
Every stored OHLCV row: `symbol, timestamp_utc, open, high, low, close, volume, source,
as_of`. `as_of` = ingestion/availability time; for daily crypto bars `as_of = bar_close_time`.
Store partitioned Parquet under `data_store/ohlcv/asset_class=crypto/symbol=BTC-USDT/`.
`store.py` exposes:
```python
def write_ohlcv(df, symbol, asset_class) -> None
def read_ohlcv(symbol, start=None, end=None, as_of=None) -> pl.DataFrame  # as_of filters rows: timestamp_utc <= as_of
```

### 3.2 Strategy interface (`strategies/base.py`)
```python
class Strategy(Protocol):
    meta: StrategyMeta  # {name, thesis, asset_classes, frequency, params, param_ranges}
    def features(self, data: pl.DataFrame, as_of: datetime) -> pl.DataFrame: ...   # deterministic, no lookahead
    def target_position(self, features: pl.DataFrame, params: dict) -> float: ...  # weight in [-1, 1] per instrument
```
- `meta.thesis` is **required, non-empty, written before testing.** A strategy with an empty
  thesis must fail validation construction. (Spec Part 4: a rule with no reason is a curve-fit.)
- `ts_momentum.py` thesis (use verbatim or refine): *"Time-series momentum captures slow
  diffusion of information and under-reaction to trends; assets that have risen over the lookback
  tend to keep rising over the holding horizon — a documented behavioural/structural premium."*
  Params: `lookback` (e.g. 30/60/90 d), `vol_window`, `holding`. `param_ranges` for the sweep.

### 3.3 Cost model (`costs/cost_model.py`)
```python
class CostModel:
    def __init__(self, cfg: CostConfig): ...          # built from config.yaml costs block
    def cost(self, *, notional, side, price, volatility, adv=None) -> CostBreakdown
    # components: commission/fees, spread, slippage (vol- & size-scaled), market impact, financing/borrow, fx
```
- Pessimistic defaults from config (`commission_bps: 5`, `spread_model`, `slippage_model:
  vol_size_scaled`, `financing: true`). Returns a typed `CostBreakdown` (per-component) and a
  total. **Same instance used by backtest, walk-forward and paper.**

### 3.4 Validation (`validation/`)
- `walkforward.py`: `walk_forward(strategy, data, cost_model, params, *, train, test, step) ->
  WFResult`. Fit/select on train window, evaluate net-of-cost on the next unseen test window,
  roll forward. The reported performance is the **stitched OOS test segments**, never full-history.
- `cpcv.py`: purged + embargoed combinatorial CV (López de Prado). `purge` removes
  train samples overlapping the test horizon; `embargo` drops a gap after each test fold. No
  information may leak across the split.
- `deflated_sharpe.py`: implement DSR yourself (formula is public/short). Inputs: observed
  Sharpe, number of trials (from trial log), skew, kurtosis, sample length. Also
  `min_track_record_length(sharpe_target, ...)`. **Score with DSR, never raw Sharpe.**
- `trial_log.py`: append *every* config evaluated to DuckDB `trials(run_id, strategy, params,
  metric, sharpe, dsr, ts)`. The trial count feeds the deflation — this is the multiple-testing
  defence.
- `metrics.py`: net-of-cost Sharpe, max drawdown, hit rate, n_trades, turnover. All from the
  stitched OOS path.

### 3.5 Execution (`execution/`)
- `venue.py`: abstract `ExecutionVenue` — `place_order`, `cancel`, `positions`, `fills`,
  `account`. Strategies/validation/risk sit above it and never know which venue is behind it.
- `paper.py` `PaperVenue`: M1 default = **internal sim** filling intended orders against the
  next real bar's price + `CostModel`. Also wire `brokers/binance_testnet.py` as a second
  `PaperVenue` impl (real broker fill engine) — proves the interface; either can satisfy the gate.
- Idempotent submission: a client order id makes a retry a no-op (full OMS is M7; M1 needs the
  idempotency primitive only).

### 3.6 Reconciliation (`reconciliation/recon.py`)
- **Ledger recon:** internal positions/cash/P&L vs venue `account()`/`positions()`. Any
  mismatch is flagged with an explanation. (With internal sim they agree by construction — keep
  the check anyway; it is real against testnet.)
- **Cost recon:** modelled slippage vs realised paper fill vs where the market traded. The gap is
  logged as the cost-model truth signal (`slippage_realised_vs_modelled` metric).
- **Overfit detector (seed):** compare paper-forward P&L to the backtest expectation; log the
  tracking ratio. Tracking → real; falling off a cliff → overfit.

### 3.7 Signal output (`signals/output.py`)
```python
Signal = {
  instrument, direction, size,            # risk-scaled; experimental strategies sized 0 / display-only
  horizon, strategy, thesis,
  track_record: { out_of_sample_sharpe_deflated, hit_rate, max_dd, n_trades, since },
  confidence, risk_bounds, costs_assumed, generated_at
}
```
A strategy not yet through paper-forward is labelled **experimental** and sized at **zero /
display-only**.

### 3.8 Orchestration (`scheduler/run_m1.py`)
One command runs the whole loop: ingest (or read cache) → features → walk-forward + CPCV +
DSR (logging every trial) → paper execution over the OOS window → ledger + cost recon →
emit signal with provenance. Idempotent and self-recovering; emits heartbeats; writes all
metrics to the DuckDB sink.

---

## 4. config.yaml (M1 subset — extend later)
Build from spec Part 13A. Minimum keys M1 reads:
```yaml
universe: { start_with: crypto, instruments: ["BTC/USDT"], bar: 1d }
data: { store: duckdb_parquet, point_in_time: true, survivorship_safe: true }
costs: { commission_bps: 5, spread_model: book_or_proxy, slippage_model: vol_size_scaled, financing: true }
validation:
  scheme: walk_forward
  cv: cpcv
  metric: deflated_sharpe        # NOT raw sharpe
  trial_log: true
  holdout: locked_final_slice    # carved off; looked at once, at the very end
  train_bars: 365
  test_bars: 90
  step_bars: 90
  embargo_bars: 5
paper: { venue: internal_sim, brokers: [binance_testnet], reconcile: { ledger: true, costs: true, schedule: daily } }
risk: { sizing: vol_target, caps: { leverage: 2, per_instrument: 0.1, portfolio_dd_killswitch: 0.15 } }
llm: { policy: use_where_it_earns_it, used_in: [ingestion, research], spend_budget: { daily_cap_usd: 2, alarm: true } }
obs: { logging: structured_json }
```
**Locked holdout:** carve the final slice now and gate it behind a flag that the harness refuses
to read except in a final, explicit `--final-eval` run. Tuning on it is a P0 violation.

---

## 5. Build order within M1
1. `store.py` + `ccxt_crypto.py` ingestion → BTC/USDT daily bars cached locally (data contract §3.1).
2. `cost_model.py` (single source of truth) + unit tests.
3. `ts_momentum.py` against `Strategy` interface; `features/numeric.py` momentum + vol features (no lookahead).
4. `metrics.py`, `trial_log.py`, then `walkforward.py`, `cpcv.py`, `deflated_sharpe.py`.
5. `venue.py` + `paper.py` (internal sim) + `binance_testnet.py`.
6. `recon.py` (ledger + cost + overfit seed).
7. `signals/output.py`.
8. `scheduler/run_m1.py` wiring it end to end; all through the obs sink.

---

## 6. Acceptance gate — M1 is done when ALL are true
1. **End-to-end run** (`uv run run`) completes: ingest → walk-forward → paper → recon → signal,
   writing JSON logs + metrics + heartbeats.
2. **OOS-only reporting:** the momentum strategy's reported Sharpe is the **stitched
   walk-forward OOS** number, **deflated** by the trial count from the trial log. The full-history
   in-sample number is never reported as the result.
3. **Trial log populated:** every param config evaluated in the sweep is a row in `trials`; the
   DSR uses that count.
4. **Reconciliation matches:** internal ledger and the paper venue account agree (sim: exact;
   testnet: within explained tolerance). Cost recon logs `slippage_realised_vs_modelled`.
5. **Overfit detector green-or-honest:** paper-forward vs backtest tracking ratio is logged; if
   the strategy has no edge, the run **says so** (DSR not significant) rather than tuning it away.
6. **Determinism:** two identical backtest runs produce the **same result hash** (T-DET).
7. **Import boundary clean:** no numeric-core module imports an LLM/agent client (T-BND).
8. **Signal provenance:** the emitted `Signal` carries thesis + deflated OOS track record +
   costs_assumed; an unpromoted strategy is labelled `experimental` and sized 0.

Report this evidence (the actual numbers + the two passing guard tests) before requesting M2.

---

## 7. Required tests (`tests/`)
- **T-DET** (determinism): run the same backtest twice; assert identical result hash. Blocks the
  determinism-erosion risk.
- **T-BND** (import boundary): walk numeric-core modules' imports; assert none transitively
  import the LLM/agent client. Blocks rule #1 erosion.
- **T-LOOK** (no lookahead): construct a fixture where a future bar would change a past
  feature; assert the feature at `as_of=t` is unchanged when future rows are appended.
- **T-COST** (single source): assert backtest, walk-forward and paper all call the *same*
  `CostModel` instance / config; a cost computed in two surfaces matches to the cent.
- **T-DSR** (deflation correctness): known-input unit test for the DSR formula and
  min-track-record-length against a hand-computed value.
- **T-PURGE** (CPCV): assert no train sample overlaps a test fold's horizon and the embargo gap
  is enforced.
- **T-RECON** (ledger): after a sequence of paper fills, internal ledger equals venue account.

---

## 8. Out of scope for M1 (do not build yet)
Robustness/regime/bootstrap (M2), strategy library + LLM features (M3), portfolio combine +
news loop + calendar overlay (M4), self-learning lifecycle (M5), more asset classes (M6), live
execution / pre-trade gate / OMS / kill-switch / capital ramp (M7). Stub their package dirs so
imports resolve, but write no logic.

---

## 9. Definition of done (one line)
*"The harness runs one momentum strategy on BTC/USDT end to end, reports a deflated
out-of-sample Sharpe with a populated trial log, the paper ledger reconciles, the cost gap is
measured, the result hash is reproducible, and the emitted signal carries its own honest track
record — and if there's no edge, it says so."*
