# Verification & Traceability Matrix

> **Purpose.** Every discrete requirement in `signal-engine-spec.pdf` (Parts 0–17) is
> enumerated here with an **executable proof** and the **milestone** that delivers it. This is
> the master acceptance artifact. A feature is **DONE only when its proof passes** — "it
> compiles" / "it runs" is not proof (see house rule: *No PR without proof*).
>
> **Proof types:**
> - `T-*` — an automated test in `tests/` (assertion-backed).
> - `EVID` — a logged/persisted artifact a reviewer can inspect (JSON log line, DuckDB row,
>   metric series, recon report) named explicitly.
> - `STRUCT` — a structural/static check (file exists, import-boundary scan, schema match).
> - `PROC` — a process/build-time guarantee, asserted by a check-in-CI where possible.
>
> **Status:** `DONE` (proof green) · `M0/M1/.../M7` (target milestone) · each row owns its proof.
> The implementing agent updates Status as proofs go green and **must not** mark a row DONE
> without naming the passing proof.

Legend for milestone: M0 scaffold · M1 vertical slice · M2 validation depth · M3 library+LLM ·
M4 portfolio+info loop · M5 self-learning · M6 basket expand · M7 live execution.

---

## Part 0 — Purpose & the one principle
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F0.1 | Every reported number is out-of-sample; raw in-sample is never reported as the result | `T-OOS-ONLY`: assert the strategy's reported Sharpe equals the stitched walk-forward OOS value, not the full-history value | M1 |
| F0.2 | Validation harness exists before strategies are trusted (harness-first) | STRUCT: `validation/` modules exist and the strategy result path routes through `walk_forward` (asserted in `T-OOS-ONLY`) | M1 |
| F0.3 | A "no edge" verdict is a valid, recorded output | `T-NOEDGE`: feed a known-noise series; assert DSR-not-significant verdict is emitted and persisted, not suppressed | M1 |

## Part 1 — Operating principles
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F1.1 | Every component except optional LLM tokens runs at zero cost | STRUCT: dependency audit — all data/store/exec libs are free-tier/open-source (documented in `docs/COST_AUDIT.md`) | M1 |
| F1.2 | Data fetched once, cached locally; backtests read the local store, never the network | `T-OFFLINE`: run a backtest with network disabled (monkeypatched ccxt); assert it completes from the local store | M1 |
| F1.3 | Numeric/validation work that must be reproducible stays plain code | covered by F7.6 (determinism boundary) | M1 |
| F1.4 | One cost model used identically in backtest, forward-test, paper | `T-COST` (single-source equality across surfaces) | M1 |
| F1.5 | Deterministic core — a backtest re-run gives identical results | `T-DET` (byte-identical result hash) | M1 |
| F1.6 | Honest measurement: pessimistic costs, locked holdouts, trial-count penalties | composite: F5.4 + F6.1 + F6.4 proofs all green | M1 |

## Part 2 — Architecture (each block exists and is wired in the right order)
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F2.1 | Pipeline wired: data→store→features→strategy→harness→paper→reconciliation→risk→signal, with self-learning feeding back | `T-E2E`: one `run_m1` invocation traverses every stage and emits a signal; stage transitions are logged (EVID: ordered JSON events) | M1 |

## Part 3 — Data layer
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F3.1 | Free source adapters (prices/fundamentals/macro/news) | M1: CCXT crypto adapter proven by `T-INGEST`; remaining adapters (yfinance/Stooq/AV/EDGAR/SimFin/FMP/FRED/GDELT/Finnhub/RSS) each get a `T-INGEST-<src>` as added | M1→M6 |
| F3.2 | Store once to DuckDB+Parquet; network is an ingestion job, not part of backtests | `T-OFFLINE` (F1.2) + STRUCT: backtest modules don't import ccxt | M1 |
| F3.3 | Point-in-time: fundamentals aligned to filing/release ts, news to publish time | `T-PIT`: a fundamental row is only visible for `as_of >= filing_ts`; pre-filing reads exclude it | M3 (crypto M1 has no fundamentals; primitive proven via `as_of` filter `T-LOOK`) |
| F3.4 | No survivorship bias — delisted/renamed instruments included in historical universes | `T-SURV`: a delisted symbol present in the historical universe query for its active window | M6 (equities); crypto M1 documents N/A |
| F3.5 | No lookahead — a feature at t uses only data available at t | `T-LOOK`: appending future bars does not change the feature value at `as_of=t` | M1 |
| F3.6 | Data contract per bar/event: symbol, timestamp_utc, OHLCV, source, as_of; typed fundamental/news tables keyed by as_of | `T-SCHEMA`: stored OHLCV columns match the contract exactly; fundamental/news table schemas asserted as added | M1 (bars) / M3 (fund+news) |

## Part 4 — Strategy layer
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F4.1 | Uniform Strategy interface: meta, features(data,as_of) deterministic, target_position→[-1,1] | `T-IFACE`: `ts_momentum` satisfies the protocol; `target_position` output is clamped to [-1,1] (property test over random features) | M1 |
| F4.2 | Every strategy carries a non-empty economic thesis, written before testing | `T-THESIS`: constructing a strategy with empty `meta.thesis` raises | M1 |
| F4.3 | Library populated across families: technical, fundamental, event/news (~50) | `T-LIBRARY`: count + family-tag coverage assertion (≥ target per family) | M3 |

## Part 5 — Cost model (single source of truth)
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F5.1 | One CostModel object, imported everywhere | `T-COST` (same instance/config in backtest, WF, paper) | M1 |
| F5.2 | Components: commission/fees, spread, slippage (size+vol scaled), market impact, financing/borrow, FX | `T-COST-COMPONENTS`: `CostBreakdown` exposes each component; slippage scales with size and volatility (monotonicity assertions) | M1 (commission/spread/slippage/financing) / M6 (FX) |
| F5.3 | Every P&L net of cost; gross never shown alone | `T-NETCOST`: signal/track-record fields are net-of-cost; no public API returns gross-only | M1 |
| F5.4 | Pessimistic defaults; calibrated DOWN only by reconciliation, never UP by hope | `T-CALIB-MONOTONE`: calibration feedback can only lower modelled cost vs the realised gap, never raise it speculatively | M1 (assert direction) / M5 (loop) |
| F5.5 | A strategy must clear costs with margin; marginal-after-cost edges = no edge | `T-MARGIN`: a strategy whose net edge is within the cost-margin band is gated as "no edge" | M2 |

## Part 6 — Validation harness (the spine)
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F6.1 | Locked holdout — carved off, read once at the very end, never tuned on | `T-HOLDOUT`: the harness refuses to read the holdout slice unless `--final-eval` is set | M1 |
| F6.2 | Walk-forward; reported perf = stitched OOS test segments | `T-OOS-ONLY` (F0.1) + `T-WF`: train/test windows roll forward with no overlap | M1 |
| F6.3 | Purged & embargoed CV (CPCV) | `T-PURGE`: no train sample overlaps a test fold's horizon; embargo gap enforced | M1 |
| F6.4 | Trial log of every config evaluated; score with Deflated Sharpe | `T-TRIALLOG`: every swept config is a row in `trials`; `T-DSR`: DSR uses that count and matches a hand-computed value | M1 |
| F6.5 | Minimum track-record length | `T-MINTRL`: hand-computed min-TRL for a target Sharpe matches the implementation | M1 |
| F6.6 | Reality-check / SPA test for data-snooping | `T-SPA`: White's reality-check / Hansen SPA p-value matches a reference on a known dataset | M2 |
| F6.7 | Robustness: parameter plateau, sub-periods, regimes (bull/bear/high-vol/low-vol) | `T-PLATEAU` (edge sits on a broad plateau, not a peak) + `T-REGIME` (per-regime survival computed) | M2 |
| F6.8 | Bootstrap / Monte-Carlo the trade sequence → distribution of returns & drawdowns | `T-BOOTSTRAP`: resampled trade sequences yield a return/DD distribution, not a single path | M2 |
| F6.9 | Promotion gate: positive net WF + significant DSR + robust plateau + survives regimes; fail any → no advance | `T-GATE`: a strategy failing any single criterion is not promoted (one parametrized test per criterion) | M2 |

## Part 7 — Agents & LLM usage
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F7.1 | Build-time agents (Claude/Gemini/DeepSeek) used to build, not embedded at runtime | PROC: documented in `PLAN.md`; no runtime dependency on build agents (covered by F7.6) | N/A-doc |
| F7.2 | Run-time LLM uses: news→features, hypothesis-gen, research/anomaly triage | `T-LLM-FEATURES`: news→feature parser produces the typed schema (mocked LLM) and writes cache | M3 |
| F7.3 | Cost-aware ladder: lexicon/FinBERT → cheap cloud → strong model | `T-LADDER`: low-impact items resolved by cheap tier; only high-impact escalate (routing assertion) | M3 |
| F7.4 | Cache every LLM output — never pay twice | `T-LLM-CACHE`: a repeated identical item is served from cache; no second LLM call (call-count assertion) | M3 |
| F7.5 | Token spend tracked as a first-class metric with budget alarm | `T-SPEND`: spend recorded to metrics; exceeding `daily_cap_usd` fires an alert (EVID: budget alert line) | M3 |
| F7.6 | **Determinism boundary** — numeric core never calls an LLM live; backtest re-run identical | `T-BND` (import-boundary scan, **DONE**) + `T-DET` | M0/M1 |

## Part 8 — Paper money + reconciliation
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F8.1 | Engine emits intended orders; paper layer fills vs real prices + cost model | `T-PAPER-FILL`: an intended order fills at the next real bar price plus modelled cost | M1 |
| F8.2 | Route to a broker paper account where possible (Alpaca/Binance testnet/OANDA) | `T-TESTNET` (gated, live): binance_testnet PaperVenue places + reports an order; skipped without creds | M1 (interface) |
| F8.3 | Ledger reconciliation: internal vs broker; mismatch flagged + explained | `T-RECON` (internal ledger == venue account); EVID: recon report with explained deltas | M1 |
| F8.4 | Cost reconciliation: modelled vs realised vs market | `T-RECON-COST`: recon computes and logs `slippage_realised_vs_modelled` | M1 |
| F8.5 | Calibration feedback updates the cost model | `T-CALIB`: realised-vs-modelled gap updates cost params (direction-checked by F5.4) | M5 (M1 logs the gap) |
| F8.6 | Overfit detector: paper-forward P&L vs backtest expectation | `T-OVERFIT`: tracking ratio computed; a divergence beyond tolerance raises the overfit flag | M1 (seed) / M5 |

## Part 9 — Risk & portfolio
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F9.1 | Volatility-targeted sizing (no full-Kelly) | `T-VOLTARGET`: position scales inversely with realised vol to the risk target | M4 (M1 sizes the single signal) |
| F9.2 | Guardrails: per-strategy & portfolio DD kill-switches, leverage caps, per-instrument & per-sector caps, max gross/net | `T-CAPS`: each cap rejects/clamps an offending position (one assertion per cap) | M4 |
| F9.3 | Portfolio construction by correlation (weakly-correlated basket beats one strong edge) | `T-CORR-COMBINE`: combiner weights by correlation, not solo Sharpe (assert on a constructed correlation matrix) | M4 |
| F9.4 | Detect & de-duplicate strategies that are secretly the same bet | `T-DEDUP`: two highly-correlated strategies are flagged and exposure de-duplicated | M4 |

## Part 10 — Self-learning
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F10.1 | Safe-to-learn loops: cost/slippage calib, vol/regime, sizing, hypothesis-meta | `T-SAFE-LEARN`: each safe loop updates only observable-reality params (no price-prediction params touched) | M5 |
| F10.2 | Gated-hard: prediction-param changes proposed on training only, promoted only on forward unseen paper | `T-GATED-LEARN`: a prediction-param change is rejected unless it survives forward paper | M5 |
| F10.3 | Lifecycle: candidate→backtest_validated→paper_forward→live_signal→retired | `T-LIFECYCLE`: state machine permits only the legal transitions | M5 |
| F10.4 | Optimiser objective is always leakage-free deflated metric, never raw backtest P&L | `T-OBJECTIVE`: optimiser rejects a raw-P&L objective; only DSR-family metrics accepted | M5 |
| F10.5 | Agent walled off from locked holdout; search space + trial count capped and logged | `T-LEARN-WALL`: the learning loop cannot read the holdout; trial budget enforced + logged | M5 |
| F10.6 | Live-forward record is the final arbiter | `T-ARBITER`: promotion to live_signal requires a passing forward record | M5 |

## Part 11 — Signal output
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F11.1 | Signal ships full provenance (instrument, direction, size, horizon, strategy, thesis, track_record{deflated OOS sharpe, hit_rate, max_dd, n_trades, since}, confidence, risk_bounds, costs_assumed, generated_at) | `T-SIGNAL-SCHEMA`: emitted Signal validates against the full schema | M1 |
| F11.2 | Signals inherit portfolio guardrails | `T-SIGNAL-GUARDRAIL`: emitted size respects caps (links F9.2) | M4 |
| F11.3 | A strategy not through paper-forward → labelled experimental, sized 0 / display-only | `T-EXPERIMENTAL`: an unpromoted strategy emits `experimental` with size 0 | M1 |

## Part 12 — Repo layout
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F12.1 | Repo matches the spec's module layout | `T-LAYOUT`: every path in spec Part 12 exists (file or stubbed package) | M0 (subset) → M7 (full) |

## Part 13 — Reference / config
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F13.1 | config.yaml is the single source of operating params, typed-loaded | `T-CONFIG` (loads + validates; **DONE**) | M0 |
| F13.2 | LLM prompt templates (news_to_features.md, hypothesis_gen.md) used only in ingestion; outputs cached | STRUCT: templates exist under `features/llm/`; used only by ingestion (import-boundary covers core) | M3 |

## Part 14 — Build order & acceptance
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F14.1 | Observability scaffolded on day 0 | EVID: M0 smoke run writes JSON log + metric + heartbeat (**DONE**) | M0 |
| F14.2 | Build order honored (harness before scaling) | PROC: milestone gates enforced in this matrix; M1 green before M2 starts | M1 |
| F14.3 | Acceptance honesty checks: OOS-only, recon matches, paper tracks backtest, live only after forward, "no edge" recorded | composite: F0.1 + F8.3 + F8.6 + F10.6 + F0.3 all green | M1→M5 |
| F14.4 | First-milestone loop proven sound before adding a second strategy | gate: full M1 acceptance (HANDOVER_M1 §6) green | M1 |

## Part 15 — Live information loop
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F15.1 | Three loops never conflated (Positions fast/deterministic · Exposure continuous rules-based · Strategy logic slow/gated/offline) | `T-LOOP-SEP`: news input recomputes positions of an already-validated strategy but cannot mutate its params at runtime | M4 |
| F15.2 | News never retunes a strategy live | covered by F15.1 + F7.6 | M4 |
| F15.3 | Slow fundamentals feed factor strategies, point-in-time | `T-FUND-FACTOR` + F3.3 | M3 |
| F15.4 | Economic-calendar feed drives event strategies + tells overlay to de-risk into events | `T-CALENDAR`: a scheduled event cuts overlay exposure ahead of the print | M4 |
| F15.5 | News polling pipeline with cadence, dedup, novelty detection | `T-NEWS-STREAM`: a repeated story is deduped; only novel items pass | M4 |
| F15.6 | Cheap NLP on the firehose; escalate LLM only for high-impact | covered by F7.3 | M4 |
| F15.7 | News strategies target minutes-to-days edges, not HFT | `T-HORIZON`: event-strategy horizons are ≥ minutes (config-asserted) | M4 |
| F15.8 | Portfolio aggregation: weight by OOS track record + correlation, vol-target, caps, kill-switches | composite: F9.1 + F9.3 + F9.2 | M4 |
| F15.9 | Rebalance scheduled + triggered, turnover/cost-gated | `T-REBAL`: a rebalance below the cost-benefit threshold is skipped | M4 |
| F15.10 | Regime overlay scales total risk with vol + calendar (scales exposure, not strategy logic) | `T-OVERLAY`: high-vol/event → gross exposure scaled down; strategy params untouched | M4 |

## Part 16 — Live execution path
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F16.1 | Abstract ExecutionVenue (place_order, cancel, positions, fills, account); everything above is venue-agnostic | `T-VENUE-IFACE`: PaperVenue + a stub LiveVenue satisfy the same interface; callers don't branch on venue type | M1 (paper) / M7 (live) |
| F16.2 | Paper↔live switch is endpoint+key, not a rewrite | `T-VENUE-SWITCH`: switching venue impl requires no change above the interface (constructed test) | M7 |
| F16.3 | Ledger + reconciliation sit above the venue, work identically live | reuse `T-RECON` against both venue impls | M1/M7 |
| F16.4 | Pre-trade risk gate always on (size/leverage/exposure caps, DD kill-switch, fat-finger) | `T-PRETRADE`: each gate rejects an offending order; gate is on every path | M7 (battle-tested on paper) |
| F16.5 | OMS: partial fills, rejections, retries, reconnects, idempotent submission | `T-OMS-IDEMPOTENT`: a resubmitted client-order-id never doubles an order; partial-fill state tracked | M1 (idempotency primitive) / M7 (full) |
| F16.6 | Reconciliation as a halt condition (stop + alert on discrepancy) | `T-RECON-HALT`: an injected discrepancy halts trading and fires an alert | M7 |
| F16.7 | Kill-switch: manual + automatic flatten-all-and-halt + alerting | `T-KILLSWITCH`: trigger flattens all positions and halts; alert emitted | M7 |
| F16.8 | Secrets never in repo; API keys scoped trading-only, no withdrawal | STRUCT: `.gitignore` excludes secrets (**DONE**); PROC: key-scope checklist in `docs/GOLIVE.md` | M0 / M7 |
| F16.9 | Capital ramp: paper-forward → tiny real → scaled within caps | `T-RAMP`: promotion to each ramp stage requires the prior stage's forward evidence | M7 |

## Part 17 — Observability & operations
| ID | Requirement | Proof | Milestone |
|----|-------------|-------|-----------|
| F17.1 | Structured JSON logging of every decision/signal/order/fill/recon/error with context | `T-LOG-JSON`: emitted lines parse as JSON and carry run_id/strategy/instrument/ts (M0 smoke is EVID) | M0/M1 |
| F17.2 | Metrics: P&L, deflated Sharpe, DD, turnover, realised-vs-modelled slippage, live-vs-backtest, data freshness, LLM spend, uptime | `T-METRICS`: each metric name is written to the sink during an M1 run (extended per milestone) | M1→ |
| F17.3 | Dashboards: portfolio state, lifecycle, recon status, live-vs-expectation | EVID: a dashboard query/screenshot per panel (DuckDB-backed is fine) | M4 |
| F17.4 | Alerting on errors, breaches, disconnects, data gaps, recon mismatches, budget | `T-ALERTS`: each trigger condition produces an alert line (one assertion per trigger) | M1→M7 |
| F17.5 | Health & heartbeats; missing heartbeat alerts | `T-HEARTBEAT`: a job emits a heartbeat (M0 EVID); a missing heartbeat raises an alert | M0 / M4 |
| F17.6 | Idempotent, self-recovering jobs; graceful degradation; supervisor restart | `T-IDEMPOTENT-JOB`: re-running ingest doesn't duplicate rows; a failed data source downgrades, doesn't crash | M1 (ingest) / M7 (supervised) |
| F17.7 | Cost observability: token spend first-class metric + daily budget alarm | covered by F7.5 | M3 |

---

## How the agent uses this matrix
1. For the **current milestone**, every row tagged with that milestone must reach DONE with its
   named proof passing before the milestone is accepted.
2. Add the proof (test or named evidence artifact) **in the same change** as the feature — never
   merge a feature whose proof doesn't exist yet.
3. When a proof goes green, set Status to DONE and cite the test id / evidence path.
4. Rows for later milestones stay as targets; do not build ahead of the current milestone.
5. The final program-level acceptance = **every row DONE**. That is the operational meaning of
   "prove and verify every feature in the spec."
