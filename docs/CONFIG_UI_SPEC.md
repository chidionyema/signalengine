# UI-Driven Configuration & Engine Control — Spec

> Persisted specification. Source of truth for all phases.

---

## Architecture: shared-file IPC

Three files become the contract between dashboard (writer) and daemon (reader):

| File | Author | Purpose |
|---|---|---|
| `config.yaml` | human | Base config, keeps comments — never machine-written |
| `config.overrides.yaml` | UI | Machine-written overrides, deep-merged over base |
| `data_store/daemon_control.json` | both | Command (UI→daemon) + ack/state (daemon→UI) |

All writes are atomic (temp file + `os.replace`). All persisted config is validated through `Settings(**merged)` before the file is written.

---

## Apply-scope taxonomy

| Badge | Meaning | Mechanism | Example knobs |
|---|---|---|---|
| 🟢 Live | Dashboard-only | session/fragment | refresh cadence |
| 🟡 Next cycle | Daemon picks up automatically | mtime reload each cycle | risk caps, feed intervals, LLM budget/model, exec timeouts |
| 🟠 Restart | Needs re-warmup | control-file restart → `runner.warmup()` | universe, train/test window, execution.mode, costs |
| 🔴 Migrate | Needs data isolation + refit | timeframe partition + refit + restart | `live_feed.timeframe` |

---

## Phase 1 — Config plumbing

- `config.overrides.yaml` machine-written by UI, deep-merged over base.
- `deep_merge(base, over)`: recursive dict merge, scalars/lists from `over` win.
- `load_settings()`: load base YAML → deep-merge overrides if exists → `Settings(**merged)`.
- `write_override(updates: dict) -> Settings`: deep-merge → `Settings(**merged)` to validate (raises on bad, does NOT persist) → atomic-write overrides → clear mtime cache → return `Settings`.
- `clear_override(dotted_keys: list[str])`: remove keys from overrides.
- Replace `@lru_cache` on `get_settings()` with an mtime+size-keyed cache: stat both files; reload only when `(mtime, size)` of either changes.
- `reload_settings()`: force-clear in-process cache after a write.
- `DaemonConfig(tick_interval_sec: int = 60)` added to `Settings`; `daemon.py` reads `settings.daemon.tick_interval_sec`.
- `LiveFeedIngestor` recreates when `live_feed` config mtime changes.

---

## Phase 2a — Fragment-scoped refresh

- Remove `streamlit_autorefresh` from `pyproject.toml` and all dashboard imports/calls.
- Wrap only the live-data region (account scoreboard + Current Book + live price tiles) in `st.fragment(run_every=...)`.
- Move `live_spot_prices()`, `compute_positions()`, `venue_cash()` inside the fragment so each tick re-reads fresh state.
- Static content (worldview, attribution, headers) stays outside the fragment.
- `run_every` tied to `refresh_s` slider; when live toggle is off → renders once.

---

## Phase 2b — ⚙️ Control & Config tab

Add tab5 (`⚙️ Control & Config`) with:

**Engine Control panel** (top):
- Daemon status (heartbeat + control-file state)
- Pause/Resume toggle, Restart button, Reset-to-$10k button (typed confirm)
- Last command ack display

**Grouped config editors** — one `st.expander` per category, each its own `st.form`:
- Display: auto-refresh + cadence
- Live Feed: enabled, timeframe (🔴), lookback_bars, max_history_bars, min_fetch_interval_sec, backoff, breaker
- Risk: caps.leverage, per_instrument, portfolio_dd_killswitch, max_positions, stop_loss_pct, vol_target, sizing
- Execution: mode (🟠), order_timeout_sec, retry_max, pre_trade_checks
- LLM/Worldview: model, staleness_hours, spend_budget.daily_cap_usd, cache, policy
- Universe (🟠): instruments/equities/forex/commodities as line-delimited text
- Validation (🟠): train_bars, test_bars, step_bars, embargo_bars
- Daemon: tick_interval_sec
- Promotion: min_live_days, min_rolling_sharpe, max_drawdown, drift_limit, dry_run

Each knob shows its apply-scope badge, current effective vs base value, and per-group "Reset to default".

On submit: `write_override({...})`; `ValidationError` → `st.error()`; 🟠/🔴 change → persistent restart banner.

---

## Phase 3 — Engine control (control file)

`s signal_engine/control.py`:
```
{
  "command": {"action": "none|pause|resume|restart|reset", "id": "<uuid>", "requested_at": "..."},
  "ack":     {"id": "...", "action": "...", "status": "applied|failed", "at": "...", "error": ""},
  "state":   {"paused": false, "last_warmup_at": "...", "last_applied_id": "...", "equity": 0.0, "running": true}
}
```
Helpers: `read_control()`, `write_command(action)`, `write_ack(...)`, `write_state(...)`.

**Daemon integration** (`daemon.py`): at top of each `run_cycle`, read control; if command.id != state.last_applied_id, dispatch:
- `pause` → `state.paused=True`; ticks still ingest + mark + record equity, no orders.
- `resume` → `paused=False`.
- `restart` → re-run `runner.warmup()` (re-reads fresh config).
- `reset` → `reset_portfolio()` then re-warmup.
- Write ack + refresh state each cycle.

**`signal_engine/ops/reset.py`** → `reset_portfolio()`: back up data_store state, delete venue_state.json, clear oms_ledger + obs equity.

CLI: `signal-engine reset` wraps `reset_portfolio()`.

---

## Phase 4 — Timeframe-partitioned OHLCV store

**4a. Add timeframe as partition dimension:**
- Write: `ohlcv/asset_class={ac}/symbol={sym}/timeframe={tf}/data.parquet`
- Read: `read_ohlcv`/`read_ohlcv_many` take a `timeframe` arg defaulting to `get_settings().live_feed.timeframe`
- Migration: `migrate_ohlcv_partitions()` + `signal-engine migrate-store`

**4b. Switch flow:**
- Selectbox change → `write_override({"live_feed":{"timeframe":tf}})`
- Control restart with refit → `fit_universe(tf)` → `warmup()` reading new-tf partition

---

## Edge cases

- Validate-before-persist, atomic writes for every shared file.
- mtime cache keyed on `(mtime, size)` of base + overrides.
- Missing/corrupt control file → treat as none, never crash.
- `execution.mode=live` → 🟠 + hard warning + typed confirm.
- `.gitignore`: add `config.overrides.yaml` and `data_store/daemon_control.json`.
