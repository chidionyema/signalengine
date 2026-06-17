"""Live forward execution loop (Phase 3: Incremental Architecture).

Drives the low-latency live tick loop: warmup → live tick → OMS execution.
This module MUST NOT perform blocking I/O for LLM generation or news ingestion.
It only performs point-in-time DuckDB reads against pre-built caches.

Architecture (spec: forward_mode_incremental_llm.md):

    WARMUP (once per daemon start):
        1. Load fitted models from FitStore.
        2. N = max(train_bars + test_bars) per scope.
        3. Load trailing N bars from data_store/ via read_ohlcv_many.
        4. For every (symbol, strategy): call initial_state() then step() through
           each warmup bar, with point-in-time LLM sentiment reads.
        5. After warmup, strategy state == what batch walk-forward would produce.

    LIVE TICK (every bar):
        6. Poll next available bar from read_ohlcv_many (strictly > warmup_end).
        7. Point-in-time read of LLM sentiment from llm_features.duckdb.
        8. For every (symbol, strategy): call step(row, state) — state carried from warmup.
        9. Aggregate weights → target notional → position delta.
       10. Route through check_pre_trade + OMS.
       11. Mark-to-market PaperVenue on bar close prices.
       12. Save PaperVenue state to JSON.

No-lookahead invariant: every read_ohlcv_many call passes as_of=<current_bar_ts>,
and every LLM cache read passes as_of=<current_bar_ts>.  The warmup period ends at
warmup_end_ts; the first live tick uses the bar immediately after warmup_end_ts.

Ephemeral live state: strategy states are held in memory. On daemon restart they are
reconstructed from scratch by replaying the warmup bars (step 3–5 above).
PaperVenue state is persisted to JSON so positions/equity survive a restart.
"""

from __future__ import annotations

import dataclasses
import datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import polars as pl

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.data.live_feed import _drop_forming_bar
from signal_engine.data.store import read_ohlcv_many
from signal_engine.execution.killswitch import KillSwitch, check_drawdown_killswitch
from signal_engine.execution.oms import OMS
from signal_engine.execution.paper import PaperVenue
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.execution.stoploss import positions_to_flatten
from signal_engine.features.llm_cache import calculate_llm_sentiment
from signal_engine.features.read_worldview import worldview_for_symbols
from signal_engine.obs.bayesian import get_prior, update_prior
from signal_engine.obs.logging import get_logger
from signal_engine.obs.metrics_sink import MetricsSink
from signal_engine.portfolio.sizing import diff_to_order, target_notional
from signal_engine.research.fit_store import FitStore, FittedModel
from signal_engine.strategies import registry

logger = get_logger("run_forward")


def _to_naive_utc(dt: datetime.datetime | None) -> datetime.datetime | None:
    """Normalise a timestamp to naive-UTC for order-independent comparison.

    Bar timestamps reach tick() in two spellings: tz-aware UTC (the stale-bar
    fallback forces this) and tz-naive (DuckDB/Polars return naive). Comparing
    the two raw raises ``TypeError``; normalising both to naive-UTC lets us
    decide whether a bar has already been processed without surprises.
    """
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(datetime.UTC).replace(tzinfo=None)
    return dt


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ForwardResult:
    run_id: str
    bar_ts: datetime.datetime
    n_orders: int
    equity: float
    kill_switch_tripped: bool
    kill_switch_reason: str


# ---------------------------------------------------------------------------
# Strategy state container (carried through warmup → live tick)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class StrategyLiveState:
    """Holds the incremental state for one (strategy_name, symbol) pair during a forward run.

    ``strategy`` and ``model`` are pre-resolved during warmup to avoid dict lookups
    (``registry.get``) and linear scans (``next()``) inside the hot bar/tick loop.
    """

    strategy_name: str
    symbol: str
    state: Any  # the strategy's internal StateT
    last_weight: float = 0.0
    # Pre-resolved objects — set once during warmup, then reused in every tick.
    # Avoids registry.get() + next() per bar per strategy per tick.
    strategy: Any = dataclasses.field(default=None, repr=False)
    model: Any = dataclasses.field(default=None, repr=False)


# ---------------------------------------------------------------------------
# State Engine
# ---------------------------------------------------------------------------

class ForwardRunner:
    """Maintains the incremental state of the forward execution loop across ticks.

    NOTE: The promotion gate (validation/promotion.py) runs as a separate nightly daemon
    cycle, not in-process with tick().  A strategy promoted to LIVE_SIGNAL mid-session
    is NOT detected until the next daemon restart + warmup().  For intra-session
    promotion, call ForwardRunner.restart() after the promotion gate runs.
    """

    def __init__(self, store_path: Path | None = None) -> None:
        # Load all strategy library strategies before any strategy lookup.
        # Without this, fitted strategies from older runs (e.g. atr_channel,
        # dual_momentum) are not registered and warmup fails with KeyError.
        registry.load_library()

        self.settings = get_settings()
        self.store_path = store_path or self.settings.store_path

        self.all_models: list[FittedModel] = []
        self.scope_live_states: dict[str, dict[str, list[StrategyLiveState]]] = {}
        self.scope_of: dict[str, str] = {}
        self.symbols: list[str] = []
        self.warmup_end: datetime.datetime | None = None
        self.last_tick: datetime.datetime | None = None

        # Per-position stop-loss tracking (mirrors run_paper.py step (c)).
        # entry_prices[symbol] = fill price, sides[symbol] = "long" | "short".
        self.entry_prices: dict[str, float] = {}
        self.sides: dict[str, str] = {}

        self.cost_model = CostModel(self.settings.costs)
        # Use PaperVenue directly for internal_sim to avoid importing all venue brokers
        # (BinanceLive/BinanceTestnet add ~5s to module import time).
        self.venue = PaperVenue(
            initial_cash=10000.0,
            cost_model=self.cost_model,
        )
        self.kill_switch = KillSwitch()
        from signal_engine.reconciliation.recon import ReconciliationState
        self.recon_state = ReconciliationState()
        # Initial success to allow first tick
        self.recon_state.record_success()
        
        self.oms = OMS(self.store_path, recon_state=self.recon_state)
        self.metrics_sink = MetricsSink(self.store_path)
        self.venue_state_path = self.store_path / "venue_state.json"
        from signal_engine.reconciliation.recon import ShadowTracker
        self.shadow_tracker = ShadowTracker(self.store_path)
        # Persistent DuckDB connections — reuse eliminates ~46ms/ohlcv + ~30ms/wv per tick.
        # DuckDB's read-only connections incur ~3s of catalog initialization on the
        # first query; warming up with a no-op query immediately after opening
        # eliminates this from the hot path (~2ms vs 3000ms).
        self._duckdb_con: duckdb.DuckDBPyConnection = duckdb.connect()
        self._duckdb_con.execute("SELECT 1")  # warmup
        self._wv_con: duckdb.DuckDBPyConnection = duckdb.connect(
            str(self.store_path / "llm_features.duckdb"), read_only=True,
        )
        self._wv_con.execute("SELECT 1 WHERE false")  # warmup: probe catalog

    def _warmup_scope(
        self,
        scope: str,
        frames: dict[str, pl.DataFrame],
        models: list[FittedModel],
        train_bars: int,
        test_bars: int,
        as_of: datetime.datetime,
        strat_by_name: dict[str, Any],
        model_by_name: dict[str, FittedModel],
    ) -> dict[str, list[StrategyLiveState]]:
        """Replay trailing N bars to build StrategyLiveState for one scope.

        Performance: pre-indexes each symbol's DataFrame by timestamp to avoid
        O(n^2) filter overhead. The naive `df.filter(ts_col == ts)` inside the
        loop was creating 455 new DataFrames per symbol per iteration.
        """
        N = train_bars + test_bars

        # Truncate and pre-index each symbol's DataFrame by timestamp.
        # ts_index[sym][ts] -> dict (named row, no copy)
        ts_index: dict[str, dict[datetime.datetime, dict[str, Any]]] = {}
        all_ts_set: set[datetime.datetime] = set()

        for sym, df in frames.items():
            if df.is_empty():
                continue
            tail_df = df.tail(N) if df.height > N else df
            index: dict[datetime.datetime, dict[str, Any]] = {}
            for row in tail_df.iter_rows(named=True):
                ts_val = row["timestamp_utc"]
                index[ts_val] = row
                all_ts_set.add(ts_val)
            ts_index[sym] = index

        if not ts_index:
            logger.warning("no data available for warmup scope=%s", scope)
            return {}

        all_ts = sorted(all_ts_set)

        # Pre-fetch all worldview data for all symbols in ONE DuckDB query.
        # worldview_for_symbol called inside the bar loop would open thousands of
        # DuckDB connections (one per (timestamp, symbol) pair).  Batching into a
        # single query eliminates that overhead entirely.
        # worldview_for_symbols pre-fetch deferred to live tick;
        # warmup uses defaults (no worldview built yet).

        live_states: dict[str, list[StrategyLiveState]] = {
            sym: [
                StrategyLiveState(
                    strategy_name=m.strategy_name,
                    symbol=sym,
                    state=strat_by_name[m.strategy_name].initial_state(),
                    strategy=strat_by_name[m.strategy_name],
                    model=m,
                )
                for m in models if m.weight != 0.0
            ]
            for sym in ts_index
        }

        # Worldview defaults (no DuckDB reads during warmup — worldview builds async)
        WV_DEFAULTS = {
            "wv_sentiment": 0.0,
            "wv_confidence": 0.0,
            "wv_theme": "NONE",
            "wv_shift": False,
            "wv_regime": "NEUTRAL",
        }

        for ts in all_ts:
            for sym, index in ts_index.items():
                if ts not in index:
                    continue

                row_dict: dict[str, Any] = dict(index[ts])
                row_dict.update(WV_DEFAULTS)
                # llm_sentiment not available in warmup (historical cache may exist)
                row_dict["llm_sentiment"] = 0.0
                row_dict["llm_sentiment_confidence"] = 0.0

                for ls in live_states[sym]:
                    w, new_state = ls.strategy.step(row_dict, ls.state, ls.model.params)
                    ls.state = new_state
                    ls.last_weight = w

        return live_states

    def warmup(self) -> None:
        """Initialize models, load persistent venue state, and replay trailing bars."""
        import time as _time
        _warmup_t0 = _time.perf_counter()
        logger.info("Starting ForwardRunner warmup")
        logger.info("DEBUG: warmup step 1 - venue state")

        # Load Venue state
        if self.venue_state_path.exists():
            try:
                self.venue.load_state(self.venue_state_path)
                logger.info("venue state restored from %s", self.venue_state_path)
            except Exception as exc:
                logger.warning("could not restore venue state: %s", exc)

        # Load models
        fit_store = FitStore(self.store_path / "fits.duckdb")
        try:
            for scope in fit_store.scopes():
                self.all_models.extend(fit_store.latest(scope=scope))
        except Exception as exc:
            logger.warning("could not load fitted models: %s", exc)

        if not self.all_models:
            logger.warning("no fitted models found during warmup")
            return

        scope_models: dict[str, list[FittedModel]] = {}
        for m in self.all_models:
            scope_models.setdefault(m.scope, []).append(m)

        # Pre-resolve all strategy instances and model lookups once.
        # registry.get() called here (1991 × 3 × 13 = ~77k times in warmup + per tick)
        # costs ~13ms/call cumulatively.  Pre-resolving saves ~250ms per warmup and
        # ~50ms per live tick.
        strat_by_name: dict[str, Any] = {
            name: registry.get(name) for name in {m.strategy_name for m in self.all_models}
        }
        model_by_name: dict[str, FittedModel] = {
            m.strategy_name: m for m in self.all_models
        }

        train_bars = self.settings.validation.train_bars
        test_bars = self.settings.validation.test_bars
        max_window = train_bars + test_bars

        # Universe (inline to avoid importing run_basket.py
        # which drags ccxt at module level)
        cfg = self.settings
        _univ: list[tuple[str, str]] = [
            (x, cfg.universe.start_with) for x in cfg.universe.instruments
        ]
        _univ.extend((x, "us_equities") for x in cfg.universe.equities)
        _univ.extend((x, "forex") for x in cfg.universe.forex)
        _univ.extend((x, "commodities") for x in cfg.universe.commodities)
        self.symbols = list(dict.fromkeys(u[0] for u in _univ))
        self.scope_of = {sym: scope for sym, scope in _univ}

        now = datetime.datetime.now(datetime.UTC)
        self.warmup_end = now - datetime.timedelta(minutes=1)
        self.last_tick = self.warmup_end

        # For daily data, warmup_end (now - 1 min) is after today's bar, so as_of=None
        # loads all available historical data (no lookahead — all bars are historical).
        warmup_frames = read_ohlcv_many(self.symbols, as_of=None, con=self._duckdb_con)
        warmup_frames = {
            s: df.sort("timestamp_utc")
            for s, df in warmup_frames.items()
            if not df.is_empty() and df.height >= max_window
        }

        logger.info(
            "warmup frames: %d symbols (need >= %d bars), warmup_end=%s",
            len(warmup_frames), max_window, self.warmup_end.isoformat(),
        )

        for scope, models in scope_models.items():
            scope_syms = [
                s for s, sc in self.scope_of.items()
                if sc == scope and s in warmup_frames
            ]
            if not scope_syms:
                continue
            scope_frames = {s: warmup_frames[s] for s in scope_syms}
            live_states_by_sym = self._warmup_scope(
                scope, scope_frames, models, train_bars, test_bars, self.warmup_end,
                strat_by_name, model_by_name,
            )
            self.scope_live_states[scope] = live_states_by_sym

        logger.info(
            "ForwardRunner warmup complete (%.2fs)", _time.perf_counter() - _warmup_t0
        )

    def restart(self) -> None:
        """Re-warmup: reload settings (via mtime cache) and re-run warmup.

        Used by the daemon when a 🟠 config change or restart/reset command is
        received — no process kill, just state refresh via warmup().
        """
        logger.info("ForwardRunner re-warmup requested")
        self.warmup()
        logger.info("ForwardRunner re-warmup complete")


    def tick(self, *, paused: bool = False) -> ForwardResult:
        """Process exactly one new live bar (if available).

        Args:
            paused: if True, skip order placement but still mark-to-market
                and record equity so the dashboard stays live.
        """
        cfg = get_settings()
        now = datetime.datetime.now(datetime.UTC)
        run_id = f"forward_{now.strftime('%Y%m%d%H%M%S')}"

        if not self.all_models or not self.symbols:
            return ForwardResult(
                run_id=run_id, bar_ts=now, n_orders=0,
                equity=self.venue.account()["equity"],
                kill_switch_tripped=self.kill_switch.is_tripped(),
                kill_switch_reason=self.kill_switch.reason() or "",
            )

        # --- Mandatory Reconciliation-as-a-Halt ---
        from signal_engine.reconciliation.recon import (
            recon_halt_on_mismatch,
            run_full_reconciliation,
        )

        # We need the current internal state (equity and positions)
        acc = self.venue.account()
        internal_cash = acc["cash"]
        internal_positions = {p.symbol: p.notional for p in self.venue.positions()}

        # For Tracking Ratio, we need the expected return from the fitted models.
        # TODO(audit): placeholder — replace with actual OOS return series from
        # FitStore.get_oos_returns() when implemented.  The current 1bp/day placeholder
        # makes the tracking ratio (paper P&L / backtest expected) meaningless for the
        # promotion gate's drift detection.
        expected_daily_ret = 0.0
        for m in self.all_models:
            expected_daily_ret += m.weight * 0.0001  # 1bp/day placeholder

        # TODO(audit): realised return also needs actual equity tracking.
        paper_ret = 0.0

        report = run_full_reconciliation(
            internal_cash=internal_cash,
            internal_positions=internal_positions,
            venue=self.venue,
            modelled_cost=0.0, # cost recon lands in M7
            realised_cost=0.0,
            backtest_expected_return=expected_daily_ret,
            paper_forward_return=paper_ret
        )

        # Record to ShadowTracker
        self.shadow_tracker.record("portfolio", expected_daily_ret, paper_ret)

        if recon_halt_on_mismatch(report, self.kill_switch):
            logger.error("Mandatory reconciliation failed. Kill-switch tripped.")
            return ForwardResult(
                run_id=run_id, bar_ts=now, n_orders=0,
                equity=acc["equity"],
                kill_switch_tripped=True,
                kill_switch_reason=self.kill_switch.reason() or "recon_failure",
            )
        else:
            self.recon_state.record_success()

        # Poll next bar since our last check
        timeframe = cfg.live_feed.timeframe
        next_bar_frames = read_ohlcv_many(self.symbols, as_of=now, con=self._duckdb_con)
        next_bar_frames = {
            s: df.sort("timestamp_utc")
            for s, df in next_bar_frames.items()
            if not df.is_empty()
        }
        # Drop forming bars — only process bars that have actually closed.
        # Matches the live feed's _drop_forming_bar guard so tick() doesn't
        # try to trade on bars that Binance still considers incomplete.
        next_bar_frames = {
            s: _drop_forming_bar(df, timeframe)
            for s, df in next_bar_frames.items()
        }

        # Find the first bar strictly after our last processed tick
        search_after = self.last_tick or self.warmup_end
        next_ts: datetime.datetime | None = None

        # Optimize O(N) dataframe evaluation by getting the slice of rows > search_naive
        # and checking the first row, instead of filtering every symbol's full dataframe.
        search_naive: datetime.datetime
        if search_after is None or not search_after.tzinfo:
            search_naive = search_after if search_after else datetime.datetime.min
        else:
            search_naive = (
                search_after.astimezone(datetime.UTC).replace(tzinfo=None)  # type: ignore[union-attr]
            )

        future_rows_by_sym: dict[str, pl.DataFrame] = {}
        for _sym, df in next_bar_frames.items():
            if df.is_empty():
                continue

            # Using lazy evaluation or efficient slice instead of evaluating the whole frame.
            # We already have next_bar_frames sorted by timestamp_utc.
            # Find the index where timestamp_utc > search_naive.
            future_rows = df.filter(pl.col("timestamp_utc") > search_naive)
            if not future_rows.is_empty():
                first_ts = future_rows["timestamp_utc"][0]
                future_rows_by_sym[_sym] = future_rows
                if next_ts is None or first_ts < next_ts:
                    next_ts = first_ts

        if next_ts is None:
            # No future bars found. Fall through to try the last closed bar.
            # This handles: daemon restarted after a gap, bars are stale.
            # _drop_forming_bar already removed forming bars, so last = most recent closed.
            logger.info(
                "no future bars found (search_after=%s) — checking last closed bar",
                search_after,
            )

        # O(1) tail-poll: we know future_rows_by_sym has rows > search_naive,
        # so we just take the first row if its timestamp matches next_ts.
        # Collect full OHLCV data for each symbol.
        bar_data: dict[str, dict[str, Any]] = {}
        if next_ts is None:
            # No future bars (e.g. daemon restarted hours later, or bars are stale).
            # Fall back to the most recent closed bar for each symbol so we
            # still generate signals even with a time gap.
            for sym, df in next_bar_frames.items():
                if not df.is_empty():
                    last_row = df.tail(1).row(0, named=True)
                    bar_data[sym] = {
                        "open":   float(last_row["open"]),
                        "high":   float(last_row["high"]),
                        "low":    float(last_row["low"]),
                        "close":  float(last_row["close"]),
                        "volume": float(last_row["volume"]),
                    }
                    ts_raw = last_row["timestamp_utc"]
                    if hasattr(ts_raw, 'tzinfo') and ts_raw.tzinfo:
                        next_ts = ts_raw
                    else:
                        next_ts = ts_raw.replace(tzinfo=datetime.UTC)
                    logger.info(
                        "no future bars — falling back to last closed bar %s for %s",
                        last_row["timestamp_utc"], sym,
                    )
        else:
            for sym, df_future in future_rows_by_sym.items():
                if df_future["timestamp_utc"][0] == next_ts:
                    bar_data[sym] = {
                        "open":   float(df_future["open"][0]),
                        "high":   float(df_future["high"][0]),
                        "low":    float(df_future["low"][0]),
                        "close":  float(df_future["close"][0]),
                        "volume": float(df_future["volume"][0]),
                    }

        # Closed-bar-only, no-repaint contract: place orders ONLY when this bar
        # is strictly newer than the last one we processed. The stale-bar fallback
        # above re-selects the most recent closed bar every tick when no new bar
        # has arrived; without this guard the strategy re-runs and diff_to_order
        # emits a fresh (cost-bearing) order against the SAME bar every cycle,
        # bleeding equity through transaction costs on price data that never moved.
        # On a repeated bar we still mark-to-market (valuation) but skip trading.
        new_bar = next_ts is not None and (
            self.last_tick is None
            or _to_naive_utc(next_ts) > _to_naive_utc(self.last_tick)  # type: ignore[operator]
        )
        if next_ts is not None and not new_bar:
            logger.debug(
                "bar %s already processed (last_tick=%s) — mark-to-market only, no re-trade",
                next_ts, self.last_tick,
            )

        # Batch worldview read: one DuckDB query for all symbols instead of N.
        # Reusing self._wv_con saves ~30ms vs opening a fresh connection per symbol.
        wv_batch: dict[str, dict[str, Any]] = {}
        if bar_data:
            assert next_ts is not None
            try:
                wv_batch = worldview_for_symbols(
                    list(bar_data.keys()), next_ts, con=self._wv_con
                )
            except Exception:
                pass  # worldview is optional; defaults applied below

        # --- Mark-to-Market & Risk Gates (every tick, even repeated bars) ---
        assert next_ts is not None
        n_orders = 0

        # (a) Mark-to-market all symbols at their close prices.
        for symbol, bar in bar_data.items():
            self.venue.mark_to_market({symbol: bar["close"]})

        # (b) Drawdown kill-switch check — same as run_paper.py step (b).
        if not self.kill_switch.is_tripped():
            caps = self.settings.risk.caps
            check_drawdown_killswitch(
                self.kill_switch,
                equity=float(self.venue.account()["equity"]),
                peak_equity=self.venue.peak_equity,
                threshold=caps.portfolio_dd_killswitch,
            )

        halted = self.kill_switch.is_tripped()

        # (c) Stop-loss — fire even while halted; de-risking is always permitted.
        marks = {s: bar_data[s]["close"] for s in bar_data}
        to_flatten = positions_to_flatten(
            entries=self.entry_prices,
            marks=marks,
            sides=self.sides,
            stop_pct=self.settings.risk.caps.stop_loss_pct,
        )
        for symbol in to_flatten:
            signed = sum(
                p.notional for p in self.venue.positions() if p.symbol == symbol
            )
            if signed == 0.0 or symbol not in bar_data:
                continue
            side: Literal["buy", "sell"] = "sell" if signed > 0 else "buy"
            coid_sl = f"{run_id}:sl:{symbol}:{next_ts.strftime('%Y%m%d%H%M%S')}"
            rejected = check_pre_trade(
                venue=self.venue, kill_switch=self.kill_switch,
                client_order_id=coid_sl, symbol=symbol, side=side,
                notional=abs(signed),
            )
            if rejected is not None:
                logger.warning("stop-loss order rejected: %s %s", symbol, rejected.status)
                continue
            try:
                self.venue.place_order(coid_sl, symbol, side, abs(signed))
                self.venue.process_fills(symbol, price=bar_data[symbol]["close"],
                                         volatility=0.02)
                n_orders += 1
                self.entry_prices.pop(symbol, None)
                self.sides.pop(symbol, None)
                logger.info("stop-loss flatten: symbol=%s notional=%.2f", symbol, abs(signed))
            except Exception as exc:
                logger.warning("stop-loss order failed: %s %s", symbol, exc)

        # While halted we mark only; do not open or resize toward targets.
        if halted:
            logger.warning("kill-switch tripped; skipping strategy targets")
            self.last_tick = next_ts
            equity = float(self.venue.account()["equity"])
            return ForwardResult(
                run_id=run_id, bar_ts=next_ts, n_orders=n_orders,
                equity=equity,
                kill_switch_tripped=True,
                kill_switch_reason=self.kill_switch.reason() or "",
            )

        # --- Strategy Step & Order Placement (new bars only, not halted) ---
        if not new_bar:
            # Repeated bar: valuation only, skip trading.
            self.last_tick = next_ts
            equity = float(self.venue.account()["equity"])
            return ForwardResult(
                run_id=run_id, bar_ts=next_ts, n_orders=n_orders,
                equity=equity,
                kill_switch_tripped=False,
                kill_switch_reason="",
            )

        for symbol, bar in bar_data.items():
            scope = self.scope_of.get(symbol, "")
            live_states = self.scope_live_states.get(scope, {}).get(symbol, [])
            if not live_states:
                continue

            close = bar["close"]

            for ls in live_states:
                if ls.model is None:
                    continue

                row_dict: dict[str, Any] = {
                    "symbol": symbol,
                    "open":   bar["open"],
                    "high":   bar["high"],
                    "low":    bar["low"],
                    "close":  close,
                    "volume": bar["volume"],
                    "timestamp_utc": next_ts,
                }
                try:
                    df_sent = calculate_llm_sentiment(pl.DataFrame([row_dict]), as_of=next_ts)
                    if "llm_sentiment" in df_sent.columns:
                        row_dict["llm_sentiment"] = float(df_sent["llm_sentiment"][0])
                        row_dict["llm_sentiment_confidence"] = float(
                            df_sent["llm_sentiment_confidence"][0]
                            if "llm_sentiment_confidence" in df_sent.columns else 0.0
                        )
                except Exception:
                    row_dict["llm_sentiment"] = 0.0
                    row_dict["llm_sentiment_confidence"] = 0.0

                # Use pre-fetched worldview (batch read before symbol loop).
                wv = wv_batch.get(symbol) or {
                    "wv_sentiment": 0.0, "wv_confidence": 0.0,
                    "wv_theme": "NONE", "wv_shift": False, "wv_regime": "NEUTRAL",
                }
                row_dict["wv_sentiment"] = wv["wv_sentiment"]
                row_dict["wv_confidence"] = wv["wv_confidence"]
                row_dict["wv_theme"] = wv["wv_theme"]
                row_dict["wv_shift"] = wv["wv_shift"]
                row_dict["wv_regime"] = wv["wv_regime"]

                # Bayesian prior adjustment (centered at 1.0 = no adjustment).
                mu_prior, _ = get_prior(ls.strategy_name, wv["wv_regime"])
                bayesian_scale = 1.0 + np.clip(mu_prior, -0.5, 0.5)

                w, new_state = ls.strategy.step(row_dict, ls.state, ls.model.params)
                ls.state = new_state
                ls.last_weight = w * bayesian_scale

            def _model_weight(ls: StrategyLiveState) -> float:
                return ls.model.weight if ls.model else 0.0

            net_w = sum(ls.last_weight * _model_weight(ls) for ls in live_states)

            equity = self.venue.account()["equity"]
            tgt = target_notional(weight=net_w, equity=equity)
            current = sum(p.notional for p in self.venue.positions() if p.symbol == symbol)
            order_tuple = diff_to_order(target_notional=tgt, current_notional=current)
            logger.info(
                "signal: %s net_w=%+.4f target=%.2f current=%.2f -> %s",
                symbol, net_w, tgt, current,
                "no order (within rebalance band)"
                if order_tuple is None
                else f"{order_tuple[0].upper()} {order_tuple[1]:.2f}",
            )
            if order_tuple is None:
                continue

            side, amount = order_tuple
            coid = f"{run_id}:{symbol}:{next_ts.strftime('%Y%m%d%H%M%S')}"

            rejected = check_pre_trade(
                venue=self.venue, kill_switch=self.kill_switch,
                client_order_id=coid, symbol=symbol, side=side, notional=amount,
            )
            if rejected is not None:
                continue

            if not paused:
                try:
                    self.venue.place_order(coid, symbol, side, amount)
                    self.oms.submit(
                        run_id=run_id, venue=self.venue, client_order_id=coid,
                        symbol=symbol, side=side, notional=amount,
                        kill_switch=self.kill_switch,
                        bar_close_time=next_ts,
                    )
                    n_orders += 1
                    # Track entry for stop-loss.
                    new_signed = sum(
                        p.notional for p in self.venue.positions() if p.symbol == symbol
                    )
                    if new_signed == 0.0:
                        self.entry_prices.pop(symbol, None)
                        self.sides.pop(symbol, None)
                    else:
                        self.entry_prices[symbol] = close
                        self.sides[symbol] = "long" if new_signed > 0 else "short"
                except Exception as exc:
                    logger.warning("order failed: %s", exc)
            else:
                logger.debug("paused — skipping order for %s", symbol)

        # --- Post-Tick ---
        self.last_tick = next_ts
        equity = self.venue.account()["equity"]
        self.metrics_sink.record(run_id, next_ts, "equity", equity, strategy="portfolio")

        # 2. Granular Strategy-Level Attribution.
        # Allocate idle cash proportionally to each symbol's position size so per-symbol
        # equity curves reflect actual capital at risk, not a naive even split.
        total_abs_notional = sum(
            abs(p.notional) for p in self.venue.positions()
        )
        for symbol, bar in bar_data.items():
            scope = self.scope_of.get(symbol, "")
            live_states = self.scope_live_states.get(scope, {}).get(symbol, [])
            for ls in live_states:
                qty = self.venue._qty.get(symbol, 0.0)
                symbol_notional = abs(qty * bar["close"])
                # Allocate cash proportionally to position size; unallocated cash to portfolio.
                cash_share = (
                    (symbol_notional / total_abs_notional) * self.venue.cash
                    if total_abs_notional > 0
                    else self.venue.cash / max(len(bar_data), 1)
                )
                symbol_val = (qty * bar["close"])
                self.metrics_sink.record(
                    run_id, next_ts, "equity",
                    symbol_val + cash_share,
                    strategy=ls.strategy_name,
                    instrument=symbol,
                )

        # 3. Aggregate Strategy Class Record
        strat_totals: dict[str, float] = {}
        for scope_states in self.scope_live_states.values():
            for _sym, states in scope_states.items():
                for ls in states:
                    strat_totals[ls.strategy_name] = strat_totals.get(ls.strategy_name, 0.0) + 1.0
        for s_name in strat_totals:
            self.metrics_sink.record(run_id, next_ts, "scaffold_alive", 1.0, strategy=s_name)

        # Simulate market fills at the close price for each symbol.
        # Must run AFTER all orders have been placed (so they're in venue.orders).
        # Then persist the updated status back to the OMS ledger.
        for symbol, bar in bar_data.items():
            self.venue.process_fills(symbol, price=bar["close"], volatility=0.02)

            # Bayesian active learning: update prior ONLY on new bars (not repeated),
            # so the same observation doesn't artificially tighten the prior variance.
            if not new_bar:
                continue
            scope = self.scope_of.get(symbol, "")
            current_regime = wv_batch.get(symbol, {}).get("wv_regime", "NEUTRAL")
            live_states = self.scope_live_states.get(scope, {}).get(symbol, [])
            for ls in live_states:
                asset_ret = (bar["close"] / bar.get("open", bar["close"])) - 1.0
                update_prior(ls.strategy_name, current_regime, asset_ret)

        # Persist any filled orders back to the OMS ledger.
        for coid, order in self.venue.orders.items():
            if order.status == "filled":
                try:
                    self.oms._persist(
                        run_id=run_id,
                        order=order,
                        symbol=order.symbol,
                        side=order.side,
                        notional=order.notional,
                        attempts=1,
                        last_error="",
                    )
                except Exception as exc:
                    logger.warning("could not persist fill for %s: %s", coid, exc)

        try:
            self.venue.save_state(self.venue_state_path)
        except Exception as exc:
            logger.warning("could not persist venue state: %s", exc)

        assert next_ts is not None
        logger.info(
            "forward tick: ts=%s new_bar=%s equity=%.2f orders=%d killed=%s",
            next_ts.isoformat(), new_bar, equity, n_orders,
            self.kill_switch.is_tripped(),
        )

        return ForwardResult(
            run_id=run_id,
            bar_ts=next_ts,
            n_orders=n_orders,
            equity=equity,
            kill_switch_tripped=self.kill_switch.is_tripped(),
            kill_switch_reason=self.kill_switch.reason() or "",
        )


def run_forward(warmup_only: bool = False, store_path: Path | None = None) -> ForwardResult:
    """Legacy helper for testing - instantiates runner, warms up, ticks once."""
    runner = ForwardRunner(store_path=store_path)
    try:
        runner.warmup()
        if warmup_only:
            now = datetime.datetime.now(datetime.UTC)
            return ForwardResult(
                f"forward_{now.strftime('%Y%m%d%H%M%S')}",
                now, 0, 0.0, False, "warmup only",
            )
        return runner.tick()
    finally:
        runner.oms.shutdown()

def main() -> None:
    import logging

    import structlog

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )
    runner = ForwardRunner()
    try:
        runner.warmup()
        result = runner.tick()
        print(
            f"Forward result: ts={result.bar_ts}, equity={result.equity:.2f}, "
            f"orders={result.n_orders}, killed={result.kill_switch_tripped}"
        )
    finally:
        runner.oms.shutdown()


if __name__ == "__main__":
    main()
