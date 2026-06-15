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
import logging
from pathlib import Path
from typing import Any

import polars as pl

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.data.store import read_ohlcv_many
from signal_engine.execution import select_venue
from signal_engine.execution.killswitch import KillSwitch
from signal_engine.execution.oms import OMS
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.features.llm_cache import calculate_llm_sentiment
from signal_engine.features.read_worldview import worldview_for_symbol
from signal_engine.obs.metrics_sink import MetricsSink
from signal_engine.portfolio.sizing import diff_to_order, target_notional
from signal_engine.research.fit_store import FitStore, FittedModel
from signal_engine.scheduler.run_basket import _universe
from signal_engine.strategies import registry

logger = logging.getLogger(__name__)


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
    """Holds the incremental state for one (strategy_name, symbol) pair during a forward run."""

    strategy_name: str
    symbol: str
    state: Any  # the strategy's internal StateT
    last_weight: float = 0.0


# ---------------------------------------------------------------------------
# State Engine
# ---------------------------------------------------------------------------

class ForwardRunner:
    """Maintains the incremental state of the forward execution loop across ticks."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.store_path = store_path or self.settings.store_path
        
        self.all_models: list[FittedModel] = []
        self.scope_live_states: dict[str, dict[str, list[StrategyLiveState]]] = {}
        self.scope_of: dict[str, str] = {}
        self.symbols: list[str] = []
        self.warmup_end: datetime.datetime | None = None
        self.last_tick: datetime.datetime | None = None
        
        self.cost_model = CostModel(self.settings.costs)
        self.venue = select_venue(self.settings.execution, cost_model=self.cost_model)
        self.kill_switch = KillSwitch()
        self.oms = OMS(self.store_path)
        self.metrics_sink = MetricsSink(self.store_path)
        self.venue_state_path = self.store_path / "venue_state.json"

    def _warmup_scope(
        self,
        scope: str,
        frames: dict[str, pl.DataFrame],
        models: list[FittedModel],
        train_bars: int,
        test_bars: int,
        as_of: datetime.datetime,
    ) -> dict[str, list[StrategyLiveState]]:
        """Replay trailing N bars to build StrategyLiveState for one scope."""
        N = train_bars + test_bars
        truncated: dict[str, pl.DataFrame] = {}
        for sym, df in frames.items():
            truncated[sym] = df.tail(N) if df.height > N else df

        all_ts: list[datetime.datetime] = sorted(
            ts for sym_df in truncated.values() for ts in sym_df["timestamp_utc"].to_list()
        )

        live_states: dict[str, list[StrategyLiveState]] = {
            sym: [
                StrategyLiveState(
                    strategy_name=m.strategy_name,
                    symbol=sym,
                    state=registry.get(m.strategy_name).initial_state(),
                )
                for m in models if m.weight != 0.0
            ]
            for sym in truncated
        }

        for ts in all_ts:
            for sym, df in truncated.items():
                rows = df.filter(pl.col("timestamp_utc") == ts)
                if rows.is_empty():
                    continue

                row_dict: dict[str, Any] = rows.row(0, named=True)
                try:
                    enriched = calculate_llm_sentiment(rows, as_of=ts)
                    if "llm_sentiment" in enriched.columns:
                        row_dict["llm_sentiment"] = float(enriched["llm_sentiment"][0])
                        row_dict["llm_sentiment_confidence"] = float(
                            enriched["llm_sentiment_confidence"][0]
                            if "llm_sentiment_confidence" in enriched.columns else 0.0
                        )
                    else:
                        row_dict["llm_sentiment"] = 0.0
                        row_dict["llm_sentiment_confidence"] = 0.0
                except Exception:
                    row_dict["llm_sentiment"] = 0.0
                    row_dict["llm_sentiment_confidence"] = 0.0

                # Enrich with worldview state (zero-cost, microsecond latency)
                try:
                    wv = worldview_for_symbol(sym, ts)
                    row_dict["wv_sentiment"] = wv["wv_sentiment"]
                    row_dict["wv_confidence"] = wv["wv_confidence"]
                    row_dict["wv_theme"] = wv["wv_theme"]
                    row_dict["wv_shift"] = wv["wv_shift"]
                    row_dict["wv_regime"] = wv["wv_regime"]
                except Exception:
                    row_dict["wv_sentiment"] = 0.0
                    row_dict["wv_confidence"] = 0.0
                    row_dict["wv_theme"] = "NONE"
                    row_dict["wv_shift"] = False
                    row_dict["wv_regime"] = "NEUTRAL"

                for ls in live_states[sym]:
                    strat = registry.get(ls.strategy_name)
                    model = next((m for m in models if m.strategy_name == ls.strategy_name), None)
                    if model is None:
                        continue
                    w, new_state = strat.step(row_dict, ls.state, model.params)
                    ls.state = new_state
                    ls.last_weight = w

        return live_states

    def warmup(self) -> None:
        """Initialize models, load persistent venue state, and replay trailing bars."""
        logger.info("Starting ForwardRunner warmup")
        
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

        train_bars = self.settings.validation.train_bars
        test_bars = self.settings.validation.test_bars
        max_window = train_bars + test_bars

        # Universe
        universe = _universe()
        self.symbols = list(dict.fromkeys(s[0] for s in universe))
        self.scope_of = {s: sc for s, sc in universe}

        now = datetime.datetime.now(datetime.UTC)
        self.warmup_end = now - datetime.timedelta(minutes=1)
        self.last_tick = self.warmup_end

        warmup_frames = read_ohlcv_many(self.symbols, as_of=self.warmup_end)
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
                scope, scope_frames, models, train_bars, test_bars, self.warmup_end
            )
            self.scope_live_states[scope] = live_states_by_sym
            
        logger.info("ForwardRunner warmup complete")

    def tick(self) -> ForwardResult:
        """Process exactly one new live bar (if available)."""
        now = datetime.datetime.now(datetime.UTC)
        run_id = f"forward_{now.strftime('%Y%m%d%H%M%S')}"

        if not self.all_models or not self.symbols:
            return ForwardResult(
                run_id=run_id, bar_ts=now, n_orders=0,
                equity=self.venue.account()["equity"],
                kill_switch_tripped=self.kill_switch.is_tripped(),
                kill_switch_reason=self.kill_switch.reason() or "",
            )

        # Poll next bar since our last check
        next_bar_frames = read_ohlcv_many(self.symbols, as_of=now)
        next_bar_frames = {
            s: df.sort("timestamp_utc")
            for s, df in next_bar_frames.items()
            if not df.is_empty()
        }

        # Find the first bar strictly after our last processed tick
        search_after = self.last_tick or self.warmup_end
        next_ts: datetime.datetime | None = None
        for _sym, df in next_bar_frames.items():
            if df.is_empty():
                continue
            
            # Efficiently find first row > search_after
            future_rows = df.filter(pl.col("timestamp_utc") > search_after)
            if not future_rows.is_empty():
                first_ts = future_rows["timestamp_utc"][0]
                if next_ts is None or first_ts < next_ts:
                    next_ts = first_ts

        if next_ts is None:
            return ForwardResult(
                run_id=run_id, bar_ts=now, n_orders=0,
                equity=self.venue.account()["equity"],
                kill_switch_tripped=self.kill_switch.is_tripped(),
                kill_switch_reason=self.kill_switch.reason() or "",
            )

        bar_closes = {
            sym: float(
                next_bar_frames[sym].filter(pl.col("timestamp_utc") == next_ts)["close"][0]
            )
            for sym in next_bar_frames
            if not next_bar_frames[sym].filter(pl.col("timestamp_utc") == next_ts).is_empty()
        }

        # --- Live Step ---
        n_orders = 0
        for symbol, close in bar_closes.items():
            scope = self.scope_of.get(symbol, "")
            live_states = self.scope_live_states.get(scope, {}).get(symbol, [])
            if not live_states:
                continue

            self.venue._mark(symbol, close)  # type: ignore[attr-defined]

            for ls in live_states:
                model = next(
                    (m for m in self.all_models if m.strategy_name == ls.strategy_name),
                    None,
                )
                if model is None:
                    continue
                strat = registry.get(ls.strategy_name)

                row_dict: dict[str, Any] = {
                    "symbol": symbol,
                    "close": close,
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

                # Enrich with worldview state (zero-cost, microsecond latency)
                try:
                    wv = worldview_for_symbol(symbol, next_ts)
                    row_dict["wv_sentiment"] = wv["wv_sentiment"]
                    row_dict["wv_confidence"] = wv["wv_confidence"]
                    row_dict["wv_theme"] = wv["wv_theme"]
                    row_dict["wv_shift"] = wv["wv_shift"]
                    row_dict["wv_regime"] = wv["wv_regime"]
                except Exception:
                    row_dict["wv_sentiment"] = 0.0
                    row_dict["wv_confidence"] = 0.0
                    row_dict["wv_theme"] = "NONE"
                    row_dict["wv_shift"] = False
                    row_dict["wv_regime"] = "NEUTRAL"

                w, new_state = strat.step(row_dict, ls.state, model.params)
                ls.state = new_state
                ls.last_weight = w

            def _model_weight(ls: StrategyLiveState) -> float:
                m = next(
                    (m_ for m_ in self.all_models if m_.strategy_name == ls.strategy_name),
                    None,
                )
                return m.weight if m else 0.0

            net_w = sum(ls.last_weight * _model_weight(ls) for ls in live_states)

            equity = self.venue.account()["equity"]
            tgt = target_notional(weight=net_w, equity=equity)
            current = sum(p.notional for p in self.venue.positions() if p.symbol == symbol)
            order = diff_to_order(target_notional=tgt, current_notional=current)
            if order is None:
                continue

            side, amount = order
            coid = f"{run_id}:{symbol}:{next_ts.strftime('%Y%m%d%H%M%S')}"

            rejected = check_pre_trade(
                venue=self.venue, kill_switch=self.kill_switch,
                client_order_id=coid, symbol=symbol, side=side, notional=amount,
            )
            if rejected is not None:
                continue

            try:
                self.venue.place_order(coid, symbol, side, amount)
                self.oms.submit(
                    run_id=run_id, venue=self.venue, client_order_id=coid,
                    symbol=symbol, side=side, notional=amount, kill_switch=self.kill_switch,
                )
                n_orders += 1
            except Exception as exc:
                logger.warning("order failed: %s", exc)

        # --- Post-Tick ---
        self.last_tick = next_ts
        equity = self.venue.account()["equity"]
        self.metrics_sink.record(run_id, next_ts, "equity", equity, strategy="portfolio")

        try:
            self.venue.save_state(self.venue_state_path)
        except Exception as exc:
            logger.warning("could not persist venue state: %s", exc)

        logger.info(
            "forward tick: ts=%s equity=%.2f orders=%d killed=%s",
            next_ts.isoformat(), equity, n_orders, self.kill_switch.is_tripped(),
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
    runner.warmup()
    if warmup_only:
        now = datetime.datetime.now(datetime.UTC)
        return ForwardResult(
            f"forward_{now.strftime('%Y%m%d%H%M%S')}",
            now, 0, 0.0, False, "warmup only",
        )
    return runner.tick()


def main() -> None:
    import structlog

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )
    runner = ForwardRunner()
    runner.warmup()
    result = runner.tick()
    print(
        f"Forward result: ts={result.bar_ts}, equity={result.equity:.2f}, "
        f"orders={result.n_orders}, killed={result.kill_switch_tripped}"
    )


if __name__ == "__main__":
    main()
