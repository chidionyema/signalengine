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
# Warmup
# ---------------------------------------------------------------------------

def _warmup_scope(
    scope: str,
    frames: dict[str, pl.DataFrame],
    models: list[FittedModel],
    train_bars: int,
    test_bars: int,
    as_of: datetime.datetime,
) -> dict[str, list[StrategyLiveState]]:
    """Replay trailing N bars to build StrategyLiveState for one scope.

    Returns ``{symbol: [StrategyLiveState, ...]}`` — one state per strategy for each symbol.
    After warmup, each StrategyLiveState.last_weight is the signal at the END of warmup.
    The caller stores these in memory and updates them on every live tick.
    """
    N = train_bars + test_bars

    # Truncate to N trailing bars per symbol
    truncated: dict[str, pl.DataFrame] = {}
    for sym, df in frames.items():
        truncated[sym] = df.tail(N) if df.height > N else df

    # Build a merged timeline: union of all timestamps across symbols
    all_ts: list[datetime.datetime] = sorted(
        ts
        for sym_df in truncated.values()
        for ts in sym_df["timestamp_utc"].to_list()
    )

    # Initialise StrategyLiveState for every (symbol, strategy) pair
    live_states: dict[str, list[StrategyLiveState]] = {
        sym: [
            StrategyLiveState(
                strategy_name=m.strategy_name,
                symbol=sym,
                state=registry.get(m.strategy_name).initial_state(),
            )
            for m in models
            if m.weight != 0.0
        ]
        for sym in truncated
    }

    for ts in all_ts:
        for sym, df in truncated.items():
            rows = df.filter(pl.col("timestamp_utc") == ts)
            if rows.is_empty():
                continue

            row_dict: dict[str, Any] = rows.row(0, named=True)

            # Enrich with LLM sentiment (point-in-time read, no lookahead)
            try:
                enriched = calculate_llm_sentiment(rows, as_of=ts)
                if "llm_sentiment" in enriched.columns:
                    row_dict["llm_sentiment"] = float(enriched["llm_sentiment"][0])
                    row_dict["llm_sentiment_confidence"] = float(
                        enriched["llm_sentiment_confidence"][0]
                        if "llm_sentiment_confidence" in enriched.columns
                        else 0.0
                    )
                else:
                    row_dict["llm_sentiment"] = 0.0
                    row_dict["llm_sentiment_confidence"] = 0.0
            except Exception:
                row_dict["llm_sentiment"] = 0.0
                row_dict["llm_sentiment_confidence"] = 0.0

            for ls in live_states[sym]:
                strat = registry.get(ls.strategy_name)
                # Find the model for this strategy
                model = next((m for m in models if m.strategy_name == ls.strategy_name), None)
                if model is None:
                    continue
                w, new_state = strat.step(row_dict, ls.state, model.params)
                ls.state = new_state
                ls.last_weight = w

    return live_states


# ---------------------------------------------------------------------------
# Live tick
# ---------------------------------------------------------------------------

def _live_tick(
    venue: Any,
    kill_switch: KillSwitch,
    oms: OMS,
    run_id: str,
    bar_ts: datetime.datetime,
    bar_closes: dict[str, float],
    scope_live_states: dict[str, dict[str, list[StrategyLiveState]]],
    models: list[FittedModel],
    scope_of: dict[str, str],
) -> int:
    """Execute one live bar. Returns the number of orders placed.

    Updates each StrategyLiveState in-place with the new weight from step().
    """
    n_orders = 0

    for symbol, close in bar_closes.items():
        scope = scope_of.get(symbol, "")
        live_states = scope_live_states.get(scope, {}).get(symbol, [])
        if not live_states:
            continue

        # Update venue mark-to-market
        venue._mark(symbol, close)  # type: ignore[attr-defined]

        # Step each strategy on this bar
        for ls in live_states:
            model = next((m for m in models if m.strategy_name == ls.strategy_name), None)
            if model is None:
                continue
            strat = registry.get(ls.strategy_name)

            row_dict: dict[str, Any] = {
                "symbol": symbol,
                "close": close,
                "timestamp_utc": bar_ts,
            }
            # Point-in-time LLM sentiment (no lookahead)
            try:
                df_sent = calculate_llm_sentiment(
                    pl.DataFrame([row_dict]), as_of=bar_ts
                )
                if "llm_sentiment" in df_sent.columns:
                    row_dict["llm_sentiment"] = float(df_sent["llm_sentiment"][0])
                    row_dict["llm_sentiment_confidence"] = float(
                        df_sent["llm_sentiment_confidence"][0]
                        if "llm_sentiment_confidence" in df_sent.columns
                        else 0.0
                    )
            except Exception:
                row_dict["llm_sentiment"] = 0.0
                row_dict["llm_sentiment_confidence"] = 0.0

            w, new_state = strat.step(row_dict, ls.state, model.params)
            ls.state = new_state
            ls.last_weight = w

        # Aggregate weights for this symbol across strategies in scope
        net_w = sum(
            ls.last_weight * (
                next((m.weight for m in models if m.strategy_name == ls.strategy_name), 0.0)
            )
            for ls in live_states
        )

        equity = venue.account()["equity"]
        tgt = target_notional(weight=net_w, equity=equity)
        current = sum(
            p.notional for p in venue.positions() if p.symbol == symbol
        )
        order = diff_to_order(target_notional=tgt, current_notional=current)
        if order is None:
            continue

        side, amount = order
        coid = f"{run_id}:{symbol}:{bar_ts.strftime('%Y%m%d%H%M%S')}"

        rejected = check_pre_trade(
            venue=venue,
            kill_switch=kill_switch,
            client_order_id=coid,
            symbol=symbol,
            side=side,
            notional=amount,
        )
        if rejected is not None:
            logger.info(
                "order rejected: %s %.2f %s — %s",
                side, amount, symbol, rejected.status,
            )
            continue

        try:
            venue.place_order(coid, symbol, side, amount)
            oms.submit(
                run_id=run_id,
                venue=venue,
                client_order_id=coid,
                symbol=symbol,
                side=side,
                notional=amount,
                kill_switch=kill_switch,
            )
            n_orders += 1
        except Exception as exc:
            logger.warning("order failed: %s %.2f %s — %s", side, amount, symbol, exc)

    return n_orders


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_forward(
    warmup_only: bool = False,
    store_path: Path | None = None,
) -> ForwardResult:
    """Warm up strategy states and process one live bar.

    On first invocation (or after a daemon restart) this performs the full warmup
    by replaying the trailing N bars (N = max(train_bars + test_bars) per scope).
    Strategy states are held in memory and updated each tick.
    PaperVenue state is persisted to JSON at ``store_path / venue_state.json``.

    Args:
        warmup_only: if True, perform warmup and return without processing a live bar.
            Used by the daemon to confirm warmup succeeded before starting the tick loop.
        store_path: defaults to ``settings.store_path``.

    Returns ``ForwardResult`` describing what happened in this bar.
    """
    settings = get_settings()
    store_path = store_path or settings.store_path
    run_id = f"forward_{datetime.datetime.now(datetime.UTC).strftime('%Y%m%d%H%M%S')}"

    logger.info("run_forward start (warmup_only=%s, run_id=%s)", warmup_only, run_id)

    # ---- 1. Load fitted models from FitStore --------------------------------
    fit_store = FitStore(store_path / "fits.duckdb")
    all_models: list[FittedModel] = []
    try:
        for scope in fit_store.scopes():
            all_models.extend(fit_store.latest(scope=scope))
    except Exception as exc:
        logger.warning("could not load fitted models: %s", exc)

    if not all_models:
        logger.warning("no fitted models found; nothing to do")
        return ForwardResult(
            run_id=run_id,
            bar_ts=datetime.datetime.now(datetime.UTC),
            n_orders=0,
            equity=0.0,
            kill_switch_tripped=False,
            kill_switch_reason="",
        )

    if not all_models:
        logger.warning("no fitted models found; nothing to do")
        return ForwardResult(
            run_id=run_id,
            bar_ts=datetime.datetime.now(datetime.UTC),
            n_orders=0,
            equity=0.0,
            kill_switch_tripped=False,
            kill_switch_reason="",
        )

    scope_models: dict[str, list[FittedModel]] = {}
    for m in all_models:
        scope_models.setdefault(m.scope, []).append(m)

    train_bars = settings.validation.train_bars
    test_bars = settings.validation.test_bars
    max_window = train_bars + test_bars

    # ---- 2. Universe symbols -----------------------------------------------
    universe = _universe()
    symbols = list(dict.fromkeys(s[0] for s in universe))
    scope_of: dict[str, str] = {s: sc for s, sc in universe}

    # ---- 3. Load trailing N bars for warmup --------------------------------
    now = datetime.datetime.now(datetime.UTC)
    warmup_end = now - datetime.timedelta(minutes=1)

    warmup_frames = read_ohlcv_many(symbols, as_of=warmup_end)
    warmup_frames = {
        s: df.sort("timestamp_utc")
        for s, df in warmup_frames.items()
        if not df.is_empty() and df.height >= max_window
    }

    logger.info(
        "warmup frames: %d symbols (need >= %d bars), warmup_end=%s",
        len(warmup_frames), max_window, warmup_end.isoformat(),
    )

    # ---- 4. Warmup per scope ---------------------------------------------
    # scope_live_states[scope][symbol] = list[StrategyLiveState]
    scope_live_states: dict[str, dict[str, list[StrategyLiveState]]] = {}
    for scope, models in scope_models.items():
        scope_syms = [
            s for s, sc in scope_of.items()
            if sc == scope and s in warmup_frames
        ]
        if not scope_syms:
            continue
        scope_frames = {s: warmup_frames[s] for s in scope_syms}
        live_states_by_sym = _warmup_scope(
            scope, scope_frames, models, train_bars, test_bars, warmup_end
        )
        scope_live_states[scope] = live_states_by_sym

    if warmup_only:
        logger.info("warmup complete (warmup_only=True)")
        return ForwardResult(
            run_id=run_id,
            bar_ts=warmup_end,
            n_orders=0,
            equity=0.0,
            kill_switch_tripped=False,
            kill_switch_reason="warmup only",
        )

    # ---- 5. PaperVenue setup ---------------------------------------------
    cost_model = CostModel(settings.costs)
    venue = select_venue(settings.execution, cost_model=cost_model)
    kill_switch = KillSwitch()
    oms = OMS(store_path)
    metrics_sink = MetricsSink(store_path)

    venue_state_path = store_path / "venue_state.json"
    if venue_state_path.exists():
        try:
            venue.load_state(venue_state_path)
            logger.info("venue state restored from %s", venue_state_path)
        except Exception as exc:
            logger.warning("could not restore venue state: %s", exc)

    # ---- 6. Poll next bar -----------------------------------------------
    next_bar_frames = read_ohlcv_many(symbols, as_of=now)
    next_bar_frames = {
        s: df.sort("timestamp_utc")
        for s, df in next_bar_frames.items()
        if not df.is_empty()
    }

    # First bar strictly after warmup_end across all symbols
    next_ts: datetime.datetime | None = None
    for _sym, df in next_bar_frames.items():
        if df.is_empty():
            continue
        first_ts = df["timestamp_utc"][0]
        if first_ts > warmup_end and (next_ts is None or first_ts < next_ts):
            next_ts = first_ts

    if next_ts is None:
        logger.info("no next bar after warmup_end; nothing to execute")
        return ForwardResult(
            run_id=run_id,
            bar_ts=now,
            n_orders=0,
            equity=venue.account()["equity"],
            kill_switch_tripped=kill_switch.is_tripped(),
            kill_switch_reason=kill_switch.reason() or "",
        )

    bar_closes = {
        sym: float(
            next_bar_frames[sym].filter(pl.col("timestamp_utc") == next_ts)["close"][0]
        )
        for sym in next_bar_frames
        if not next_bar_frames[sym].filter(pl.col("timestamp_utc") == next_ts).is_empty()
    }

    # ---- 7 & 8. Live tick: step strategies + LLM sentiment read + OMS ---------
    n_orders = _live_tick(
        venue=venue,
        kill_switch=kill_switch,
        oms=oms,
        run_id=run_id,
        bar_ts=next_ts,
        bar_closes=bar_closes,
        scope_live_states=scope_live_states,
        models=all_models,
        scope_of=scope_of,
    )

    # ---- 9. Record equity --------------------------------------------------
    equity = venue.account()["equity"]
    metrics_sink.record(run_id, next_ts, "equity", equity, strategy="portfolio")

    # ---- 10. Persist venue state ------------------------------------------
    try:
        venue.save_state(venue_state_path)
    except Exception as exc:
        logger.warning("could not persist venue state: %s", exc)

    logger.info(
        "forward tick: ts=%s equity=%.2f orders=%d killed=%s",
        next_ts.isoformat(), equity, n_orders, kill_switch.is_tripped(),
    )

    return ForwardResult(
        run_id=run_id,
        bar_ts=next_ts,
        n_orders=n_orders,
        equity=equity,
        kill_switch_tripped=kill_switch.is_tripped(),
        kill_switch_reason=kill_switch.reason() or "",
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import structlog

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )
    result = run_forward()
    print(
        f"Forward result: ts={result.bar_ts}, equity={result.equity:.2f}, "
        f"orders={result.n_orders}, killed={result.kill_switch_tripped}"
    )


if __name__ == "__main__":
    main()
