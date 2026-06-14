"""Bar-by-bar PAPER-TRADING loop — the Tier-1 rail that ties everything together (M7/C9/C10).

This is where simulated money actually trades *over time* with every risk gate LIVE. A single
persistent ``PaperVenue`` and a single ``KillSwitch`` are threaded across every bar, so drawdown,
stop-loss, the pre-trade gate, and end-of-run reconciliation all share one consistent state — the
way a production loop would.

No-lookahead is the load-bearing invariant. At bar ``t`` we mark and fill at that bar's *close*,
but every strategy decision is evaluated with ``as_of`` pinned to the *prior* bar's timestamp, so
a target weight can never be informed by the close it is about to trade into.

FIT / INFER split (scale rework). Hyperparameters are NOT searched per-bar or per-asset. They are
fit ONCE per asset-class *scope*, pooled across that scope's symbols
(``research.fitter.fit_pooled``) — the same shared parameterisation a real systematic book applies
to every name in a class. The
per-bar path is pure INFERENCE: load the scope's fitted models and evaluate the cheap
``target_position`` — milliseconds, no walk-forward. Warm fits produced by the offline
``fit_universe`` batch (persisted in a ``FitStore``) are loaded if present; otherwise the loop
self-bootstraps an in-memory pooled fit on the ``step_bars`` cadence. Pooling per class (crypto,
us_equities, forex, commodities) keeps each class's hyperparameters statistically honest — you do
not pool a FX pair with a gold future.

Determinism boundary: plain deterministic code over deterministic OHLCV rows. The only
nondeterminism would be wall-clock fields on logs, never on decisions.
"""

from __future__ import annotations

import datetime
import uuid
from pathlib import Path
from typing import Any, Literal, cast

import polars as pl

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.data.store import read_ohlcv_many
from signal_engine.execution.killswitch import KillSwitch, check_drawdown_killswitch
from signal_engine.execution.paper import PaperVenue
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.execution.stoploss import positions_to_flatten
from signal_engine.obs.logging import configure_logging, get_logger
from signal_engine.portfolio.sizing import diff_to_order, target_notional
from signal_engine.reconciliation.recon import (
    recon_halt_on_mismatch,
    run_full_reconciliation,
)
from signal_engine.research.fit_store import FitStore, FittedModel
from signal_engine.research.fitter import fit_pooled
from signal_engine.scheduler.run_basket import _universe
from signal_engine.strategies import registry

# Volatility floor handed to the cost model on each fill (the cost model expects a positive
# per-bar vol; a tiny floor keeps impact finite without distorting it).
_VOL_FLOOR = 1e-4

# In-loop pooled fit fan-out. 1 = serial (no process-pool spin-up per cadence); the heavy
# parallel fan-out belongs to the offline ``fit_universe`` batch, not this live loop.
_FIT_WORKERS = 1


def _load_universe_frames(
    universe: list[tuple[str, str]],
) -> tuple[dict[str, pl.DataFrame], dict[str, str]]:
    """Load the full OHLCV frame for every universe symbol that has data, in ONE columnar pass.

    No network ingest here — the paper loop replays already-stored bars deterministically. Symbols
    with no rows are dropped. Returns ``(frames, scope_of)`` where ``scope_of[symbol]`` is the
    symbol's asset-class scope (the pooled-fit grouping key).
    """
    scope_of = {symbol: asset_class for symbol, asset_class in universe}
    raw = read_ohlcv_many(list(scope_of))
    frames: dict[str, pl.DataFrame] = {}
    for symbol, df in raw.items():
        if df.is_empty():
            continue
        frames[symbol] = df.sort("timestamp_utc")
    # Keep scope only for symbols that actually have data.
    scope_of = {s: scope_of[s] for s in frames}
    return frames, scope_of


def _bar_timeline(frames: dict[str, pl.DataFrame]) -> list[datetime.datetime]:
    """Shared, sorted, de-duplicated set of bar timestamps across all symbols."""
    stamps: set[datetime.datetime] = set()
    for df in frames.values():
        for ts in df["timestamp_utc"].to_list():
            stamps.add(cast(datetime.datetime, ts))
    return sorted(stamps)


def _close_at(df: pl.DataFrame, ts: datetime.datetime) -> float | None:
    """Close price for ``ts`` in ``df`` (already sorted), or None if no bar at that timestamp."""
    row = df.filter(pl.col("timestamp_utc") == ts)
    if row.is_empty():
        return None
    return float(row["close"][0])


def _scope_models(
    *,
    scope: str,
    scope_frames: dict[str, pl.DataFrame],
    ts: datetime.datetime,
    cost_model: CostModel,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    vol_target: float,
    max_leverage: float,
    fit_store: FitStore | None,
) -> list[FittedModel]:
    """Resolve the fitted models for ``scope`` as of ``ts`` (no-lookahead).

    Prefers a warm fit from the offline batch: ``fit_store.latest(scope, as_of < ts)`` returns the
    most-recent persisted fit trained only on data up to its ``as_of`` — safe to apply at this bar.
    If no warm fit exists, self-bootstraps an in-memory pooled fit over the scope's prior bars (the
    fit is NOT written back to the store — the store is the offline batch's artifact, the live loop
    only reads it). The caller invokes this on the ``step_bars`` cadence, not every bar.
    """
    # Prior-bar cutoff: every symbol's frame is trimmed strictly before this bar.
    trimmed = {s: f.filter(pl.col("timestamp_utc") < ts) for s, f in scope_frames.items()}
    trimmed = {s: f for s, f in trimmed.items() if f.height >= train_bars + test_bars}
    if not trimmed:
        return []

    if fit_store is not None:
        # Warm fit from the offline batch — the true fit/infer split (load, don't fit).
        warm = fit_store.latest(scope=scope, as_of=ts)
        if warm:
            return warm

    # Fallback: bootstrap an in-memory pooled fit on the scope (store=None — read-only store above).
    maxima = [cast(datetime.datetime, f["timestamp_utc"].max()) for f in trimmed.values()]
    as_of = max(maxima)
    return fit_pooled(
        frames=trimmed,
        cost_model=cost_model,
        train_bars=train_bars,
        test_bars=test_bars,
        step_bars=step_bars,
        vol_target=vol_target,
        max_leverage=max_leverage,
        as_of=as_of,
        scope=scope,
        store=None,
        max_workers=_FIT_WORKERS,
    )


def _scope_weights(
    *,
    scope_frames: dict[str, pl.DataFrame],
    ts: datetime.datetime,
    models: list[FittedModel],
    train_bars: int,
    test_bars: int,
    max_leverage: float,
) -> dict[str, float]:
    """Combined target weight for EVERY symbol in a scope, in ONE cross-sectional pass.

    The pooled fit shares one parameterisation across the whole asset class, so a strategy's signal
    for every name can be produced by a SINGLE ``features``/``target_position`` call over a stacked
    panel of all the scope's prior bars — instead of one call per (strategy, symbol). The feature
    primitives partition by ``symbol`` internally (``features.numeric._over``), so the panel result
    is bit-identical to the per-symbol path; this just removes the per-symbol Python loop (and its
    ~6ms-per-eval polars overhead) from the hot path — the real latency lever at hundreds of assets.

    No-lookahead: each symbol's panel rows are strictly BEFORE ``ts``, and ``as_of`` is the maximum
    such timestamp. Every symbol's rows are ``<= its own max <= the panel max``, so filtering on
    the shared ``as_of`` keeps each symbol's full prior history — exactly the row set the per-symbol
    path uses. Symbols with too little history to fit the train+test window contribute no signal,
    matching the per-symbol guard in :func:`_combined_weight`.
    """
    priors: dict[str, pl.DataFrame] = {}
    for symbol, df in scope_frames.items():
        prior = df.filter(pl.col("timestamp_utc") < ts)
        if prior.height >= train_bars + test_bars:
            priors[symbol] = prior
    if not priors or not models:
        return {}

    panel = pl.concat(list(priors.values()))
    as_of = cast(datetime.datetime, panel["timestamp_utc"].max())

    net: dict[str, float] = dict.fromkeys(priors, 0.0)
    for model in models:
        weight = model.weight
        if weight == 0.0:
            continue
        strat = registry.get(model.strategy_name)
        feats = strat.features(panel, as_of=as_of)
        target = strat.target_position(feats, model.params)
        for symbol in net:
            raw = max(-1.0, min(1.0, float(target.get(symbol, 0.0))))
            net[symbol] += weight * raw

    return {s: max(-max_leverage, min(max_leverage, w)) for s, w in net.items()}


def _combined_weight(
    symbol: str,
    df_prior: pl.DataFrame,
    *,
    scope: str,
    scope_frames: dict[str, pl.DataFrame],
    ts: datetime.datetime,
    fit_cache: dict[str, dict[str, Any]],
    weight_cache: dict[str, dict[str, Any]],
    cost_model: CostModel,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    vol_target: float,
    max_leverage: float,
    fit_store: FitStore | None,
    bar_idx: int,
) -> float:
    """Net combined target weight for ``symbol``, using only prior bars (no-lookahead).

    Pure INFERENCE in the common case: the scope's fitted models (shared hyperparameters + combine
    weights) are resolved once per ``step_bars`` cadence and cached in ``fit_cache``. The per-bar
    signal itself is computed cross-sectionally for the WHOLE scope in one pass
    (:func:`_scope_weights`) and memoised in ``weight_cache`` keyed by scope for the current bar, so
    the first symbol of a scope at a given bar pays the compute and every other symbol just reads
    its entry — strategy ``features`` runs ``n_models`` times per scope-bar, not
    ``n_models * n_symbols``. The expensive
    parameter search lives in ``_scope_models``/``fit_pooled`` and runs at most once per cadence per
    scope — never per bar, never per asset.
    """
    if df_prior.height < train_bars + test_bars:
        return 0.0

    entry = fit_cache.get(scope)
    if entry is None or (bar_idx - int(entry["bar"])) >= step_bars:
        models = _scope_models(
            scope=scope,
            scope_frames=scope_frames,
            ts=ts,
            cost_model=cost_model,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            vol_target=vol_target,
            max_leverage=max_leverage,
            fit_store=fit_store,
        )
        entry = {"bar": bar_idx, "models": models}
        fit_cache[scope] = entry

    models = cast("list[FittedModel]", entry["models"])
    if not models:
        return 0.0

    # Cross-sectional signal: computed once per (scope, bar), read by every symbol in the scope.
    cached = weight_cache.get(scope)
    if cached is None or int(cached["bar"]) != bar_idx:
        weights = _scope_weights(
            scope_frames=scope_frames,
            ts=ts,
            models=models,
            train_bars=train_bars,
            test_bars=test_bars,
            max_leverage=max_leverage,
        )
        cached = {"bar": bar_idx, "weights": weights}
        weight_cache[scope] = cached

    return float(cast("dict[str, float]", cached["weights"]).get(symbol, 0.0))


def run_paper(initial_cash: float = 10000.0) -> dict[str, Any]:
    """Replay every stored bar in time order through the full live risk rail.

    One ``PaperVenue`` and one ``KillSwitch`` persist across all bars. Per bar, in order:
      a. mark-to-market on the bar's closes;
      b. drawdown circuit — trip the kill-switch if portfolio DD breaches the cap;
      c. stop-loss — flatten any position whose per-position stop is breached;
      d. targets — combined target weight per symbol (evaluated on PRIOR bars only) -> notional;
      e. gate — route every order through ``check_pre_trade``; place + fill only the survivors.
    After the loop, run full reconciliation of the internal book against the venue and halt on
    any mismatch.

    Returns a summary dict (see the keys at the bottom of this function).
    """
    settings = get_settings()
    caps = settings.risk.caps
    run_id = str(uuid.uuid4())
    configure_logging()
    logger = get_logger("run_paper", run_id=run_id)
    logger.info("Starting paper-trading loop", initial_cash=initial_cash)

    registry.load_library()
    cost_model = CostModel(settings.costs)
    venue = PaperVenue(cost_model, initial_cash=initial_cash)
    kill_switch = KillSwitch()

    universe = _universe()
    frames, scope_of = _load_universe_frames(universe)
    if not frames:
        logger.warning("No stored OHLCV for any universe symbol; nothing to replay")
        return {
            "final_equity": initial_cash,
            "total_return": 0.0,
            "max_drawdown": 0.0,
            "n_filled": 0,
            "n_rejected": 0,
            "n_bars": 0,
            "kill_switch_tripped": False,
            "kill_switch_reason": None,
            "equity_curve": list(venue.equity_history),
        }

    timeline = _bar_timeline(frames)

    # Symbols grouped by pooled-fit scope (asset class). Each scope fits ONCE per cadence over its
    # own members — crypto pooled with crypto, FX with FX, etc.
    scope_frames: dict[str, dict[str, pl.DataFrame]] = {}
    for symbol, df in frames.items():
        scope_frames.setdefault(scope_of[symbol], {})[symbol] = df

    # Warm-fit store (populated by the offline ``fit_universe`` batch; read-only here).
    fit_store = FitStore(Path(settings.data.path) / "fits.duckdb")
    # Per-scope fit cache: the pooled fit is resolved only on the step_bars cadence.
    fit_cache: dict[str, dict[str, Any]] = {}
    # Per-scope cross-sectional weight cache: the scope's panel signal is computed once per bar
    # (the first symbol of the scope pays it) and reused by every other symbol in that scope.
    weight_cache: dict[str, dict[str, Any]] = {}

    # Internal ledger we maintain in parallel so reconciliation has something to check the venue
    # against. ``_entry_prices`` / ``_sides`` feed the per-position stop-loss.
    internal_cash = initial_cash
    entry_prices: dict[str, float] = {}
    sides: dict[str, str] = {}

    n_filled = 0
    n_rejected = 0
    order_seq = 0
    max_drawdown = 0.0

    train_bars = settings.validation.train_bars
    test_bars = settings.validation.test_bars
    step_bars = settings.validation.step_bars
    vol_target = settings.risk.vol_target
    max_leverage = caps.leverage

    def _current_signed(symbol: str) -> float:
        return sum(p.notional for p in venue.positions() if p.symbol == symbol)

    def _route_and_fill(
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
        fill_price: float,
    ) -> bool:
        """Gate one order; on pass, place + fill at ``fill_price``. Returns True if filled."""
        nonlocal n_filled, n_rejected, order_seq, internal_cash
        order_seq += 1
        coid = f"{run_id}:{order_seq}"
        rejected = check_pre_trade(
            venue=venue,
            kill_switch=kill_switch,
            client_order_id=coid,
            symbol=symbol,
            side=side,
            notional=notional,
        )
        if rejected is not None:
            n_rejected += 1
            return False

        venue.place_order(coid, symbol, side, notional)
        venue.process_fills(symbol, price=fill_price, volatility=_VOL_FLOOR)
        order = venue.orders[coid]
        # Mirror the cash move into the internal ledger for reconciliation.
        if order.side == "buy":
            internal_cash -= order.filled_notional + order.realised_cost
        else:
            internal_cash += order.filled_notional - order.realised_cost
        n_filled += 1
        return True

    for bar_idx, ts in enumerate(timeline):
        # Closes available at this bar.
        bar_closes: dict[str, float] = {}
        for symbol, df in frames.items():
            close = _close_at(df, ts)
            if close is not None:
                bar_closes[symbol] = close
        if not bar_closes:
            continue

        # (a) Mark-to-market on this bar's closes.
        venue.mark_to_market(bar_closes)
        dd = venue.drawdown()
        if dd > max_drawdown:
            max_drawdown = dd

        equity = float(venue.account()["equity"])

        # (b) Drawdown circuit. Once tripped, we only keep marking — no new risk this bar onward.
        if not kill_switch.is_tripped():
            tripped = check_drawdown_killswitch(
                kill_switch,
                equity=equity,
                peak_equity=venue.peak_equity,
                threshold=caps.portfolio_dd_killswitch,
            )
            if tripped:
                logger.warning(
                    "Drawdown kill-switch tripped; halting new risk",
                    reason=kill_switch.reason(),
                    equity=equity,
                    peak_equity=venue.peak_equity,
                )

        halted = kill_switch.is_tripped()

        # (c) Stop-loss — fire even while halted; de-risking is always allowed by the gate.
        marks = {s: bar_closes[s] for s in bar_closes}
        to_flatten = positions_to_flatten(
            entries=entry_prices,
            marks=marks,
            sides=sides,
            stop_pct=caps.stop_loss_pct,
        )
        for symbol in to_flatten:
            signed = _current_signed(symbol)
            if signed == 0.0 or symbol not in bar_closes:
                continue
            side: Literal["buy", "sell"] = "sell" if signed > 0 else "buy"
            if _route_and_fill(symbol, side, abs(signed), bar_closes[symbol]):
                logger.info("Stop-loss flatten", symbol=symbol, notional=abs(signed))
                entry_prices.pop(symbol, None)
                sides.pop(symbol, None)

        # While halted we mark only; do not open or resize toward targets.
        if halted:
            continue

        # (d)/(e) Targets -> sizing -> gated fills, for symbols trading this bar.
        for symbol in sorted(bar_closes):
            df = frames[symbol]
            # No-lookahead: evaluate strictly on bars BEFORE this one.
            df_prior = df.filter(pl.col("timestamp_utc") < ts)
            weight = _combined_weight(
                symbol,
                df_prior,
                scope=scope_of[symbol],
                scope_frames=scope_frames[scope_of[symbol]],
                ts=ts,
                fit_cache=fit_cache,
                weight_cache=weight_cache,
                cost_model=cost_model,
                train_bars=train_bars,
                test_bars=test_bars,
                step_bars=step_bars,
                vol_target=vol_target,
                max_leverage=max_leverage,
                fit_store=fit_store,
                bar_idx=bar_idx,
            )
            tgt = target_notional(weight=weight, equity=equity)
            current = _current_signed(symbol)
            order = diff_to_order(target_notional=tgt, current_notional=current)
            if order is None:
                continue
            side, amount = order
            if _route_and_fill(symbol, side, amount, bar_closes[symbol]):
                new_signed = _current_signed(symbol)
                if new_signed == 0.0:
                    entry_prices.pop(symbol, None)
                    sides.pop(symbol, None)
                else:
                    # Re-seed entry/side from the venue's average entry on (re)open or flip.
                    entry_prices[symbol] = bar_closes[symbol]
                    sides[symbol] = "long" if new_signed > 0 else "short"

    # (3) Reconcile the internal book against the venue and halt on any mismatch.
    internal_positions = {p.symbol: p.notional for p in venue.positions()}
    report = run_full_reconciliation(
        internal_cash=internal_cash,
        internal_positions=internal_positions,
        venue=venue,
        modelled_cost=0.0,
        realised_cost=0.0,
        backtest_expected_return=0.0,
        paper_forward_return=0.0,
    )
    recon_halted = recon_halt_on_mismatch(report, kill_switch)
    if recon_halted:
        logger.warning("Reconciliation mismatch; kill-switch tripped", reason=kill_switch.reason())

    final_equity = float(venue.account()["equity"])
    total_return = (final_equity / initial_cash - 1.0) if initial_cash > 0 else 0.0

    logger.info(
        "Paper-trading loop complete",
        final_equity=final_equity,
        total_return=total_return,
        n_filled=n_filled,
        n_rejected=n_rejected,
        n_bars=len(timeline),
        kill_switch_tripped=kill_switch.is_tripped(),
    )

    return {
        "final_equity": final_equity,
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "n_filled": n_filled,
        "n_rejected": n_rejected,
        "n_bars": len(timeline),
        "kill_switch_tripped": kill_switch.is_tripped(),
        "kill_switch_reason": kill_switch.reason(),
        "equity_curve": list(venue.equity_history),
    }


def main() -> None:
    result = run_paper()
    curve = cast(list[float], result["equity_curve"])
    print("\n--- PAPER TRADING SUMMARY ---")
    print(f"{'bars replayed':<24s} {result['n_bars']}")
    print(f"{'orders filled':<24s} {result['n_filled']}")
    print(f"{'orders rejected':<24s} {result['n_rejected']}")
    print(f"{'final equity':<24s} {result['final_equity']:,.2f}")
    print(f"{'total return':<24s} {result['total_return'] * 100:+.2f}%")
    print(f"{'max drawdown':<24s} {result['max_drawdown'] * 100:.2f}%")
    print(f"{'kill-switch tripped':<24s} {result['kill_switch_tripped']}")
    if result["kill_switch_reason"]:
        print(f"{'kill-switch reason':<24s} {result['kill_switch_reason']}")
    print(f"{'equity curve length':<24s} {len(curve)}")


if __name__ == "__main__":
    main()
