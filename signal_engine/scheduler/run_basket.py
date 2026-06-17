"""Basket orchestration (C9, spec Part 9 + Part 15).

Loops the whole registry of strategies across the full universe, combines them with the
existing correlation-aware combiner (`portfolio.risk.correlation_combine`), and emits one
Signal per instrument. Replaces the single-symbol path in `run_m1.py` (which stays as
the proven M1 reference).

Determinism boundary: this module is plain code. Strategies come from the registry
(`@register`-decorated, all deterministic). The combine is deterministic. The cost
model is deterministic. The only "live" data is `read_ohlcv` and `ingest_*` — both
write deterministic OHLCV rows. Net-of-cost only.
"""

from __future__ import annotations

import datetime
import uuid
from typing import Any, Literal, cast

import numpy as np

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel

# yfinance and ccxt imports are deferred to first use inside ingest functions.
# Only _universe() and _sweep_params() are needed at import time.
from signal_engine.data.store import read_ohlcv
from signal_engine.obs.logging import configure_logging, get_logger
from signal_engine.portfolio.risk import correlation_combine
from signal_engine.signals.output import Signal, TrackRecord
from signal_engine.strategies import registry
from signal_engine.validation.deflated_sharpe import (
    deflated_sharpe_ratio,
)
from signal_engine.validation.metrics import ANN_FACTOR
from signal_engine.validation.trial_log import log_trial
from signal_engine.validation.walkforward import walk_forward

_ANN = float(ANN_FACTOR)


def _ingest(symbol: str, asset_class: str) -> None:
    # Deferred imports: yfinance (~2s) and ccxt (~1s) are not needed at module load.
    if asset_class == "crypto":
        from signal_engine.data.ingest.ccxt_crypto import ingest_binance_ohlcv

        ingest_binance_ohlcv(symbol, timeframe="1d", start_date="2021-01-01T00:00:00Z")
    elif asset_class == "us_equities":
        from signal_engine.data.ingest.yfinance_equities import ingest_yfinance_ohlcv

        ingest_yfinance_ohlcv(symbol)
    elif asset_class == "forex":
        from signal_engine.data.ingest.yfinance_macro import ingest_yfinance_forex

        ingest_yfinance_forex(symbol)
    elif asset_class == "commodities":
        from signal_engine.data.ingest.yfinance_macro import ingest_yfinance_commodities

        ingest_yfinance_commodities(symbol)
    else:
        raise ValueError(f"unknown asset_class {asset_class!r}")


def _universe() -> list[tuple[str, str]]:
    s = get_settings()
    out: list[tuple[str, str]] = [(x, s.universe.start_with) for x in s.universe.instruments]
    out.extend((x, "us_equities") for x in s.universe.equities)
    out.extend((x, "forex") for x in s.universe.forex)
    out.extend((x, "commodities") for x in s.universe.commodities)
    return out


def _sweep_params(param_ranges: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not param_ranges:
        return [{}]
    keys = sorted(param_ranges)
    grids: list[dict[str, Any]] = [{}]
    for k in keys:
        new_grids: list[dict[str, Any]] = []
        for g in grids:
            for v in param_ranges[k]:
                ng = dict(g)
                ng[k] = v
                new_grids.append(ng)
        grids = new_grids
    return grids


def _evaluate_strategies(
    symbol: str,
    asset_class: str,
    as_of: datetime.datetime,
    cost_model: CostModel,
    train_bars: int,
    test_bars: int,
    step_bars: int,
) -> dict[str, dict[str, Any]]:
    """Per (symbol, strategy) build the net OOS series and the latest raw_weight.

    Returns {strategy_name: {"returns": [...], "params": {...}, "raw_weight": float}}.
    """
    # No-lookahead (C9-D4): the store may hold rows newer than this run's as_of
    # (e.g. another instrument ingested further). Filter to as_of so a future row
    # can never influence a past decision.
    df = read_ohlcv(symbol, as_of=as_of)
    if df.is_empty():
        return {}

    if len(df) > train_bars + test_bars:
        df = df.slice(0, len(df) - test_bars)

    out: dict[str, dict[str, Any]] = {}
    for strat in registry.instantiate_all(family=None):
        best: dict[str, Any] | None = None
        best_score = -float("inf")
        
        # Pillar C: Track all trial results to compute DSR
        all_scores: list[float] = []

        for params in _sweep_params(strat.meta.param_ranges):
            wf = walk_forward(
                strategy=strat,
                data=df,
                cost_model=cost_model,
                params=params,
                train_bars=train_bars,
                test_bars=test_bars,
                step_bars=step_bars,
            )
            if len(wf.oos_returns) == 0:
                continue
            
            score = float(wf.oos_metrics.get("sharpe", 0.0))
            all_scores.append(score)
            log_trial("basket", strat.meta.name, params, "sharpe", score, None)
            
            if score > best_score:
                best_score = score
                best = {
                    "returns": wf.oos_returns, 
                    "params": params,
                    "raw_sharpe": score,
                    "skew": wf.oos_metrics.get("skew", 0.0),
                    "kurtosis": wf.oos_metrics.get("kurtosis", 3.0),
                    "n_samples": len(wf.oos_returns),
                }

        if best is None:
            continue

        # Pillar C: Compute True Deflated Sharpe Ratio (DSR)
        n_trials = len(all_scores)
        variance_trials = float(np.var(all_scores)) if n_trials > 1 else 0.0
        
        dsr = deflated_sharpe_ratio(
            observed_sharpe=best["raw_sharpe"],
            n_trials=n_trials,
            variance_trials=variance_trials,
            skew=best["skew"],
            kurtosis=best["kurtosis"],
            n_samples=best["n_samples"],
        )
        best["deflated_sharpe"] = dsr

        feats = strat.features(df, as_of=as_of)
        target = strat.target_position(feats, best["params"])
        raw_weight = float(target.get(symbol, 0.0))
        raw_weight = max(-1.0, min(1.0, raw_weight))
        best["raw_weight"] = raw_weight
        best["strategy"] = strat
        out[strat.meta.name] = best

    return out


def _combine_weights(strategy_returns: dict[str, list[float]]) -> dict[str, float]:
    if not strategy_returns:
        return {}
    s = get_settings()
    res = correlation_combine(
        strategy_returns,
        target_vol=s.risk.vol_target,
        max_leverage=s.risk.caps.leverage,
        dup_threshold=0.95,
    )
    return res.weights


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    cum = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max) / running_max
    return float(np.min(dd))


def _emit_signal(
    symbol: str,
    strategy_results: dict[str, dict[str, Any]],
    combined: dict[str, float],
) -> Signal | None:
    if not combined:
        return None
    net = sum(
        combined[n] * strategy_results[n]["raw_weight"]
        for n in combined
        if n in strategy_results
    )
    net = max(-1.0, min(1.0, net))
    direction = 1 if net > 0 else (-1 if net < 0 else 0)

    # Pick the strategy with the largest |weight| in the combine for the provenance
    # track record. The OOS series is the best-param series from the walk-forward.
    best_name = max(combined, key=lambda k: abs(combined[k]))
    best_strat_res = strategy_results[best_name]
    rets = np.array(best_strat_res["returns"])
    if len(rets) < 2:
        return None
    
    tr = TrackRecord(
        out_of_sample_sharpe_deflated=float(best_strat_res["deflated_sharpe"]),
        hit_rate=float((rets > 0).mean()),
        max_dd=_max_drawdown(rets),
        n_trades=int(len(rets)),
        since=datetime.datetime.now(datetime.UTC),
    )
    return Signal(
        instrument=symbol,
        direction=cast(Literal[-1, 0, 1], direction),
        size=0.0,
        horizon="1d",
        strategy=f"basket:{best_name}",
        thesis=f"Basket combine over {len(combined)} strategies; net_weight={net:.3f}",
        track_record=tr,
        confidence=min(1.0, abs(net)),
        costs_assumed=0.0,
        generated_at=datetime.datetime.now(datetime.UTC),
        status="experimental",
    )


def run_basket() -> list[Signal]:
    settings = get_settings()
    run_id = str(uuid.uuid4())
    configure_logging()
    logger = get_logger("run_basket", run_id=run_id)
    logger.info("Starting C9 basket run")

    cost_model = CostModel(settings.costs)
    signals: list[Signal] = []
    universe = _universe()

    for symbol, asset_class in universe:
        logger.info("Ingesting", symbol=symbol, asset_class=asset_class)
        try:
            _ingest(symbol, asset_class)
        except Exception as e:  # network failure → fall back to cached data
            logger.warning("Ingest failed; using cache", error=str(e))

        df = read_ohlcv(symbol)
        if df.is_empty():
            logger.warning("No data; skipping", symbol=symbol)
            continue

        as_of = cast(datetime.datetime, df["timestamp_utc"].max())
        results = _evaluate_strategies(
            symbol, asset_class, as_of, cost_model,
            settings.validation.train_bars,
            settings.validation.test_bars,
            settings.validation.step_bars,
        )
        if not results:
            logger.warning("No strategy result", symbol=symbol)
            continue

        combined = _combine_weights({n: r["returns"] for n, r in results.items()})
        if not combined:
            logger.warning("Combine produced no weights", symbol=symbol)
            continue

        sig = _emit_signal(symbol, results, combined)
        if sig is not None:
            signals.append(sig)
            logger.info("Emitted signal", symbol=symbol, direction=sig.direction)

    logger.info("Basket complete", n_signals=len(signals))
    return signals


def main() -> None:
    signals = run_basket()
    print(f"\n--- BASKET ({len(signals)} signals) ---")
    for s in signals:
        print(
            f"{s.instrument:>12s}  dir={s.direction:+d}  "
            f"status={s.status}  strategy={s.strategy}"
        )


if __name__ == "__main__":
    main()
