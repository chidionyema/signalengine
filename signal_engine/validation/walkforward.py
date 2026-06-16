from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel

from signal_engine.costs.cost_model import CostModel
from signal_engine.strategies.base import Strategy
from signal_engine.validation.metrics import compute_metrics


class WFResult(BaseModel):
    params: dict[str, Any]
    oos_returns: list[float]  # Stitched out-of-sample STRATEGY returns (gross)
    oos_costs: list[float]  # Stitched out-of-sample per-bar costs (fraction of capital)
    oos_market_returns: list[float]  # Aligned market (asset) returns for regime analysis
    oos_metrics: dict[str, float]
    is_metrics_by_fold: list[dict[str, float]]


def prepare_returns(data: pl.DataFrame) -> pl.DataFrame:
    """Add the per-bar asset return and a rolling-vol proxy used for cost scaling.

    Shared by walk-forward and CPCV so both surfaces simulate identically. `asset_return` at
    t is (close_t / close_{t-1}) - 1 — the return earned holding from t-1 into t.
    """
    df = data.sort("timestamp_utc")
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("asset_return")
    )
    df = df.with_columns(
        pl.col("asset_return").rolling_std(window_size=30).fill_null(0.02).alias("volatility")
    )
    return df


def simulate_segment(
    df: pl.DataFrame,
    strategy: Strategy,
    cost_model: CostModel,
    params: dict[str, Any],
    start: int,
    end: int,
    simulated_notional: float = 100000.0,
) -> tuple[list[float], list[float], list[float]]:
    """Point-in-time OOS simulation over the half-open bar range [start, end).

    Optimized (Phase 4): Features are computed ONCE for the entire segment to avoid O(N^2)
    complexity. No-lookahead is preserved by using the strategy's own causal primitives.
    """
    if start >= end:
        return [], [], []

    # 1. Vectorized feature computation for the entire segment.
    # We pass the full history up to (end-1) to the strategy's features method.
    # The strategies in the library are built with causal (trailing) primitives.
    full_history = df.slice(0, end)
    as_of_last = df.row(end - 1, named=True)["timestamp_utc"]

    # We call features() once. It returns a frame with all indicator columns.
    computed_features = strategy.features(full_history, as_of=as_of_last)

    strat_returns: list[float] = []
    costs: list[float] = []
    market_returns: list[float] = []

    # We need the target weights for every bar in [start, end).
    # target_position() usually takes the latest row, but we can call it on the segment.
    # However, target_position's contract in most strategies is to look at the 'last' row.
    # So we still need to loop, but we loop over the already-computed feature frame.

    current_weights: dict[str, float] = {}

    for global_idx in range(start, end):
        current_bar = computed_features.row(global_idx, named=True)
        symbol = current_bar["symbol"]

        if global_idx == 0:
            target_weight = 0.0
        else:
            # P0 Rule: The weight held over bar T is decided by features at bar T-1.
            # We slice the computed features up to the PREVIOUS bar.
            features_at_t_minus_1 = computed_features.slice(0, global_idx)
            target_weights = strategy.target_position(features_at_t_minus_1, params)
            target_weight = target_weights.get(symbol, 0.0)

        prev_weight = current_weights.get(symbol, 0.0)
        trade_weight = target_weight - prev_weight

        cost_total = 0.0
        if abs(trade_weight) > 0:
            # volatility and asset_return are already in the frame from prepare_returns
            cost_bd = cost_model.cost(
                notional=trade_weight * simulated_notional,
                side="buy" if trade_weight > 0 else "sell",
                price=current_bar["close"],
                volatility=current_bar["volatility"],
                adv=current_bar.get("volume", 1000000.0) * current_bar["close"],
            )
            # Normalise the absolute cost back to a fractional return cost
            cost_total = cost_bd.total / simulated_notional

        asset_ret = current_bar["asset_return"] or 0.0
        strat_returns.append(target_weight * asset_ret)
        costs.append(cost_total)
        market_returns.append(asset_ret)
        current_weights[symbol] = target_weight

    return strat_returns, costs, market_returns


def walk_forward(
    strategy: Strategy,
    data: pl.DataFrame,
    cost_model: CostModel,
    params: dict[str, Any],
    train_bars: int,
    test_bars: int,
    step_bars: int,
) -> WFResult:
    """
    Perform Walk-Forward validation for a single set of parameters.
    The returned performance is based ONLY on stitched OOS test segments.
    """
    df = prepare_returns(data)
    n_samples = len(df)

    if n_samples <= train_bars:
        return WFResult(
            params=params,
            oos_returns=[],
            oos_costs=[],
            oos_market_returns=[],
            oos_metrics={"sharpe": 0.0, "hit_rate": 0.0, "max_dd": 0.0, "n_trades": 0.0},
            is_metrics_by_fold=[],
        )

    all_oos_returns: list[float] = []
    all_oos_costs: list[float] = []
    all_oos_market: list[float] = []
    is_metrics_by_fold: list[dict[str, float]] = []

    for i in range(train_bars, n_samples, step_bars):
        test_start = i
        test_end = min(n_samples, i + test_bars)

        rets, costs, mkt = simulate_segment(
            df, strategy, cost_model, params, test_start, test_end
        )
        all_oos_returns.extend(rets)
        all_oos_costs.extend(costs)
        all_oos_market.extend(mkt)
        is_metrics_by_fold.append({"sharpe": 0.0})  # Dummy IS for M1

    metrics = compute_metrics(np.array(all_oos_returns), np.array(all_oos_costs))

    return WFResult(
        params=params,
        oos_returns=all_oos_returns,
        oos_costs=all_oos_costs,
        oos_market_returns=all_oos_market,
        oos_metrics=metrics,
        is_metrics_by_fold=is_metrics_by_fold,
    )
