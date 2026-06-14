from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel

from signal_engine.costs.cost_model import CostModel
from signal_engine.strategies.base import Strategy
from signal_engine.validation.metrics import compute_metrics


class WFResult(BaseModel):
    params: dict[str, Any]
    oos_returns: list[float]  # Stitched out-of-sample returns
    oos_metrics: dict[str, float]
    is_metrics_by_fold: list[dict[str, float]]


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
    df = data.sort("timestamp_utc")
    n_samples = len(df)

    if n_samples <= train_bars:
        return WFResult(
            params=params,
            oos_returns=[],
            oos_metrics={"sharpe": 0.0, "hit_rate": 0.0, "max_dd": 0.0, "n_trades": 0.0},
            is_metrics_by_fold=[],
        )

    all_oos_returns = []
    all_oos_costs = []
    is_metrics_by_fold = []

    # Calculate returns for the entire dataset upfront: return at t is (close_t / close_{t-1}) - 1
    # This represents the return if holding the asset from t-1 to t
    df = df.with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("asset_return")
    )
    
    # Pre-calculate realized volatility for slippage cost (using a proxy e.g. 30d rolling)
    df = df.with_columns(
        pl.col("asset_return").rolling_std(window_size=30).fill_null(0.02).alias("volatility")
    )

    # Walk-forward loop
    for i in range(train_bars, n_samples, step_bars):
        test_start = i
        test_end = min(n_samples, i + test_bars)

        # In a real system, we'd optimize/train on train_df. 
        # Here we just use the provided params.
        
        # OOS simulation
        test_df = df.slice(test_start, test_end - test_start)
        
        # We need the previous day's signal to trade today.
        # Since `target_position` in ts_momentum.py expects the dataframe up to t
        # to output target for t.
        
        # We iterate over the test window row by row to simulate point-in-time
        # We could vectorize this if target_position supported it, but protocol
        # says it returns dict[symbol, float] for the latest row.
        
        oos_rets_fold = []
        oos_costs_fold = []
        
        current_weights: dict[str, float] = {}

        for row_idx in range(len(test_df)):
            # The current bar in the test set
            current_bar = test_df.row(row_idx, named=True)
            symbol = current_bar["symbol"]
            
            # The exact index in the main dataframe
            global_idx = test_start + row_idx
            
            # Features available up to the PREVIOUS bar (t-1) generate the weight for holding over t
            # because we can't lookahead into today's close to decide today's return.
            features_up_to_prev = df.slice(0, global_idx)
            
            # Target position generated at end of t-1
            target_weights = strategy.target_position(features_up_to_prev, params)
            target_weight = target_weights.get(symbol, 0.0)
            
            prev_weight = current_weights.get(symbol, 0.0)
            trade_weight = target_weight - prev_weight
            
            # Calculate cost of trading at the current bar's price
            cost_total = 0.0
            if abs(trade_weight) > 0:
                cost_bd = cost_model.cost(
                    notional=trade_weight * 1000.0,  # dummy notional for cost scaling
                    side="buy" if trade_weight > 0 else "sell",
                    price=current_bar["close"],
                    volatility=current_bar["volatility"],
                    adv=current_bar.get("volume", 1000000.0) * current_bar["close"]
                )
                # Cost in fraction of capital (assuming 1000 capital)
                cost_total = cost_bd.total / 1000.0
            
            # Return for this bar = weight_at_start_of_bar * asset_return
            asset_ret = current_bar["asset_return"]
            if asset_ret is None:
                asset_ret = 0.0
                
            strat_ret = target_weight * asset_ret
            
            oos_rets_fold.append(strat_ret)
            oos_costs_fold.append(cost_total)
            
            current_weights[symbol] = target_weight
            
        all_oos_returns.extend(oos_rets_fold)
        all_oos_costs.extend(oos_costs_fold)
        is_metrics_by_fold.append({"sharpe": 0.0}) # Dummy IS for M1
        
    metrics = compute_metrics(np.array(all_oos_returns), np.array(all_oos_costs))

    return WFResult(
        params=params,
        oos_returns=all_oos_returns,
        oos_metrics=metrics,
        is_metrics_by_fold=is_metrics_by_fold,
    )
