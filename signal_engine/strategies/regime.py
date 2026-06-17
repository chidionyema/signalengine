from __future__ import annotations

import datetime
from typing import Any, TypeVar

import polars as pl

from signal_engine.strategies.base import Strategy, StrategyMeta

StateT = TypeVar("StateT")


class RegimeSwitchingStrategy:
    """
    Elite Strategy Wrapper: Switching hyperparameters based on Market Regime.
    
    This wrapper allows a single strategy to have different optimal parameters
    for RISK_ON vs RISK_OFF environments, addressing the user's requirement
    for regime-conditional fitting.
    """

    def __init__(self, base_strategy: Strategy[StateT]):
        self.base = base_strategy
        # Use base meta but update name/thesis to reflect regime awareness
        self.meta = StrategyMeta(
            name=f"regime_{base_strategy.meta.name}",
            thesis=f"{base_strategy.meta.thesis} (Regime-Conditional Parameters)",
            asset_classes=base_strategy.meta.asset_classes,
            frequency=base_strategy.meta.frequency,
            params=base_strategy.meta.params,
            param_ranges=base_strategy.meta.param_ranges,
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        """Calculate base features plus structural market regime."""
        # Ensure we have the market_regime feature
        from signal_engine.features.numeric import calculate_market_regime
        df = self.base.features(data, as_of)
        if "market_regime" not in df.columns:
            df = calculate_market_regime(df, as_of)
        return df

    def target_position(
        self, features: pl.DataFrame, params: dict[str, Any]
    ) -> dict[str, float]:
        """
        Dispatches to base strategy using regime-specific parameters.
        `params` is expected to be a nested dict: {'RISK_ON': {...}, 'RISK_OFF': {...}}
        """
        if features.is_empty():
            return {}
            
        # Get the current regime from the last row
        current_regime = features.row(-1, named=True).get("market_regime", "RISK_ON")
        
        # Select the appropriate parameter set
        regime_params = params.get(current_regime, params)
        if not isinstance(regime_params, dict) or set(
            regime_params.keys()
        ).isdisjoint(self.base.meta.params.keys()):
            # Fallback to global params if regime-specific ones aren't provided correctly
            regime_params = params
            
        return self.base.target_position(features, regime_params)

    def initial_state(self) -> StateT:
        return self.base.initial_state()

    def step(
        self, row: dict[str, Any], state: StateT, params: dict[str, Any]
    ) -> tuple[float, StateT]:
        """
        Processes a single row using regime-specific parameters.
        """
        current_regime = row.get("market_regime", row.get("wv_regime", "RISK_ON"))
        
        regime_params = params.get(current_regime, params)
        if not isinstance(regime_params, dict) or set(
            regime_params.keys()
        ).isdisjoint(self.base.meta.params.keys()):
            regime_params = params
            
        return self.base.step(row, state, regime_params)
