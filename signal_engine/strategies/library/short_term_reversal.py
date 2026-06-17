"""Short-horizon return reversal — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_momentum
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class ShortTermReversalState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class ShortTermReversal(Strategy[ShortTermReversalState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="short_term_reversal",
            thesis=(
                "At very short horizons (1-5 days), price moves tend to reverse because "
                "liquidity providers are compensated for absorbing order-flow imbalances "
                "and retail flow overreacts to recent news. The reversal premium is the "
                "mirror image of multi-week momentum and dominates at intraday-to-weekly "
                "horizons, where the slow information-diffusion story that powers momentum "
                "has not had time to play out. It is the natural hedge in a basket of "
                "slower trend strategies and earns its keep as a diversifier even when its "
                "solo Sharpe is modest, because its returns are negatively correlated with "
                "trend strategies during regime transitions."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"lookback": 3},
            param_ranges={"lookback": [1, 2, 3, 5]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for lb in self.meta.param_ranges["lookback"]:
            data = calculate_momentum(data, lookback_days=lb, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        lookback = params.get("lookback", self.meta.params["lookback"])
        col = f"momentum_{lookback}d"
        if features.is_empty() or col not in features.columns:
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        # Scale: a 5% (0.05) one-day move gives weight 1.0; a 1% move gives 0.2. The
        # constant 20 is calibrated for daily-crypto volatility — it makes strong
        # reversals size up to the protocol's [-1, 1] bounds without amplifying noise.
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            m = row[col]
            if m is None:
                targets[row["symbol"]] = 0.0
            else:
                weight = max(-1.0, min(1.0, -m * 20.0))
                targets[row["symbol"]] = weight
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> ShortTermReversalState:
        return ShortTermReversalState()

    def step(
        self, row: dict[str, Any], state: ShortTermReversalState, params: dict[str, Any]
    ) -> tuple[float, ShortTermReversalState]:
        lookback = params.get("lookback", self.meta.params["lookback"])
        close = row["close"]

        state.closes.append(close)
        if len(state.closes) > lookback + 1:
            state.closes.popleft()

        weight = 0.0
        if len(state.closes) == lookback + 1:
            m = close / state.closes[0] - 1.0
            weight = max(-1.0, min(1.0, -m * 20.0))

        return apply_worldview_to_step_weight(weight, row), state
