"""Short-horizon mean-reversion (z-score fade) — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import math
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_zscore
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class MeanReversionState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class MeanReversion(Strategy[MeanReversionState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="mean_reversion",
            thesis=(
                "Short-term price moves overshoot fair value because liquidity providers demand "
                "compensation and retail flow overreacts to recent moves. Prices stretched far "
                "from a trailing mean tend to revert; fading the stretch harvests the liquidity/"
                "overreaction premium. The edge is strongest at short horizons and decays as the "
                "move is recognised — the opposite regime to momentum, which is why the two "
                "diversify."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 20, "entry_z": 1.5},
            param_ranges={"window": [10, 20, 30], "entry_z": [1.0, 1.5, 2.0]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:
            data = calculate_zscore(data, window_days=w, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        entry_z = params.get("entry_z", self.meta.params["entry_z"])
        col = f"zscore_{window}d"
        if features.is_empty() or col not in features.columns:
            return {}

        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            z = row[col]
            if z is None or abs(z) < entry_z:
                targets[row["symbol"]] = 0.0
            else:
                # Fade: short when stretched up (z>0), long when stretched down (z<0).
                targets[row["symbol"]] = max(-1.0, min(1.0, -z / (2.0 * entry_z)))
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> MeanReversionState:
        return MeanReversionState()

    def step(
        self, row: dict[str, Any], state: MeanReversionState, params: dict[str, Any]
    ) -> tuple[float, MeanReversionState]:
        window = params.get("window", self.meta.params["window"])
        entry_z = params.get("entry_z", self.meta.params["entry_z"])
        close = row["close"]

        state.closes.append(close)
        if len(state.closes) > window:
            state.closes.popleft()

        weight = 0.0
        if len(state.closes) == window:
            mean = sum(state.closes) / window
            variance = (
                sum((x - mean) ** 2 for x in state.closes) / (window - 1) if window > 1 else 0
            )
            std = math.sqrt(variance)
            if std > 0:
                z = (close - mean) / std
                if abs(z) >= entry_z:
                    weight = max(-1.0, min(1.0, -z / (2.0 * entry_z)))

        return apply_worldview_to_step_weight(weight, row), state
