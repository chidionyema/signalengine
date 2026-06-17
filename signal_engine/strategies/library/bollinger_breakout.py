"""Bollinger-style z-score breakout (sign-flipped mirror of mean-reversion) — technical family."""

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
class BollingerBreakoutState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class BollingerBreakout(Strategy[BollingerBreakoutState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="bollinger_breakout",
            thesis=(
                "At small deviations from the rolling mean, prices tend to mean-revert "
                "(the basis of the mean_reversion strategy). But a close far beyond the "
                "volatility band — a large |z| — is a different regime: it signals a "
                "genuine breakout on expanding range, not noise that liquidity providers "
                "can fade. Trading with the move past a high threshold captures the "
                "right tail of structural breaks where the trend has institutional flow "
                "behind it. This is intentionally the sign-flipped mirror of "
                "mean_reversion — the two are designed to diversify each other in a "
                "portfolio because they are profitable in opposite volatility regimes "
                "(the fade premium lives in small moves, the breakout premium in large "
                "ones)."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 20, "threshold": 2.0},
            param_ranges={"window": [20], "threshold": [1.5, 2.0, 2.5, 3.0]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:
            data = calculate_zscore(data, window_days=w, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        threshold = params.get("threshold", self.meta.params["threshold"])
        col = f"zscore_{window}d"
        if features.is_empty() or col not in features.columns:
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            z = row[col]
            if z is None:
                targets[row["symbol"]] = 0.0
            elif z > threshold:
                targets[row["symbol"]] = 1.0
            elif z < -threshold:
                targets[row["symbol"]] = -1.0
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> BollingerBreakoutState:
        return BollingerBreakoutState()

    def step(
        self, row: dict[str, Any], state: BollingerBreakoutState, params: dict[str, Any]
    ) -> tuple[float, BollingerBreakoutState]:
        window = params.get("window", self.meta.params["window"])
        threshold = params.get("threshold", self.meta.params["threshold"])
        close = row["close"]
        state.closes.append(close)
        if len(state.closes) > window:
            state.closes.popleft()

        weight = 0.0
        if len(state.closes) == window:
            mean = sum(state.closes) / window
            # Standard deviation typically uses n-1 for sample in pandas/polars default
            variance = (
                sum((x - mean) ** 2 for x in state.closes) / (window - 1) if window > 1 else 0
            )
            std = math.sqrt(variance)
            if std > 0:
                z = (close - mean) / std
                if z > threshold:
                    weight = 1.0
                elif z < -threshold:
                    weight = -1.0

        return apply_worldview_to_step_weight(weight, row), state
