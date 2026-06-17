"""RSI exhaustion reversal — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_rsi
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class RSIReversalState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)
    gains: collections.deque[float] = dataclasses.field(default_factory=collections.deque)
    losses: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class RSIReversal(Strategy[RSIReversalState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="rsi_reversal",
            thesis=(
                "A run of one-sided order flow exhausts the pool of willing buyers (or sellers); "
                "once the marginal participant is gone, price snaps back. RSI measures how "
                "one-sided recent flow has been, so fading extreme RSI captures the short-horizon "
                "reversal that follows flow exhaustion — a behavioural-overreaction premium "
                "distinct from, and often anti-correlated with, trend strategies."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 14, "upper": 70.0, "lower": 30.0},
            param_ranges={"window": [7, 14, 21], "upper": [70.0, 80.0], "lower": [30.0, 20.0]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:
            data = calculate_rsi(data, window_days=w, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        upper = params.get("upper", self.meta.params["upper"])
        lower = params.get("lower", self.meta.params["lower"])
        col = f"rsi_{window}d"
        if features.is_empty() or col not in features.columns:
            return {}

        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            rsi = row[col]
            if rsi is None:
                targets[row["symbol"]] = 0.0
            elif rsi >= upper:
                targets[row["symbol"]] = -1.0  # overbought -> fade short
            elif rsi <= lower:
                targets[row["symbol"]] = 1.0  # oversold -> fade long
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> RSIReversalState:
        return RSIReversalState()

    def step(
        self, row: dict[str, Any], state: RSIReversalState, params: dict[str, Any]
    ) -> tuple[float, RSIReversalState]:
        window = params.get("window", self.meta.params["window"])
        upper = params.get("upper", self.meta.params["upper"])
        lower = params.get("lower", self.meta.params["lower"])
        close = row["close"]

        if len(state.closes) > 0:
            delta = close - state.closes[-1]
            gain = delta if delta > 0 else 0.0
            loss = -delta if delta < 0 else 0.0
            state.gains.append(gain)
            state.losses.append(loss)

        state.closes.append(close)

        if len(state.closes) > window + 1:
            state.closes.popleft()
        if len(state.gains) > window:
            state.gains.popleft()
            state.losses.popleft()

        weight = 0.0
        if len(state.gains) == window:
            avg_gain = sum(state.gains) / window
            avg_loss = sum(state.losses) / window

            if avg_loss == 0:
                rsi = 100.0
            else:
                rs = avg_gain / avg_loss
                rsi = 100.0 - (100.0 / (1.0 + rs))

            if rsi >= upper:
                weight = -1.0
            elif rsi <= lower:
                weight = 1.0

        return apply_worldview_to_step_weight(weight, row), state
