"""Donchian-channel breakout (trend-initiation) — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_donchian_breakout
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class DonchianBreakoutState:
    highs: collections.deque[float] = dataclasses.field(default_factory=collections.deque)
    lows: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class DonchianBreakout(Strategy[DonchianBreakoutState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="donchian_breakout",
            thesis=(
                "A move beyond an established trading range marks the point where new information "
                "forces repricing and constrained participants (stops, margin, mandate limits) are "
                "compelled to act in the breakout's direction. That forced flow produces "
                "persistent follow-through, so a breakout from a multi-week channel captures the "
                "early leg of a new trend — a structural/behavioural premium distinct from slow "
                "time-series momentum."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 20},
            param_ranges={"window": [20, 40, 55]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:
            data = calculate_donchian_breakout(data, window_days=w, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        hi, lo = f"donchian_high_{window}d", f"donchian_low_{window}d"
        if features.is_empty() or hi not in features.columns:
            return {}

        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            close, high, low = row["close"], row[hi], row[lo]
            if high is None or low is None:
                targets[row["symbol"]] = 0.0
            elif close > high:
                targets[row["symbol"]] = 1.0
            elif close < low:
                targets[row["symbol"]] = -1.0
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> DonchianBreakoutState:
        return DonchianBreakoutState()

    def step(
        self, row: dict[str, Any], state: DonchianBreakoutState, params: dict[str, Any]
    ) -> tuple[float, DonchianBreakoutState]:
        window = params.get("window", self.meta.params["window"])
        close, high, low = row["close"], row["high"], row["low"]

        weight = 0.0
        if len(state.highs) == window:
            donchian_high = max(state.highs)
            donchian_low = min(state.lows)
            if close > donchian_high:
                weight = 1.0
            elif close < donchian_low:
                weight = -1.0

        state.highs.append(high)
        state.lows.append(low)
        if len(state.highs) > window:
            state.highs.popleft()
            state.lows.popleft()

        return apply_worldview_to_step_weight(weight, row), state
