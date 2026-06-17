"""MA-crossover trend with deadband — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_ma_crossover
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class MASlopeState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class MASlope(Strategy[MASlopeState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="ma_slope",
            thesis=(
                "Trend persistence comes from gradual information diffusion and slow "
                "re-pricing of consensus views; a sustained fast-over-slow moving-average "
                "spread beyond a small deadband marks an established trend worth "
                "following. The deadband is the difference between this and a raw MA "
                "crossover: it filters the chop of flat markets where the spread "
                "oscillates around zero and produces a stream of losing round-trip "
                "trades, concentrating exposure on the periods when the spread is "
                "genuinely informative. Sizing to the sign of the spread is crude but "
                "robust — a real edge here is a sign edge, not a magnitude edge, because "
                "the spread is already a normalise-by-close ratio."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"fast": 20, "slow": 50, "deadband": 0.005},
            param_ranges={
                "fast": [20],
                "slow": [50, 100],
                "deadband": [0.002, 0.005, 0.01],
            },
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for f in self.meta.param_ranges["fast"]:
            for s in self.meta.param_ranges["slow"]:
                data = calculate_ma_crossover(data, fast_days=f, slow_days=s, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        deadband = params.get("deadband", self.meta.params["deadband"])
        col = f"ma_cross_{f}_{s}"
        if features.is_empty() or col not in features.columns:
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            spread = row[col]
            if spread is None or abs(spread) <= deadband:
                targets[row["symbol"]] = 0.0
            elif spread > 0:
                targets[row["symbol"]] = 1.0
            else:
                targets[row["symbol"]] = -1.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> MASlopeState:
        return MASlopeState()

    def step(
        self, row: dict[str, Any], state: MASlopeState, params: dict[str, Any]
    ) -> tuple[float, MASlopeState]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        deadband = params.get("deadband", self.meta.params["deadband"])
        max_lb = max(f, s)

        state.closes.append(row["close"])
        if len(state.closes) > max_lb:
            state.closes.popleft()

        weight = 0.0
        if len(state.closes) == max_lb:
            fast_ma = sum(list(state.closes)[-f:]) / f
            slow_ma = sum(list(state.closes)[-s:]) / s
            spread = (fast_ma - slow_ma) / state.closes[-1]
            if abs(spread) <= deadband:
                weight = 0.0
            elif spread > 0:
                weight = 1.0
            else:
                weight = -1.0

        return apply_worldview_to_step_weight(weight, row), state
