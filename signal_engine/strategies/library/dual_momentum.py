"""Dual-horizon momentum (agreement filter) — technical family."""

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
class DualMomentumState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class DualMomentum(Strategy[DualMomentumState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="dual_momentum",
            thesis=(
                "Requiring agreement between a short and a long momentum horizon filters "
                "whipsaw trades that single-horizon momentum captures by chance. A move "
                "that persists across both windows reflects genuine under-reaction to a "
                "durable information flow, not a transient bounce; the AND filter isolates "
                "the persistent component and avoids paying transaction costs on noise. The "
                "edge is stronger than single-horizon momentum precisely because the two "
                "horizons disagree on most short-term moves, so the filter is a real "
                "selection effect, not a tautology. Sizing stays binary because the thesis "
                "is about persistence, not magnitude."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"lookback_a": 30, "lookback_b": 90},
            param_ranges={
                "lookback_a": [30, 60],
                "lookback_b": [60, 90, 120],
            },
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for a in self.meta.param_ranges["lookback_a"]:
            data = calculate_momentum(data, lookback_days=a, as_of=as_of)
        for b in self.meta.param_ranges["lookback_b"]:
            data = calculate_momentum(data, lookback_days=b, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        a = params.get("lookback_a", self.meta.params["lookback_a"])
        b = params.get("lookback_b", self.meta.params["lookback_b"])
        col_a = f"momentum_{a}d"
        col_b = f"momentum_{b}d"
        if features.is_empty() or col_a not in features.columns or col_b not in features.columns:
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            ma = row[col_a]
            mb = row[col_b]
            if ma is None or mb is None:
                targets[row["symbol"]] = 0.0
            elif ma > 0 and mb > 0:
                targets[row["symbol"]] = 1.0
            elif ma < 0 and mb < 0:
                targets[row["symbol"]] = -1.0
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> DualMomentumState:
        return DualMomentumState()

    def step(
        self, row: dict[str, Any], state: DualMomentumState, params: dict[str, Any]
    ) -> tuple[float, DualMomentumState]:
        a = params.get("lookback_a", self.meta.params["lookback_a"])
        b = params.get("lookback_b", self.meta.params["lookback_b"])
        max_lb = max(a, b)

        state.closes.append(row["close"])
        if len(state.closes) > max_lb + 1:
            state.closes.popleft()

        weight = 0.0
        if len(state.closes) == max_lb + 1:
            ma = state.closes[-1] / state.closes[-(a + 1)] - 1.0
            mb = state.closes[-1] / state.closes[-(b + 1)] - 1.0
            if ma > 0 and mb > 0:
                weight = 1.0
            elif ma < 0 and mb < 0:
                weight = -1.0

        return apply_worldview_to_step_weight(weight, row), state
