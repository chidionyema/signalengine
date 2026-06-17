"""MACD-histogram trend — technical family."""

from __future__ import annotations

import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_macd
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class MACDTrendState:
    ema_fast: float | None = None
    ema_slow: float | None = None
    macd_signal: float | None = None


@register("technical")
class MACDTrend(Strategy[MACDTrendState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="macd_trend",
            thesis=(
                "The MACD histogram captures the *acceleration* of a trend, not just its "
                "direction. A rising histogram reflects strengthening under-reaction flow "
                "and a fresh entry into the trend, while a falling histogram warns of "
                "momentum exhaustion before the underlying MA crossover itself turns. The "
                "histogram's own EMA-signal smoothing acts as a built-in noise filter, so "
                "the simple sign-of-histogram rule avoids the deadband gymnastics that raw "
                "MA crossovers need. This is the standard practitioner refinement of "
                "MA-crossover trend: the same edge (slow information diffusion), accessed "
                "earlier and with fewer whipsaw trades — entering on the change of the "
                "spread rather than the spread itself."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"fast": 12, "slow": 26, "signal": 9},
            param_ranges={"fast": [8, 12], "slow": [17, 26], "signal": [9]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for f in self.meta.param_ranges["fast"]:
            for s in self.meta.param_ranges["slow"]:
                for sig in self.meta.param_ranges["signal"]:
                    data = calculate_macd(data, fast=f, slow=s, signal=sig, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        sig = params.get("signal", self.meta.params["signal"])
        col = f"macd_hist_{f}_{s}_{sig}"
        if features.is_empty() or col not in features.columns:
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            h = row[col]
            if h is None:
                targets[row["symbol"]] = 0.0
            elif h > 0:
                targets[row["symbol"]] = 1.0
            elif h < 0:
                targets[row["symbol"]] = -1.0
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> MACDTrendState:
        return MACDTrendState()

    def step(
        self, row: dict[str, Any], state: MACDTrendState, params: dict[str, Any]
    ) -> tuple[float, MACDTrendState]:
        f = params.get("fast", self.meta.params["fast"])
        s = params.get("slow", self.meta.params["slow"])
        sig = params.get("signal", self.meta.params["signal"])
        close = row["close"]

        alpha_fast = 2 / (f + 1)
        alpha_slow = 2 / (s + 1)
        alpha_sig = 2 / (sig + 1)

        if state.ema_fast is None:
            state.ema_fast = close
        else:
            state.ema_fast = (close - state.ema_fast) * alpha_fast + state.ema_fast

        if state.ema_slow is None:
            state.ema_slow = close
        else:
            state.ema_slow = (close - state.ema_slow) * alpha_slow + state.ema_slow

        macd = state.ema_fast - state.ema_slow

        if state.macd_signal is None:
            state.macd_signal = macd
        else:
            state.macd_signal = (macd - state.macd_signal) * alpha_sig + state.macd_signal

        hist = macd - state.macd_signal

        weight = 0.0
        if hist > 0:
            weight = 1.0
        elif hist < 0:
            weight = -1.0

        return apply_worldview_to_step_weight(weight, row), state
