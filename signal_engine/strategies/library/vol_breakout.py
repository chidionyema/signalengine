"""Volatility-expansion momentum (vol-gated) — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
import math
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_momentum, calculate_vol_ratio
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class VolBreakoutState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)
    returns: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class VolBreakout(Strategy[VolBreakoutState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="vol_breakout",
            thesis=(
                "Volatility expansion marks regime transitions where new information forces "
                "repricing; the initial directional move tends to continue as constrained "
                "participants (leveraged funds, options dealers, stop-loss clusters) adjust. "
                "Gating momentum trades on a vol-ratio expansion filters out the noise of "
                "calm-market whipsaw and concentrates exposure on the periods when a real "
                "edge is most likely to persist — the move has institutional flow behind it, "
                "not just retail churn. The vol gate is what separates this from raw "
                "momentum: in calm markets we sit out, and in expanding-vol markets we ride "
                "the same direction the momentum signal is already pointing."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"short_window": 5, "long_window": 20, "lookback": 10, "threshold": 1.5},
            param_ranges={
                "short_window": [5],
                "long_window": [20],
                "lookback": [10, 20],
                "threshold": [1.2, 1.5, 2.0],
            },
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for sw in self.meta.param_ranges["short_window"]:
            for lw in self.meta.param_ranges["long_window"]:
                data = calculate_vol_ratio(data, short_days=sw, long_days=lw, as_of=as_of)
        for lb in self.meta.param_ranges["lookback"]:
            data = calculate_momentum(data, lookback_days=lb, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        sw = params.get("short_window", self.meta.params["short_window"])
        lw = params.get("long_window", self.meta.params["long_window"])
        lb = params.get("lookback", self.meta.params["lookback"])
        threshold = params.get("threshold", self.meta.params["threshold"])
        vol_col = f"vol_ratio_{sw}_{lw}"
        mom_col = f"momentum_{lb}d"
        if (
            features.is_empty()
            or vol_col not in features.columns
            or mom_col not in features.columns
        ):
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            vr = row[vol_col]
            m = row[mom_col]
            if vr is None or m is None or vr <= threshold:
                targets[row["symbol"]] = 0.0
            elif m > 0:
                targets[row["symbol"]] = 1.0
            elif m < 0:
                targets[row["symbol"]] = -1.0
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> VolBreakoutState:
        return VolBreakoutState()

    def step(
        self, row: dict[str, Any], state: VolBreakoutState, params: dict[str, Any]
    ) -> tuple[float, VolBreakoutState]:
        sw = params.get("short_window", self.meta.params["short_window"])
        lw = params.get("long_window", self.meta.params["long_window"])
        lb = params.get("lookback", self.meta.params["lookback"])
        threshold = params.get("threshold", self.meta.params["threshold"])
        close = row["close"]

        if len(state.closes) > 0:
            ret = close / state.closes[-1] - 1.0
            state.returns.append(ret)

        state.closes.append(close)

        max_closes = max(lw + 1, lb + 1)
        if len(state.closes) > max_closes:
            state.closes.popleft()

        if len(state.returns) > lw:
            state.returns.popleft()

        weight = 0.0
        if len(state.closes) >= lb + 1 and len(state.returns) == lw:
            short_rets = list(state.returns)[-sw:]
            long_rets = list(state.returns)

            mean_short = sum(short_rets) / sw
            mean_long = sum(long_rets) / lw

            var_short = sum((x - mean_short) ** 2 for x in short_rets) / (sw - 1) if sw > 1 else 0
            var_long = sum((x - mean_long) ** 2 for x in long_rets) / (lw - 1) if lw > 1 else 0

            std_short = math.sqrt(var_short)
            std_long = math.sqrt(var_long)

            if std_long > 0:
                vr = std_short / std_long
                if vr > threshold:
                    m = close / state.closes[-(lb + 1)] - 1.0
                    if m > 0:
                        weight = 1.0
                    elif m < 0:
                        weight = -1.0

        return apply_worldview_to_step_weight(weight, row), state
