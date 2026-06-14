"""Volatility-expansion momentum (vol-gated) — technical family."""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_momentum, calculate_vol_ratio
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@register("technical")
class VolBreakout(Strategy):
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
        return targets
