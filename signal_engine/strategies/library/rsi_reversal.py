"""RSI exhaustion reversal — technical family."""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_rsi
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@register("technical")
class RSIReversal(Strategy):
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
        return targets
