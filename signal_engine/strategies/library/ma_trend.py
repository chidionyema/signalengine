"""Moving-average crossover trend-following — technical family."""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_ma_crossover
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@register("technical")
class MovingAverageTrend(Strategy):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="ma_trend",
            thesis=(
                "Markets under-react to gradual information diffusion, so trends persist long "
                "enough to trade. A fast moving average crossing above a slow one is a robust, "
                "low-parameter signature of an established uptrend; following it harvests the same "
                "under-reaction premium as momentum but with a smoother, less whipsaw-prone entry "
                "rule, giving correlated-but-not-identical exposure useful for the combine."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"fast": 20, "slow": 100},
            param_ranges={"fast": [10, 20, 50], "slow": [50, 100, 200]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for fast in self.meta.param_ranges["fast"]:
            for slow in self.meta.param_ranges["slow"]:
                if fast < slow:
                    data = calculate_ma_crossover(data, fast_days=fast, slow_days=slow, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        fast = params.get("fast", self.meta.params["fast"])
        slow = params.get("slow", self.meta.params["slow"])
        if fast >= slow:
            return {}
        col = f"ma_cross_{fast}_{slow}"
        if features.is_empty() or col not in features.columns:
            return {}

        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            spread = row[col]
            if spread is None:
                targets[row["symbol"]] = 0.0
            else:
                targets[row["symbol"]] = 1.0 if spread > 0 else -1.0 if spread < 0 else 0.0
        return targets
