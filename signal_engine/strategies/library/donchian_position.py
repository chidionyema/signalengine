"""Donchian channel position (graded breakout) — technical family."""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_donchian_breakout
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@register("technical")
class DonchianPosition(Strategy):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="donchian_position",
            thesis=(
                "Where price closes within the trailing Donchian channel is a graded "
                "measure of trend pressure: persistent closes near the top reflect "
                "sustained demand that tends to continue before mean-reverting, while "
                "closes near the bottom reflect persistent supply. A position-sizing "
                "rule based on channel position is the continuous cousin of the binary "
                "breakout — it lets winners run gradually, sizes positions to conviction, "
                "and avoids the whipsaw of threshold-based signals. The Donchian edges "
                "are themselves shift(1) so a same-bar close that sets a new high is a "
                "genuine break, not a tautology. The output is naturally in [-1, 1]."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 20},
            param_ranges={"window": [20, 40, 60]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:
            data = calculate_donchian_breakout(data, window_days=w, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        high_col = f"donchian_high_{window}d"
        low_col = f"donchian_low_{window}d"
        if (
            features.is_empty()
            or high_col not in features.columns
            or low_col not in features.columns
        ):
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            close = row["close"]
            high = row[high_col]
            low = row[low_col]
            # Guard degenerate channel (high == low) — would NaN the division.
            if close is None or high is None or low is None or high <= low:
                targets[row["symbol"]] = 0.0
            else:
                weight = 2.0 * (close - low) / (high - low) - 1.0
                targets[row["symbol"]] = max(-1.0, min(1.0, weight))
        return targets
