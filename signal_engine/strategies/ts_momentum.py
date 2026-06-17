import collections
import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_momentum, calculate_realized_volatility
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class TSMomentumState:
    closes: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class TimeSeriesMomentum(Strategy[TSMomentumState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="ts_momentum",
            thesis=(
                "Time-series momentum captures slow diffusion of information and "
                "under-reaction to trends; assets that have risen over the lookback "
                "tend to keep rising over the holding horizon — a documented "
                "behavioural/structural premium."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"lookback": 30, "vol_window": 30, "holding": 1},
            param_ranges={
                "lookback": [30, 60, 90],
                "vol_window": [30],
                "holding": [1],
            },
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        """Compute momentum and realized volatility features."""
        # Compute features for all parameters in param_ranges to support param sweeps
        for lb in self.meta.param_ranges["lookback"]:
            data = calculate_momentum(data, lookback_days=lb, as_of=as_of)

        for vw in self.meta.param_ranges["vol_window"]:
            data = calculate_realized_volatility(data, window_days=vw, as_of=as_of)

        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        """
        Target +1 if momentum > 0, -1 if momentum < 0.
        Weight is clamped to [-1, 1] per instrument.
        """
        lookback = params.get("lookback", self.meta.params["lookback"])
        mom_col = f"momentum_{lookback}d"

        if features.is_empty() or mom_col not in features.columns:
            return {}

        # Get the latest row for each symbol
        latest = features.sort("timestamp_utc").group_by("symbol").last()

        targets = {}
        for row in latest.iter_rows(named=True):
            symbol = row["symbol"]
            mom = row[mom_col]
            if mom is None:
                targets[symbol] = 0.0
            else:
                # Simple sign
                weight = 1.0 if mom > 0 else -1.0 if mom < 0 else 0.0
                # Clamp to [-1, 1] as required by protocol
                weight = max(-1.0, min(1.0, weight))
                targets[symbol] = weight

        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> TSMomentumState:
        return TSMomentumState()

    def step(
        self, row: dict[str, Any], state: TSMomentumState, params: dict[str, Any]
    ) -> tuple[float, TSMomentumState]:
        """Incremental momentum from a rolling close deque.

        NOTE: deque index [0] is approximately `lookback` bars ago and [-1] is current.
        This assumes bars arrive in perfect chronological order with no gaps. In live
        mode with missing bars, the deque-time offset drifts from calendar-time offset,
        silently miscomputing momentum. A timestamp-keyed ring buffer would be more
        robust for production.
        """
        lookback = params.get("lookback", self.meta.params["lookback"])
        state.closes.append(row["close"])
        if len(state.closes) > lookback + 1:
            state.closes.popleft()
        if len(state.closes) < lookback + 1:
            return 0.0, state
        momentum = state.closes[-1] / state.closes[0] - 1.0
        weight = 1.0 if momentum > 0 else -1.0 if momentum < 0 else 0.0
        return apply_worldview_to_step_weight(max(-1.0, min(1.0, weight)), row), state
