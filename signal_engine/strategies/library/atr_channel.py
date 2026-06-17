"""ATR-normalised channel breakout — technical family."""

from __future__ import annotations

import collections
import dataclasses
import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_atr
from signal_engine.features.read_worldview import (
    apply_worldview_to_step_weight,
    apply_worldview_to_target_weights,
)
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@dataclasses.dataclass
class ATRChannelState:
    prior_close: float | None = None
    trs: collections.deque[float] = dataclasses.field(default_factory=collections.deque)


@register("technical")
class ATRChannel(Strategy[ATRChannelState]):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="atr_channel",
            thesis=(
                "Raw price breakouts are dominated by high-volatility periods and produce "
                "inconsistent risk across regimes. Normalising the breakout band by "
                "realised range (ATR) makes the signal comparable across volatility "
                "regimes, so the strategy takes consistent risk-adjusted breakout bets "
                "rather than being overwhelmed by the loudest moves. The ATR multiple is "
                "the free parameter that decides how many bars count as 'beyond normal "
                "range' — small multiples are noisy trend entries, large ones are rare "
                "structural breaks. The combination is a regime-aware breakout, not a "
                "raw breakout; sizing to ±1 reflects the binary nature of the signal "
                "(the magnitude of the move beyond the band doesn't change the bet)."
            ),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 14, "m": 2.0},
            param_ranges={"window": [10, 14, 20], "m": [1.5, 2.0, 3.0]},
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:
            data = calculate_atr(data, window=w, as_of=as_of)
        # prior_close is trailing by construction (shift(1) is causal). On a stacked multi-symbol
        # panel the shift must be partitioned by symbol or it would bleed the previous symbol's
        # close across the boundary; `.over("symbol")` is a no-op on a single-symbol frame, so this
        # is correct in both the per-symbol and cross-sectional paths.
        # m is NOT a feature — it is a strategy parameter applied in target_position.
        prior_close = pl.col("close").shift(1)
        if "symbol" in data.columns:
            prior_close = prior_close.over("symbol")
        return data.with_columns(prior_close.alias("prior_close"))

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        m = params.get("m", self.meta.params["m"])
        atr_col = f"atr_{window}d"
        if (
            features.is_empty()
            or atr_col not in features.columns
            or "prior_close" not in features.columns
        ):
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            close = row["close"]
            prior = row["prior_close"]
            atr = row[atr_col]
            if close is None or prior is None or atr is None:
                targets[row["symbol"]] = 0.0
                continue
            band = m * atr
            if close > prior + band:
                targets[row["symbol"]] = 1.0
            elif close < prior - band:
                targets[row["symbol"]] = -1.0
            else:
                targets[row["symbol"]] = 0.0
        return apply_worldview_to_target_weights(targets, features)

    def initial_state(self) -> ATRChannelState:
        return ATRChannelState()

    def step(
        self, row: dict[str, Any], state: ATRChannelState, params: dict[str, Any]
    ) -> tuple[float, ATRChannelState]:
        window = params.get("window", self.meta.params["window"])
        m = params.get("m", self.meta.params["m"])
        close = row["close"]
        high = row["high"]
        low = row["low"]

        weight = 0.0
        if state.prior_close is not None:
            tr = max(high - low, abs(high - state.prior_close), abs(low - state.prior_close))
            state.trs.append(tr)
            if len(state.trs) > window:
                state.trs.popleft()

            if len(state.trs) == window:
                atr = sum(state.trs) / window
                band = m * atr
                if close > state.prior_close + band:
                    weight = 1.0
                elif close < state.prior_close - band:
                    weight = -1.0

        state.prior_close = close
        return apply_worldview_to_step_weight(weight, row), state
