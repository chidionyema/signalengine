import datetime
from typing import Any, Protocol, TypeVar, runtime_checkable

import polars as pl
from pydantic import BaseModel, model_validator


class StrategyMeta(BaseModel):
    name: str
    thesis: str
    asset_classes: list[str]
    frequency: str
    params: dict[str, Any]
    param_ranges: dict[str, list[Any]]

    @model_validator(mode="after")
    def validate_thesis(self) -> "StrategyMeta":
        if not self.thesis or not self.thesis.strip():
            raise ValueError("Strategy must have a non-empty economic thesis")
        return self


StateT = TypeVar("StateT")


@runtime_checkable
class Strategy(Protocol[StateT]):
    meta: StrategyMeta

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        """Calculate deterministic features. Must not peek ahead of as_of."""
        ...

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        """
        Calculate target weights.
        Returns a dictionary mapping instrument symbol to weight in [-1, 1].
        """
        ...

    def initial_state(self) -> StateT:
        """Return the empty starting state for this strategy."""
        ...

    def step(
        self, row: dict[str, Any], state: StateT, params: dict[str, Any]
    ) -> tuple[float, StateT]:
        """
        Process a single OHLCV/feature row, update state, and return the new target position.
        `row` contains scalars (e.g., {'close': 100.5, 'llm_sentiment': 0.8}).
        Returns a tuple of (target_weight, new_state).
        """
        ...
