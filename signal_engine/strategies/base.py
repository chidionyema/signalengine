import datetime
from typing import Any, Protocol, runtime_checkable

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


@runtime_checkable
class Strategy(Protocol):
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
