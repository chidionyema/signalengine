import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TrackRecord(BaseModel):
    out_of_sample_sharpe_deflated: float
    hit_rate: float
    max_dd: float
    n_trades: int
    since: datetime.datetime


class Signal(BaseModel):
    """
    Provenance-carrying Signal.
    A strategy not yet through paper-forward is labelled experimental
    and MUST be sized at zero (display-only).
    """

    instrument: str
    direction: Literal[-1, 0, 1]
    size: float  # Risk-scaled
    horizon: str
    strategy: str
    thesis: str
    track_record: TrackRecord
    confidence: float
    risk_bounds: dict[str, float] = Field(default_factory=dict)
    costs_assumed: float
    generated_at: datetime.datetime
    status: Literal["experimental", "live"] = "experimental"

    def model_post_init(self, __context) -> None:
        """Enforce experimental sizing rule."""
        if self.status == "experimental" and self.size != 0.0:
            raise ValueError("Experimental signals must be sized at 0.0 (display-only).")
