"""Typed settings loaded from config.yaml (spec Part 13A).

The whole engine reads its operating parameters from one file. Loading fails loudly on missing
or invalid keys — a misconfigured run must never silently fall back to a guessed default.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _REPO_ROOT / "config.yaml"


class UniverseConfig(BaseModel):
    start_with: str
    instruments: list[str]
    bar: str


class DataConfig(BaseModel):
    store: str
    point_in_time: bool
    survivorship_safe: bool
    path: str = "data_store"


class CostConfig(BaseModel):
    commission_bps: float
    spread_model: str
    slippage_model: str
    financing: bool


class ValidationConfig(BaseModel):
    scheme: str
    cv: str
    metric: str
    trial_log: bool
    holdout: str
    train_bars: int
    test_bars: int
    step_bars: int
    embargo_bars: int
    regimes: list[str] = Field(default_factory=list)


class ReconcileConfig(BaseModel):
    ledger: bool
    costs: bool
    schedule: str


class PaperConfig(BaseModel):
    venue: str
    brokers: list[str]
    reconcile: ReconcileConfig


class CapsConfig(BaseModel):
    leverage: float
    per_instrument: float
    portfolio_dd_killswitch: float


class RiskConfig(BaseModel):
    sizing: str
    caps: CapsConfig
    combine: str = "correlation_aware"


class SpendBudget(BaseModel):
    daily_cap_usd: float
    alarm: bool


class LLMConfig(BaseModel):
    policy: str
    used_in: list[str]
    cache: bool = True
    spend_budget: SpendBudget


class ObsConfig(BaseModel):
    logging: str
    alerts: dict = Field(default_factory=dict)


class Settings(BaseModel):
    universe: UniverseConfig
    data: DataConfig
    costs: CostConfig
    validation: ValidationConfig
    paper: PaperConfig
    risk: RiskConfig
    llm: LLMConfig
    obs: ObsConfig

    @property
    def repo_root(self) -> Path:
        return _REPO_ROOT

    @property
    def store_path(self) -> Path:
        return _REPO_ROOT / self.data.path


def load_settings(path: Path | None = None) -> Settings:
    cfg_path = path or _CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {cfg_path}")
    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh)
    return Settings(**raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings for the default config.yaml."""
    return load_settings()
