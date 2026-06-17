"""Typed settings loaded from config.yaml (spec Part 13A).

The whole engine reads its operating parameters from one file. Loading fails loudly on missing
or invalid keys — a misconfigured run must never silently fall back to a guessed default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass  # noqa: F401
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _REPO_ROOT / "config.yaml"
_OVERRIDES_PATH = _REPO_ROOT / "config.overrides.yaml"
_DAEMON_CONFIG_PATH = _REPO_ROOT / "data_store" / "daemon_control.json"


class UniverseConfig(BaseModel):
    start_with: str
    instruments: list[str]
    equities: list[str] = []  # NEW (M6): US-equities symbols consumed by the equities ingest path.
    forex: list[str] = []  # NEW (scale): FX pairs, fitted in their own pooled scope.
    commodities: list[str] = []  # NEW (scale): commodity symbols, fitted in their own pooled scope.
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
    max_positions: int = 5  # NEW (Tier3): max concurrent open instruments; 0 disables.
    stop_loss_pct: float = 0.0  # NEW (Tier3): per-position stop-loss fraction; 0.0 disables.


class RiskConfig(BaseModel):
    sizing: str
    caps: CapsConfig
    combine: str = "correlation_aware"
    vol_target: float = 0.10  # NEW (C9): annualised vol target for the correlation combine.


class SpendBudget(BaseModel):
    daily_cap_usd: float
    alarm: bool


class LLMConfig(BaseModel):
    policy: str
    used_in: list[str]
    cache: bool = True
    cache_path: str = "llm_features.duckdb"  # NEW (C10): DuckDB file for cached LLM features.
    model: str | None = None  # NEW (C10): default Anthropic model id; None => feature disabled.
    staleness_hours: int = 6  # NEW (Tier 1): Don't re-query for the same symbol within N hours.
    spend_budget: SpendBudget


class ExecutionConfig(BaseModel):
    mode: str = "internal_sim"  # NEW (M7): Literal["internal_sim","testnet","live"], default-safe.
    pre_trade_checks: list[str] = Field(default_factory=list)
    order_timeout_sec: int = 30
    retry_max: int = 3
    rebalance_threshold_pct: float = 0.1  # NEW: Ignore rebalances < N% of equity.


class CapitalRampConfig(BaseModel):
    stage: str = "paper_forward"  # NEW (M7): one of paper_forward/tiny_real/scaled.
    evidence_required: list[str] = Field(default_factory=list)


class BackoffConfig(BaseModel):
    base_sec: float = 2.0
    cap_sec: float = 300.0
    max_retries: int = 5


class BreakerConfig(BaseModel):
    fail_threshold: int = 4
    cooldown_sec: int = 600


class LiveFeedConfig(BaseModel):
    """Live OHLCV ingest configuration.

    Controlled by the `live_feed` section in config.yaml.  Disabled by default
    (`enabled=False`) to preserve the safe paper-only behaviour; set to True
    to activate the live ingest path.
    """

    enabled: bool = False
    timeframe: str = "1h"  # "1m"/"1h"/"1d" — intraday for demo, daily for production
    lookback_bars: int = 5  # recent tail only; merged before write
    max_history_bars: int = 2000  # cap storage growth
    min_fetch_interval_sec: dict[str, int] = Field(
        default_factory=lambda: {
            "crypto": 60,
            "us_equities": 120,
            "forex": 120,
            "commodities": 120,
        }
    )
    backoff: BackoffConfig = Field(default_factory=BackoffConfig)
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)


class ObsConfig(BaseModel):
    logging: str
    alerts: dict = Field(default_factory=dict)


class PromotionConfig(BaseModel):
    """Config-driven promotion criteria for the live nightly promotion gate (Phase 3).

    A strategy advances from ``candidate`` / ``backtest_validated`` to ``live_signal``
    (automated real-money routing) only when ALL criteria are simultaneously satisfied.
    Criteria are pessimistic defaults — tightening them is a conscious operator decision.
    """

    # --- Evidence thresholds ---
    min_live_days: int = Field(
        default=30,
        ge=7,
        description="Minimum calendar days of live paper trading before promotion is even "
                    "considered. Short runs (<30d) are dominated by luck, not skill.",
    )
    min_rolling_sharpe: float = Field(
        default=1.2,
        ge=0.0,
        description="Minimum rolling Sharpe ratio over the paper-forward period. "
                    "A DSR ≥ 1.2 is the signal-to-noise threshold for automated capital.",
    )
    max_drawdown: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Hard drawdown ceiling. If max paper-forward DD breaches this, "
                    "the strategy is retired regardless of Sharpe.",
    )
    drift_limit: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Maximum allowed |1 - tracking_ratio|. Realised paper P&L must be "
                    "within this fraction of the backtest expectation, or the strategy is "
                    "retired (overfit detected).",
    )
    slippage_tolerance: float = Field(
        default=0.15,
        ge=0.0,
        description="Realised slippage must be within this fraction of the cost model's "
                    "prediction, or the strategy is flagged for calibration review.",
    )
    # --- Behaviour ---
    nightly_cadence_sec: int = Field(
        default=86400,
        ge=3600,
        description="Minimum elapsed seconds between promotion gate runs. "
                    "86400 = once per day.",
    )
    dry_run: bool = Field(
        default=True,
        description="If True, the promotion gate logs its decision but does NOT write "
                    "state transitions. Set to False only after the dry-run is verified.",
    )


class DaemonConfig(BaseModel):
    tick_interval_sec: int = 60  # seconds between daemon cycles


class Settings(BaseModel):
    universe: UniverseConfig
    data: DataConfig
    costs: CostConfig
    validation: ValidationConfig
    paper: PaperConfig
    risk: RiskConfig
    llm: LLMConfig
    execution: ExecutionConfig = ExecutionConfig()  # NEW (M7)
    ramp: CapitalRampConfig = CapitalRampConfig()  # NEW (M7)
    daemon: DaemonConfig = DaemonConfig()
    live_feed: LiveFeedConfig = Field(default_factory=LiveFeedConfig)
    obs: ObsConfig
    promotion: PromotionConfig = PromotionConfig()  # NEW (Phase 3)

    @property
    def repo_root(self) -> Path:
        return _REPO_ROOT

    @property
    def store_path(self) -> Path:
        return _REPO_ROOT / self.data.path


_mtime_cache: tuple[tuple[float, int] | None, tuple[float, int] | None] | None = None
_settings_cache: Settings | None = None


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Recursive dict merge — scalars/lists from `overrides` win."""
    result = dict(base)
    for k, v in overrides.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _stat_path(path: Path) -> tuple[float, int] | None:
    """Return (mtime, size) or None if file doesn't exist."""
    try:
        stat = path.stat()
        return (stat.st_mtime, stat.st_size)
    except OSError:
        return None


def load_settings(path: Path | None = None) -> Settings:
    """Load base config, deep-merge overrides if present."""
    cfg_path = path or _CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {cfg_path}")
    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh)
    merged = raw
    if _OVERRIDES_PATH.exists():
        with _OVERRIDES_PATH.open() as fh:
            overrides = yaml.safe_load(fh)
        if overrides:
            merged = _deep_merge(dict(raw), dict(overrides))
    return Settings(**merged)


def get_settings() -> Settings:
    """Cached settings with mtime-based cross-process reload."""
    global _mtime_cache, _settings_cache
    cfg_stat = _stat_path(_CONFIG_PATH)
    ov_stat = _stat_path(_OVERRIDES_PATH)
    cache_key = (cfg_stat, ov_stat)
    if _mtime_cache != cache_key or _settings_cache is None:
        _mtime_cache = cache_key
        _settings_cache = load_settings()
    return _settings_cache


def reload_settings() -> Settings:
    """Force-clear in-process cache (call after a write_override)."""
    global _mtime_cache, _settings_cache
    _mtime_cache = None
    _settings_cache = load_settings()
    return _settings_cache


def write_override(updates: dict) -> Settings:
    """Deep-merge updates into config.overrides.yaml atomically.

    Validates by constructing Settings(**merged) first.
    Raises pydantic.ValidationError on bad values (DOES NOT persist).
    On success: atomic write + reload_settings() + return Settings.
    """
    existing: dict = {}
    if _OVERRIDES_PATH.exists():
        with _OVERRIDES_PATH.open() as fh:
            loaded = yaml.safe_load(fh)
            if loaded:
                existing = dict(loaded)

    merged_overrides = _deep_merge(existing, updates)

    # Load base config and merge with updated overrides for validation
    with _CONFIG_PATH.open() as fh:
        raw = yaml.safe_load(fh)
    merged_full = _deep_merge(dict(raw), merged_overrides)

    # Validate by constructing Settings — raises on bad values
    _ = Settings(**merged_full)  # type: ignore[arg-type]  # will raise ValidationError if bad

    # Atomic write: write to temp file in same dir, then rename
    import tempfile
    tmp_fd, tmp_path_str = tempfile.mkstemp(
        dir=str(_REPO_ROOT), suffix=".yaml"
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_path_str)
    try:
        tmp_path.write_text(yaml.safe_dump(merged_overrides, sort_keys=False))
        os.replace(str(tmp_path), str(_OVERRIDES_PATH))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return reload_settings()


def clear_override(dotted_keys: list[str]) -> Settings:
    """Remove keys from overrides by dotted path (e.g. ["risk.caps.leverage"])."""
    if not _OVERRIDES_PATH.exists():
        return reload_settings()
    with _OVERRIDES_PATH.open() as fh:
        overrides = yaml.safe_load(fh) or {}
    for key in dotted_keys:
        parts = key.split(".")
        node: Any = overrides
        for p in parts[:-1]:
            if p in node and isinstance(node[p], dict):
                node = node[p]
            else:
                break
        else:
            last = parts[-1]
            if last in node and isinstance(node, dict):
                del node[last]
    # Atomic write
    import tempfile
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=str(_REPO_ROOT), suffix=".yaml")
    os.close(tmp_fd)
    tmp_path = Path(tmp_path_str)
    try:
        tmp_path.write_text(yaml.safe_dump(overrides, sort_keys=False))
        os.replace(str(tmp_path), str(_OVERRIDES_PATH))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return reload_settings()
