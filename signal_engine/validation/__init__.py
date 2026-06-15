"""Validation primitives — lazy-loaded to avoid importing numpy/pydantic/CostModel
at module level (saves ~2.4s on daemon cold-start).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cpcv import cpcv_oos_returns, generate_cpcv_splits
    from .deflated_sharpe import (
        SPAResult,
        deflated_sharpe_ratio,
        min_track_record_length,
        reality_check_spa,
    )
    from .metrics import compute_metrics
    from .promotion import PromotionDecision, evaluate_promotion
    from .robustness import (
        BootstrapResult,
        PlateauResult,
        RegimeResult,
        bootstrap_distribution,
        parameter_plateau,
        regime_survival,
    )
    from .trial_log import get_trial_count, log_trial
    from .walkforward import WFResult, prepare_returns, simulate_segment, walk_forward

__all__ = [
    "deflated_sharpe_ratio",
    "min_track_record_length",
    "reality_check_spa",
    "SPAResult",
    "compute_metrics",
    "log_trial",
    "get_trial_count",
    "generate_cpcv_splits",
    "cpcv_oos_returns",
    "walk_forward",
    "prepare_returns",
    "simulate_segment",
    "WFResult",
    "parameter_plateau",
    "PlateauResult",
    "regime_survival",
    "RegimeResult",
    "bootstrap_distribution",
    "BootstrapResult",
    "evaluate_promotion",
    "PromotionDecision",
]

# ----------------------------------------------------------------------
# Lazy loader — only imports the heavy submodules on first attribute access.
# ----------------------------------------------------------------------
_LAZY_MAP = {
    "cpcv_oos_returns": (".cpcv", "cpcv_oos_returns"),
    "generate_cpcv_splits": (".cpcv", "generate_cpcv_splits"),
    "deflated_sharpe_ratio": (".deflated_sharpe", "deflated_sharpe_ratio"),
    "min_track_record_length": (".deflated_sharpe", "min_track_record_length"),
    "reality_check_spa": (".deflated_sharpe", "reality_check_spa"),
    "SPAResult": (".deflated_sharpe", "SPAResult"),
    "compute_metrics": (".metrics", "compute_metrics"),
    "PromotionDecision": (".promotion", "PromotionDecision"),
    "evaluate_promotion": (".promotion", "evaluate_promotion"),
    "BootstrapResult": (".robustness", "BootstrapResult"),
    "PlateauResult": (".robustness", "PlateauResult"),
    "RegimeResult": (".robustness", "RegimeResult"),
    "bootstrap_distribution": (".robustness", "bootstrap_distribution"),
    "parameter_plateau": (".robustness", "parameter_plateau"),
    "regime_survival": (".robustness", "regime_survival"),
    "get_trial_count": (".trial_log", "get_trial_count"),
    "log_trial": (".trial_log", "log_trial"),
    "WFResult": (".walkforward", "WFResult"),
    "prepare_returns": (".walkforward", "prepare_returns"),
    "simulate_segment": (".walkforward", "simulate_segment"),
    "walk_forward": (".walkforward", "walk_forward"),
}


def __getattr__(name: str):
    if mapping := _LAZY_MAP.get(name):
        from importlib import import_module

        mod_path, attr_name = mapping
        mod = import_module(mod_path, __package__)
        value = getattr(mod, attr_name)
        # Cache on the module object so __getattr__ is only called once per name
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
