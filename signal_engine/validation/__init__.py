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
