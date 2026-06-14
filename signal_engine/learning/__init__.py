"""Self-learning lifecycle (spec Part 10). Promotion is forward-only and evidence-gated.

Includes the strategy lifecycle (`evaluate_transition`) and the capital ramp
(`advance_ramp`) — the latter is a separate state machine governing the system's
capital deployment, distinct from the strategy lifecycle.
"""

from signal_engine.learning.ramp import (
    PromotionGate,
    RampState,
    RampTransition,
    advance_ramp,
)

__all__ = ["PromotionGate", "RampState", "RampTransition", "advance_ramp"]
