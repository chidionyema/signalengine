"""Capital ramp state machine (M7, spec Part 16 — the gated capital ramp).

Encodes the three stages `paper_forward → tiny_real → scaled` as an explicit, ordered gate
that cannot skip a stage. Promotion between stages requires an explicit operator flag
(armed flag) AND, for the second move, the prior stage's tracking evidence. The ramp never
auto-arms a real-money stage — that is an explicit operator action recorded here.

Distinct from `learning/lifecycle.py::LifecycleState`, which is the *strategy* lifecycle.
This state machine governs the system's capital deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RampState(StrEnum):
    PAPER_FORWARD = "paper_forward"
    TINY_REAL = "tiny_real"
    SCALED = "scaled"


@dataclass(frozen=True)
class PromotionGate:
    met: bool
    reason: str


@dataclass(frozen=True)
class RampTransition:
    from_state: RampState
    to_state: RampState
    reason: str

    @property
    def changed(self) -> bool:
        return self.from_state != self.to_state


def advance_ramp(
    state: RampState,
    *,
    tiny_real_armed: bool,
    scaled_armed: bool,
    evidence: PromotionGate | None = None,
) -> RampTransition:
    """Decide the next ramp state from the operator flags and the evidence.

    Transitions (single-step only — one stage per advance; no skipping):
      PAPER_FORWARD + scaled_armed=True                     → ValueError (no skip)
      PAPER_FORWARD + tiny_real_armed=True + scaled_armed=False → TINY_REAL
      PAPER_FORWARD + tiny_real_armed=False                  → hold
      TINY_REAL      + scaled_armed=False                    → hold
      TINY_REAL      + scaled_armed=True + evidence.met=True  → SCALED
      TINY_REAL      + scaled_armed=True + evidence.met=False → hold
      SCALED                                                     → hold (terminal)
    """
    if state == RampState.SCALED:
        return RampTransition(state, state, "scaled is terminal (until manual demotion)")

    if state == RampState.PAPER_FORWARD:
        if scaled_armed:
            # Cannot skip TINY_REAL — must advance one stage at a time.
            raise ValueError(
                f"illegal ramp transition {state.value} -> {RampState.SCALED.value}: "
                "cannot skip tiny_real; pass through tiny_real first"
            )
        if tiny_real_armed:
            return RampTransition(state, RampState.TINY_REAL, "operator armed tiny_real")
        return RampTransition(state, state, "awaiting tiny_real arm")

    # state == TINY_REAL
    if not scaled_armed:
        return RampTransition(state, state, "awaiting scaled arm")
    if evidence is None or not evidence.met:
        reason = evidence.reason if evidence else "no evidence"
        return RampTransition(
            state, state, f"scaled arm present but evidence not met: {reason}"
        )
    return RampTransition(state, RampState.SCALED, f"scaled with evidence: {evidence.reason}")
