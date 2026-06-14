"""Strategy lifecycle state machine (spec Part 10).

  candidate → backtest_validated → paper_forward → live_signal → retired

The spec's discipline: "The system learns by promoting what proves itself *forward* and retiring
what decays — selection on out-of-sample evidence, which improves the system without curve-fitting
it." So every forward transition is gated on evidence the system could not have fitted:

  candidate          →(promotion gate, offline)→        backtest_validated
  backtest_validated →(operator/auto starts paper)→     paper_forward
  paper_forward      →(paper tracks backtest, min run)→  live_signal
  any active state   →(edge decays / tracking breaks)→   retired   (terminal)

`evaluate_transition` is a pure function of (state, evidence): same inputs => same next state.
It refuses illegal transitions and mismatched evidence loudly rather than guessing — a wrong
lifecycle move is money-adjacent, so it must fail closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from signal_engine.validation.promotion import PromotionDecision


class LifecycleState(StrEnum):
    CANDIDATE = "candidate"
    BACKTEST_VALIDATED = "backtest_validated"
    PAPER_FORWARD = "paper_forward"
    LIVE_SIGNAL = "live_signal"
    RETIRED = "retired"


# The only legal forward/terminal moves. RETIRED is absorbing.
_ALLOWED: dict[LifecycleState, set[LifecycleState]] = {
    LifecycleState.CANDIDATE: {LifecycleState.BACKTEST_VALIDATED, LifecycleState.RETIRED},
    LifecycleState.BACKTEST_VALIDATED: {LifecycleState.PAPER_FORWARD, LifecycleState.RETIRED},
    LifecycleState.PAPER_FORWARD: {LifecycleState.LIVE_SIGNAL, LifecycleState.RETIRED},
    LifecycleState.LIVE_SIGNAL: {LifecycleState.RETIRED},
    LifecycleState.RETIRED: set(),
}


@dataclass(frozen=True)
class PaperForwardEvidence:
    """How the paper-forward run is doing vs the backtest expectation (the overfit detector)."""

    tracking_ratio: float  # realised paper P&L / backtest-expected P&L (1.0 = on track)
    days_observed: int
    min_days: int = 60  # minimum forward record before live promotion is even considered
    tolerance: float = 0.5  # |1 - ratio| allowed to still count as "tracking"
    cliff: float = 0.0  # ratio at/below which the edge has fallen off a cliff -> retire


@dataclass(frozen=True)
class DecayEvidence:
    """Live (or paper) edge health: a rolling deflated Sharpe vs a retirement floor."""

    rolling_dsr: float
    floor: float = 0.0  # DSR at/below which a live strategy is retired


@dataclass(frozen=True)
class LifecycleTransition:
    from_state: LifecycleState
    to_state: LifecycleState
    reason: str

    @property
    def changed(self) -> bool:
        return self.from_state != self.to_state


def _guard(current: LifecycleState, target: LifecycleState) -> None:
    if target != current and target not in _ALLOWED[current]:
        raise ValueError(f"illegal lifecycle transition {current.value} -> {target.value}")


def evaluate_transition(
    state: LifecycleState,
    *,
    promotion: PromotionDecision | None = None,
    paper: PaperForwardEvidence | None = None,
    decay: DecayEvidence | None = None,
    start_paper: bool = False,
) -> LifecycleTransition:
    """Decide the next lifecycle state from evidence relevant to the *current* state.

    Exactly one evidence channel drives each state; passing the wrong one is a programming error.
    Returns a transition (possibly a no-op back to the same state when evidence is insufficient).
    """
    if state == LifecycleState.RETIRED:
        return LifecycleTransition(state, state, "retired is terminal")

    if state == LifecycleState.CANDIDATE:
        if promotion is None:
            raise ValueError("candidate transition requires a PromotionDecision")
        if promotion.promoted:
            target = LifecycleState.BACKTEST_VALIDATED
            reason = "passed promotion gate"
        else:
            target = LifecycleState.RETIRED
            reason = f"failed promotion: {', '.join(promotion.failed_criteria)}"
        _guard(state, target)
        return LifecycleTransition(state, target, reason)

    if state == LifecycleState.BACKTEST_VALIDATED:
        # Moving into paper-forward is an explicit operational decision, not an inference.
        target = LifecycleState.PAPER_FORWARD if start_paper else state
        reason = "started paper-forward" if start_paper else "awaiting paper-forward start"
        _guard(state, target)
        return LifecycleTransition(state, target, reason)

    if state == LifecycleState.PAPER_FORWARD:
        if paper is None:
            raise ValueError("paper_forward transition requires PaperForwardEvidence")
        if paper.tracking_ratio <= paper.cliff:
            return LifecycleTransition(
                state, LifecycleState.RETIRED, "paper-forward fell off a cliff vs backtest"
            )
        tracking = abs(1.0 - paper.tracking_ratio) <= paper.tolerance
        if tracking and paper.days_observed >= paper.min_days:
            return LifecycleTransition(
                state, LifecycleState.LIVE_SIGNAL, "paper-forward tracked backtest over min run"
            )
        return LifecycleTransition(state, state, "paper-forward in progress")

    # state == LIVE_SIGNAL
    if decay is None:
        raise ValueError("live_signal transition requires DecayEvidence")
    if decay.rolling_dsr <= decay.floor:
        return LifecycleTransition(state, LifecycleState.RETIRED, "live edge decayed below floor")
    return LifecycleTransition(state, state, "live edge intact")
