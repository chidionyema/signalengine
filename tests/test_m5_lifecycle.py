"""M5 acceptance — strategy lifecycle state machine (spec Part 10).

Proof IDs (mapped in docs/VERIFICATION_MATRIX.md):
  T-LC-PROMOTE   passing the gate moves candidate -> backtest_validated; failing -> retired.
  T-LC-PAPER     paper-forward promotes to live only after tracking AND a min forward run.
  T-LC-CLIFF     a paper-forward edge that collapses is retired, never promoted.
  T-LC-DECAY     a live edge that decays below floor is retired.
  T-LC-ILLEGAL   illegal transitions and missing evidence fail loud.
"""

from __future__ import annotations

import pytest

from signal_engine.learning.lifecycle import (
    DecayEvidence,
    LifecycleState,
    PaperForwardEvidence,
    evaluate_transition,
)
from signal_engine.validation.promotion import PromotionDecision


def _passed() -> PromotionDecision:
    return PromotionDecision(promoted=True, reasons={"dsr_significant": True})


def _failed() -> PromotionDecision:
    return PromotionDecision(promoted=False, reasons={"dsr_significant": False, "plateau": False})


def test_candidate_promotes_or_retires():  # T-LC-PROMOTE
    up = evaluate_transition(LifecycleState.CANDIDATE, promotion=_passed())
    assert up.to_state == LifecycleState.BACKTEST_VALIDATED and up.changed

    down = evaluate_transition(LifecycleState.CANDIDATE, promotion=_failed())
    assert down.to_state == LifecycleState.RETIRED
    assert "dsr_significant" in down.reason


def test_backtest_validated_waits_for_explicit_paper_start():
    hold = evaluate_transition(LifecycleState.BACKTEST_VALIDATED, start_paper=False)
    assert hold.to_state == LifecycleState.BACKTEST_VALIDATED and not hold.changed
    go = evaluate_transition(LifecycleState.BACKTEST_VALIDATED, start_paper=True)
    assert go.to_state == LifecycleState.PAPER_FORWARD


def test_paper_forward_promotes_only_when_tracking_and_seasoned():  # T-LC-PAPER
    on_track_long = PaperForwardEvidence(tracking_ratio=0.9, days_observed=90, min_days=60)
    promote = evaluate_transition(LifecycleState.PAPER_FORWARD, paper=on_track_long)
    assert promote.to_state == LifecycleState.LIVE_SIGNAL

    # Tracking, but not enough forward record yet -> hold, do not promote.
    too_fresh = PaperForwardEvidence(tracking_ratio=0.9, days_observed=10, min_days=60)
    hold = evaluate_transition(LifecycleState.PAPER_FORWARD, paper=too_fresh)
    assert hold.to_state == LifecycleState.PAPER_FORWARD and not hold.changed


def test_paper_forward_cliff_is_retired():  # T-LC-CLIFF
    cliff = PaperForwardEvidence(tracking_ratio=-0.2, days_observed=90)
    out = evaluate_transition(LifecycleState.PAPER_FORWARD, paper=cliff)
    assert out.to_state == LifecycleState.RETIRED


def test_live_decay_is_retired():  # T-LC-DECAY
    intact = evaluate_transition(
        LifecycleState.LIVE_SIGNAL, decay=DecayEvidence(rolling_dsr=0.8)
    )
    assert intact.to_state == LifecycleState.LIVE_SIGNAL and not intact.changed
    gone = evaluate_transition(
        LifecycleState.LIVE_SIGNAL, decay=DecayEvidence(rolling_dsr=-0.1)
    )
    assert gone.to_state == LifecycleState.RETIRED


def test_retired_is_terminal_and_missing_evidence_raises():  # T-LC-ILLEGAL
    term = evaluate_transition(LifecycleState.RETIRED)
    assert term.to_state == LifecycleState.RETIRED and not term.changed

    with pytest.raises(ValueError, match="requires a PromotionDecision"):
        evaluate_transition(LifecycleState.CANDIDATE)
    with pytest.raises(ValueError, match="requires PaperForwardEvidence"):
        evaluate_transition(LifecycleState.PAPER_FORWARD)
    with pytest.raises(ValueError, match="requires DecayEvidence"):
        evaluate_transition(LifecycleState.LIVE_SIGNAL)
