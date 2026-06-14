"""M4 acceptance — correlation-aware portfolio combine (spec Part 9).

Proof IDs (mapped in docs/VERIFICATION_MATRIX.md):
  T-DEDUP      two 'secretly the same' strategies share one bet's worth of weight, not two.
  T-DUP-FLAG   detect_duplicates surfaces the redundant pair and not the independent one.
  T-VOLTARGET  a single strategy is sized so the book runs at the target volatility.
  T-LEV-CAP    gross leverage never exceeds the configured cap.
  T-RAGGED     ragged / degenerate input fails loud rather than guessing.
"""

from __future__ import annotations

import math

import pytest

from signal_engine.portfolio.risk import correlation_combine, detect_duplicates

N = 250


def _wave(period: float, phase: float = 0.0) -> list[float]:
    return [math.sin(2 * math.pi * i / period + phase) * 0.02 for i in range(N)]


def test_duplicate_strategies_share_one_bet():  # T-DEDUP
    # A and A_copy are identical (corr=1); B has a different period (≈uncorrelated).
    a = _wave(11)
    b = _wave(7, phase=1.3)
    res = correlation_combine(
        {"A": a, "A_copy": list(a), "B": b}, target_vol=0.10, max_leverage=10.0
    )
    w = res.weights
    cluster = abs(w["A"]) + abs(w["A_copy"])
    independent = abs(w["B"])
    # The duplicated cluster must get ≈ one independent bet's worth, not double.
    assert cluster == pytest.approx(independent, rel=0.20), (cluster, independent)


def test_detect_duplicates_flags_only_the_pair():  # T-DUP-FLAG
    a = _wave(11)
    dups = detect_duplicates({"A": a, "A_copy": list(a), "B": _wave(7, 1.3)}, threshold=0.95)
    pairs = {frozenset((x, y)) for x, y, _ in dups}
    assert frozenset(("A", "A_copy")) in pairs
    assert frozenset(("A", "B")) not in pairs
    assert frozenset(("A_copy", "B")) not in pairs


def test_single_strategy_hits_vol_target():  # T-VOLTARGET
    # One strategy, generous leverage cap so vol-targeting is unconstrained.
    res = correlation_combine({"only": _wave(11)}, target_vol=0.10, max_leverage=100.0)
    # Book vol = |w| * strategy_vol; after sizing it should equal the target.
    realised = abs(res.weights["only"]) * res.realised_vol
    assert realised == pytest.approx(0.10, rel=1e-6)


def test_leverage_cap_is_hard():  # T-LEV-CAP
    # Very low-vol series => vol-targeting wants huge leverage; the cap must bind.
    tiny = [0.0001 * math.sin(2 * math.pi * i / 9) for i in range(N)]
    res = correlation_combine({"x": tiny, "y": _wave(13)}, target_vol=0.50, max_leverage=2.0)
    assert res.gross == pytest.approx(2.0, rel=1e-9)
    assert sum(abs(v) for v in res.weights.values()) == pytest.approx(2.0, rel=1e-9)


def test_ragged_input_fails_loud():  # T-RAGGED
    with pytest.raises(ValueError, match="equal length"):
        correlation_combine({"a": [0.1, 0.2, 0.3], "b": [0.1, 0.2]})
    with pytest.raises(ValueError, match="at least one"):
        correlation_combine({})
