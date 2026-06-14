"""Promotion gate (spec Part 6, F6.9).

A strategy advances from *candidate* to *backtest-validated* only if it passes **every**
criterion the harness can measure offline:

  1. positive net-of-cost walk-forward performance,
  2. positive net-of-cost CPCV performance (purged/embargoed — the leakage-controlled view),
  3. a Deflated Sharpe that stays significant given the trial count,
  4. it clears costs with margin (F5.5 — marginal-after-cost edges are no edge),
  5. its edge sits on a broad parameter plateau (F6.7), and
  6. it survives across market regimes (F6.7).

Fail any one and it does not advance. This is a pure composition of already-computed
primitives so each criterion can be exercised in isolation (T-GATE).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reasons: dict[str, bool] = field(default_factory=dict)  # criterion -> passed
    details: dict[str, float] = field(default_factory=dict)

    @property
    def failed_criteria(self) -> list[str]:
        return [k for k, ok in self.reasons.items() if not ok]


def evaluate_promotion(
    *,
    wf_net_sharpe: float,
    cpcv_net_sharpe: float,
    dsr: float,
    cost_margin_ok: bool,
    plateau_ok: bool,
    regime_ok: bool,
    dsr_threshold: float = 0.95,
) -> PromotionDecision:
    """Combine the six promotion criteria; promote only if all pass."""
    reasons = {
        "wf_positive": wf_net_sharpe > 0.0,
        "cpcv_positive": cpcv_net_sharpe > 0.0,
        "dsr_significant": dsr >= dsr_threshold,
        "cost_margin": bool(cost_margin_ok),
        "plateau": bool(plateau_ok),
        "regime": bool(regime_ok),
    }
    details = {
        "wf_net_sharpe": float(wf_net_sharpe),
        "cpcv_net_sharpe": float(cpcv_net_sharpe),
        "dsr": float(dsr),
        "dsr_threshold": float(dsr_threshold),
    }
    return PromotionDecision(
        promoted=all(reasons.values()),
        reasons=reasons,
        details=details,
    )
