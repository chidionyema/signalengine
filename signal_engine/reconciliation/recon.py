import logging
from dataclasses import dataclass

from signal_engine.execution.venue import ExecutionVenue


@dataclass
class ReconReport:
    ledger_match: bool
    cash_delta: float
    position_mismatches: dict[str, float]
    slippage_realised_vs_modelled: float
    tracking_ratio: float


def reconcile_ledger(
    internal_cash: float,
    internal_positions: dict[str, float],
    venue: ExecutionVenue,
) -> tuple[bool, float, dict[str, float]]:
    """
    Compare internal ledger against venue account.
    Returns (match_status, cash_delta, position_mismatches).
    """
    logger = logging.getLogger("recon")

    venue_account = venue.account()
    venue_cash = venue_account.get("cash", 0.0)

    cash_delta = venue_cash - internal_cash

    venue_positions = {p.symbol: p.notional for p in venue.positions()}

    mismatches = {}

    # Check all internal positions
    for sym, internal_notional in internal_positions.items():
        venue_notional = venue_positions.get(sym, 0.0)
        if abs(venue_notional - internal_notional) > 1e-6:
            mismatches[sym] = venue_notional - internal_notional

    # Check if venue has positions we don't
    for sym, venue_notional in venue_positions.items():
        if sym not in internal_positions and venue_notional != 0:
            mismatches[sym] = venue_notional

    match = (abs(cash_delta) < 1e-6) and (len(mismatches) == 0)

    if not match:
        logger.warning(
            f"Ledger mismatch. Cash delta: {cash_delta}. Position mismatches: {mismatches}"
        )

    return match, cash_delta, mismatches


def reconcile_costs(
    modelled_cost: float,
    realised_cost: float,
) -> float:
    """
    Compare modelled vs realised costs.
    Returns the gap (slippage_realised_vs_modelled).
    Positive gap means realised was higher than modelled.
    """
    gap = realised_cost - modelled_cost
    logger = logging.getLogger("recon")
    logger.info(f"Cost recon. Modelled: {modelled_cost}, Realised: {realised_cost}, Gap: {gap}")
    return gap


def detect_overfit(
    backtest_expected_return: float,
    paper_forward_return: float,
) -> float:
    """
    Seed for overfit detector.
    Compares paper-forward P&L to backtest expectation.
    Returns tracking ratio.
    """
    if backtest_expected_return == 0:
        return 0.0

    tracking_ratio = paper_forward_return / backtest_expected_return

    logger = logging.getLogger("recon")
    logger.info(f"Overfit check. Tracking Ratio: {tracking_ratio}")

    if tracking_ratio < 0.5:
        logger.warning(f"Potential overfit. Tracking ratio low: {tracking_ratio}")

    return tracking_ratio


def run_full_reconciliation(
    internal_cash: float,
    internal_positions: dict[str, float],
    venue: ExecutionVenue,
    modelled_cost: float,
    realised_cost: float,
    backtest_expected_return: float,
    paper_forward_return: float,
) -> ReconReport:
    """Runs all reconciliation checks and returns a combined report."""
    match, cash_delta, pos_mismatches = reconcile_ledger(internal_cash, internal_positions, venue)
    cost_gap = reconcile_costs(modelled_cost, realised_cost)
    tracking_ratio = detect_overfit(backtest_expected_return, paper_forward_return)

    return ReconReport(
        ledger_match=match,
        cash_delta=cash_delta,
        position_mismatches=pos_mismatches,
        slippage_realised_vs_modelled=cost_gap,
        tracking_ratio=tracking_ratio,
    )
