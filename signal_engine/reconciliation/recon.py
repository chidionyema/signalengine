import datetime
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from signal_engine.execution.killswitch import KillSwitch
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


class ReconciliationState:
    """Thread-safe container for the last successful reconciliation timestamp."""

    def __init__(self):
        self._last_success: datetime.datetime | None = None
        self._lock = threading.Lock()

    def record_success(self, ts: datetime.datetime | None = None):
        """Update the last success timestamp (defaults to now)."""
        with self._lock:
            self._last_success = ts or datetime.datetime.now(datetime.UTC)

    @property
    def last_success(self) -> datetime.datetime | None:
        with self._lock:
            return self._last_success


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
    Tracking Ratio = Realised Paper Return / Backtest Expectation.
    Returns tracking ratio. 0.8-1.2 is the target band.
    """
    if abs(backtest_expected_return) < 1e-9:
        return 1.0 if abs(paper_forward_return) < 1e-9 else 0.0

    tracking_ratio = paper_forward_return / backtest_expected_return

    logger = logging.getLogger("recon")
    logger.info(f"Overfit check. Tracking Ratio: {tracking_ratio:.4f}")

    # The band check only means something once there is a realised forward return
    # to compare. Early in a run paper_forward_return is ~0 (no closed forward P&L
    # yet) while the backtest expectation is a small non-zero placeholder, so the
    # ratio is trivially ~0 and outside the band on EVERY cycle — that is noise,
    # not an overfit signal. Only warn when both sides carry real signal.
    if abs(paper_forward_return) < 1e-9:
        logger.debug("Tracking ratio not yet meaningful (no realised forward return)")
    elif tracking_ratio < 0.8 or tracking_ratio > 1.2:
        logger.warning(f"Tracking ratio outside [0.8, 1.2] band: {tracking_ratio:.4f}")

    return tracking_ratio


class ShadowTracker:
    def __init__(self, store_path: Path):
        self._db = store_path / "shadow_tracking.duckdb"
        self._ensure_schema()

    def _ensure_schema(self):
        from signal_engine.obs._dbio import ensure_schema
        ensure_schema(
            self._db,
            "CREATE TABLE IF NOT EXISTS shadow_tracking ("
            "ts TIMESTAMP, strategy_name VARCHAR, backtest_expected DOUBLE, "
            "paper_actual DOUBLE, tracking_ratio DOUBLE, PRIMARY KEY (ts, strategy_name)"
            ");"
        )

    def record(self, strategy_name: str, expected: float, actual: float):
        import datetime

        from signal_engine.obs._dbio import write_with_retry
        if abs(expected) < 1e-9:
            ratio = 1.0 if abs(actual) < 1e-9 else 0.0
        else:
            ratio = actual / expected

        now = datetime.datetime.now(datetime.UTC)
        write_with_retry(
            self._db,
            lambda con: con.execute(
                "INSERT OR REPLACE INTO shadow_tracking VALUES (?, ?, ?, ?, ?)",
                [now, strategy_name, expected, actual, ratio]
            )
        )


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


def recon_halt_on_mismatch(
    report: ReconReport,
    kill_switch: KillSwitch,
    *,
    position_tolerance: float = 1e-6,
    cash_tolerance: float = 1e-6,
) -> bool:
    """Trip the kill-switch if reconciliation failed. Returns True if tripped.

    A "failed" reconciliation is one with:
      - `ledger_match == False`, OR
      - any position mismatch with |delta| > position_tolerance, OR
      - |cash_delta| > cash_tolerance.

    The kill-switch is the safety primitive: once tripped, all pre-trade-gated orders reject.
    """
    if not report.ledger_match:
        kill_switch.trip(
            f"recon_mismatch: cash_delta={report.cash_delta}, "
            f"mismatches={report.position_mismatches}"
        )
        return True
    if any(abs(v) > position_tolerance for v in report.position_mismatches.values()):
        kill_switch.trip(f"recon_position_mismatch: {report.position_mismatches}")
        return True
    if abs(report.cash_delta) > cash_tolerance:
        kill_switch.trip(f"recon_cash_mismatch: {report.cash_delta}")
        return True
    return False
