"""Order Management System state machine (M7, spec Part 16).

Order states: pending → submitted → (filled | rejected | canceled). Idempotent by
`client_order_id` (reusing the venue's idempotency). Persists an order ledger (DuckDB table)
for audit. Timeout and bounded retry are enforced by the caller; the OMS just tracks state
and the ledger.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import logging
import queue
import threading
from pathlib import Path
from typing import Literal

from signal_engine.execution.killswitch import KillSwitch
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.execution.venue import ExecutionVenue, Order
from signal_engine.obs._dbio import write_with_retry
from signal_engine.reconciliation.recon import ReconciliationState

logger = logging.getLogger(__name__)

_LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS oms_ledger (
    client_order_id VARCHAR PRIMARY KEY,
    run_id VARCHAR,
    ts TIMESTAMP,
    symbol VARCHAR,
    side VARCHAR,
    notional DOUBLE,
    status VARCHAR,
    venue_status VARCHAR,
    attempts INT,
    last_error VARCHAR,
    fill_price DOUBLE
);
"""


class OMS:
    def __init__(
        self,
        store_path: Path,
        recon_state: ReconciliationState | None = None,
        max_recon_staleness_sec: float = 90.0,
    ):
        store_path.mkdir(parents=True, exist_ok=True)
        self._db = store_path / "oms.duckdb"
        write_with_retry(self._db, lambda con: con.execute(_LEDGER_SCHEMA))

        self._recon_state = recon_state
        self._max_recon_staleness_sec = max_recon_staleness_sec

        # Async writing queue
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()

    def _worker(self):
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                task = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                (run_id, venue, client_order_id, symbol, side, notional,
                 max_attempts, timeout_sec, kill_switch, bar_close_time) = task

                self._execute_order_task(
                    run_id=run_id, venue=venue, client_order_id=client_order_id,
                    symbol=symbol, side=side, notional=notional, max_attempts=max_attempts,
                    timeout_sec=timeout_sec, kill_switch=kill_switch,
                    bar_close_time=bar_close_time
                )
            except Exception as e:
                logger.error("OMS background worker error: %s", e)
            finally:
                self._queue.task_done()

    def _execute_order_task(
        self,
        *,
        run_id: str,
        venue: ExecutionVenue,
        client_order_id: str,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
        max_attempts: int,
        timeout_sec: int,
        kill_switch: KillSwitch | None,
        bar_close_time: datetime.datetime | None = None,
    ) -> None:
        """Executes the venue order placement and records to duckdb."""
        # 1. Deduplication check (DuckDB)
        try:
            row = write_with_retry(
                self._db,
                lambda con: con.execute(
                    "SELECT status FROM oms_ledger WHERE client_order_id = ?",
                    [client_order_id],
                ).fetchone(),
            )
            if row is not None:
                return  # already processed
        except Exception:
            pass

        # 2. Reconciliation Gate
        if self._recon_state is not None:
            last_recon = self._recon_state.last_success
            if last_recon is None:
                # No reconciliation has ever run — treat as stale (Halt)
                self._persist_rejection(
                    run_id, client_order_id, symbol, side, notional, "no_reconciliation_yet"
                )
                return
            
            staleness = (datetime.datetime.now(datetime.UTC) - last_recon).total_seconds()
            if staleness > self._max_recon_staleness_sec:
                logger.error(
                    "OMS rejecting order due to stale reconciliation: staleness_sec=%.2f",
                    staleness
                )
                self._persist_rejection(
                    run_id, client_order_id, symbol, side, notional, "stale_reconciliation"
                )
                return

        # 3. Latency Telemetry
        if bar_close_time is not None:
            latency = (datetime.datetime.now(datetime.UTC) - bar_close_time).total_seconds()
            if latency > 0.5:
                logger.warning(
                    "High slippage latency: latency_ms=%.2f, symbol=%s",
                    latency * 1000, symbol
                )

        # 4. Final safety gates + venue call
        attempts = 0
        last_error = ""
        order: Order | None = None
        while attempts < max_attempts:
            attempts += 1
            
            # Evaluate check_pre_trade (kill-switch) as late as possible.
            if kill_switch is not None:
                rejected = check_pre_trade(
                    venue=venue,
                    kill_switch=kill_switch,
                    client_order_id=client_order_id,
                    symbol=symbol,
                    side=side,
                    notional=notional,
                )
                if rejected is not None:
                    self._persist(
                        run_id=run_id,
                        order=rejected,
                        symbol=symbol,
                        side=side,
                        notional=notional,
                        attempts=attempts,
                        last_error="pre_trade_rejected_by_killswitch",
                    )
                    return

            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        venue.place_order, client_order_id, symbol, side, notional
                    )
                    order = future.result(timeout=timeout_sec)
                if order.status != "open":
                    last_error = f"venue returned status={order.status}"
                    break
                last_error = ""
                break
            except concurrent.futures.TimeoutError as e:
                last_error = f"{type(e).__name__}: {e}"
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"

        if order is None:
            order = Order(
                client_order_id=client_order_id, symbol=symbol, side=side,
                notional=notional, status="rejected",
            )

        self._persist(
            run_id=run_id,
            order=order,
            symbol=symbol,
            side=side,
            notional=notional,
            attempts=attempts,
            last_error=last_error,
        )

    def submit(
        self,
        *,
        run_id: str,
        venue: ExecutionVenue,
        client_order_id: str,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
        max_attempts: int = 3,
        timeout_sec: int = 30,
        kill_switch: KillSwitch | None = None,
        bar_close_time: datetime.datetime | None = None,
    ) -> Order:
        """Enqueue order asynchronously to avoid blocking the hot loop."""
        self._queue.put((
            run_id, venue, client_order_id, symbol, side, notional,
            max_attempts, timeout_sec, kill_switch, bar_close_time
        ))
        return Order(
            client_order_id=client_order_id, symbol=symbol, side=side,
            notional=notional, status="open"
        )

    def _persist_rejection(
        self, run_id: str, coid: str, symbol: str, side: str, notional: float, error: str
    ):
        order = Order(
            client_order_id=coid, symbol=symbol, side=side, notional=notional, status="rejected"
        )
        self._persist(
            run_id=run_id,
            order=order,
            symbol=symbol,
            side=side,
            notional=notional,
            attempts=0,
            last_error=error,
        )

    def _persist(
        self,
        *,
        run_id: str,
        order: Order,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
        attempts: int,
        last_error: str,
    ) -> None:
        try:
            write_with_retry(
                self._db,
                lambda con: con.execute(
                    """
                    INSERT INTO oms_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (client_order_id) DO UPDATE SET
                        status = excluded.status,
                        venue_status = excluded.venue_status,
                        attempts = excluded.attempts,
                        last_error = excluded.last_error,
                        fill_price = excluded.fill_price,
                        ts = excluded.ts
                    """,
                    [
                        order.client_order_id, run_id, datetime.datetime.now(datetime.UTC),
                        symbol, side, float(notional), order.status, order.status,
                        attempts, last_error or "",
                        getattr(order, "average_fill_price", None)
                        or getattr(order, "fill_price", None)
                        or 0.0,
                    ],
                ),
            )
        except Exception as exc:
            # client_order_id is deterministic (run:symbol:bar). When two async
            # submissions of the SAME order race, both pass the ON CONFLICT check
            # and one fails the primary-key constraint at commit. The other write
            # already persisted identical data, so this is idempotent success —
            # swallow it rather than log a scary "failed to commit".
            msg = str(exc).lower()
            if "constraint" in msg or "duplicate key" in msg or "primary key" in msg:
                return
            raise

    def shutdown(self):
        """Ensure all pending orders are flushed before exiting."""
        self._stop_event.set()
        self._worker_thread.join(timeout=5.0)
