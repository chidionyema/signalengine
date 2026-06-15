"""Order Management System state machine (M7, spec Part 16).

Order states: pending → submitted → (filled | rejected | canceled). Idempotent by
`client_order_id` (reusing the venue's idempotency). Persists an order ledger (DuckDB table)
for audit. Timeout and bounded retry are enforced by the caller; the OMS just tracks state
and the ledger.
"""

from __future__ import annotations

import concurrent.futures
import datetime
from pathlib import Path
from typing import Literal

from signal_engine.execution.killswitch import KillSwitch
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.execution.venue import ExecutionVenue, Order
from signal_engine.obs._dbio import write_with_retry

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
    last_error VARCHAR
);
"""


class OMS:
    def __init__(self, store_path: Path):
        store_path.mkdir(parents=True, exist_ok=True)
        self._db = store_path / "oms.duckdb"
        write_with_retry(self._db, lambda con: con.execute(_LEDGER_SCHEMA))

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
    ) -> Order:
        """Submit an order. Idempotent on client_order_id. Bounded retry, persisted to ledger.

        `timeout_sec` is the per-attempt timeout, enforced by running each
        `venue.place_order` attempt in a worker thread and bounding the wait; a per-attempt
        timeout is treated as a transient failure and retried. The OMS retries on transient
        failures up to `max_attempts` times before giving up and recording the rejection.

        If `kill_switch` is provided, the always-on pre-trade gate runs before the venue is
        ever contacted; a rejected order is persisted (status="rejected") and returned without
        placing. When `kill_switch` is None, no pre-trade gate runs.
        """
        row = write_with_retry(
            self._db,
            lambda con: con.execute(
                "SELECT status, notional FROM oms_ledger WHERE client_order_id = ?",
                [client_order_id],
            ).fetchone(),
        )
        if row is not None:
            return venue.place_order(client_order_id, symbol, side, float(row[1]))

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
                    attempts=0,
                    last_error="pre_trade_rejected",
                )
                return rejected

        attempts = 0
        last_error = ""
        order: Order | None = None
        while attempts < max_attempts:
            attempts += 1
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
        return order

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
        write_with_retry(
            self._db,
            lambda con: con.execute(
                """
                INSERT INTO oms_ledger VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (client_order_id) DO UPDATE SET
                    status = excluded.status,
                    venue_status = excluded.venue_status,
                    attempts = excluded.attempts,
                    last_error = excluded.last_error,
                    ts = excluded.ts
                """,
                [
                    order.client_order_id, run_id, datetime.datetime.now(datetime.UTC),
                    symbol, side, float(notional), order.status, order.status,
                    attempts, last_error or "",
                ],
            ),
        )
