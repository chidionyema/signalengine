"""Order Management System state machine (M7, spec Part 16).

Order states: pending → submitted → (filled | rejected | canceled). Idempotent by
`client_order_id` (reusing the venue's idempotency). Persists an order ledger (DuckDB table)
for audit. Timeout and bounded retry are enforced by the caller; the OMS just tracks state
and the ledger.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Literal

import duckdb

from signal_engine.execution.venue import ExecutionVenue, Order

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
        with duckdb.connect(str(self._db)) as con:
            con.execute(_LEDGER_SCHEMA)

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
    ) -> Order:
        """Submit an order. Idempotent on client_order_id. Bounded retry, persisted to ledger.

        `timeout_sec` is the per-attempt timeout; the caller is expected to enforce the
        overall orchestration time budget. The OMS retries on transient failures up to
        `max_attempts` times before giving up and recording the rejection.
        """
        with duckdb.connect(str(self._db)) as con:
            row = con.execute(
                "SELECT status, notional FROM oms_ledger WHERE client_order_id = ?",
                [client_order_id],
            ).fetchone()
            if row is not None:
                return venue.place_order(client_order_id, symbol, side, float(row[1]))

        attempts = 0
        last_error = ""
        order: Order | None = None
        while attempts < max_attempts:
            attempts += 1
            try:
                order = venue.place_order(client_order_id, symbol, side, notional)
                if order.status != "open":
                    last_error = f"venue returned status={order.status}"
                    break
                last_error = ""
                break
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"

        if order is None:
            order = Order(
                client_order_id=client_order_id, symbol=symbol, side=side,
                notional=notional, status="rejected",
            )

        with duckdb.connect(str(self._db)) as con:
            con.execute(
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
                    client_order_id, run_id, datetime.datetime.now(datetime.UTC),
                    symbol, side, float(notional), order.status, order.status,
                    attempts, last_error or "",
                ],
            )
        return order
