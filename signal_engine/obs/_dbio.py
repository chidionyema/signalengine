"""Shared DuckDB write helper: retry on cross-process lock conflicts.

DuckDB allows many read-only openers OR a single read-write opener per file
(single-writer-per-file across processes). When a reader (the dashboard, the API
``/health`` endpoint) holds a read-only connection at the instant a writer (the daemon)
opens read-write, the writer raises an IOException ("Could not set lock"). A reader that
reopens in a tight loop releases the lock only in brief windows between connections, so
the writer must POLL frequently (short, constant delay) to grab the lock the instant it
frees — exponential backoff sleeps through those windows and starves the writer. NB:
DuckDB errors are NOT ``OSError`` — they subclass ``duckdb.Error``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import duckdb

T = TypeVar("T")

_LOCK_HINT = "lock"


def write_with_retry(
    db_path: Path,
    fn: Callable[[duckdb.DuckDBPyConnection], T],
    *,
    attempts: int = 120,
    delay: float = 0.05,
) -> T:
    """Open ``db_path`` read-write, run ``fn(con)``, polling past lock contention.

    Retries only DuckDB lock conflicts (a concurrent opener) with a short constant
    delay, so the writer reliably catches the gap when a tight-looping reader releases
    the lock. Any other error propagates immediately. Default budget is
    ``attempts * delay`` = ~6s of polling. Raises the last lock error if it never frees.
    """
    last_err: duckdb.Error | None = None
    for _ in range(attempts):
        try:
            with duckdb.connect(str(db_path)) as con:
                return fn(con)
        except duckdb.Error as exc:
            if _LOCK_HINT not in str(exc).lower():
                raise
            last_err = exc
            time.sleep(delay)
    assert last_err is not None
    raise last_err
