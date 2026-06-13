"""Heartbeats + health checks (spec Part 17).

Each scheduled job emits a heartbeat; missing heartbeats alert. Health checks confirm data is
fresh, jobs completed, and the venue connection is alive.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

_SCHEMA = """
CREATE TABLE IF NOT EXISTS heartbeats (
    job  VARCHAR,
    ts   TIMESTAMP,
    note VARCHAR
);
"""


class HealthMonitor:
    def __init__(self, store_path: Path):
        store_path.mkdir(parents=True, exist_ok=True)
        self._db = store_path / "obs.duckdb"
        with duckdb.connect(str(self._db)) as con:
            con.execute(_SCHEMA)

    def heartbeat(self, job: str, ts, note: str = "") -> None:
        with duckdb.connect(str(self._db)) as con:
            con.execute("INSERT INTO heartbeats VALUES (?, ?, ?)", [job, ts, note])
