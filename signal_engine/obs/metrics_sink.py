"""Time-series metrics sink (spec Part 17).

A lightweight DuckDB-backed store is enough for the vertical slice; Prometheus/Grafana can
be added later. Tracks per-strategy and portfolio metrics: P&L, Sharpe (deflated), drawdown,
turnover, realised-vs-modelled slippage, live-vs-backtest tracking, data freshness, LLM spend.
"""

from __future__ import annotations

import json
from pathlib import Path

from ._dbio import to_naive_utc, write_with_retry

_SCHEMA = """
CREATE TABLE IF NOT EXISTS metrics (
    run_id   VARCHAR,
    ts       TIMESTAMP,
    name     VARCHAR,
    value    DOUBLE,
    tags     VARCHAR
);
"""


class MetricsSink:
    """Append-only metrics into a DuckDB file under the local store."""

    def __init__(self, store_path: Path):
        store_path.mkdir(parents=True, exist_ok=True)
        self._db = store_path / "obs.duckdb"
        write_with_retry(self._db, lambda con: con.execute(_SCHEMA))

    def record(self, run_id: str, ts, name: str, value: float, **tags: object) -> None:
        ts = to_naive_utc(ts)
        write_with_retry(
            self._db,
            lambda con: con.execute(
                "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
                [run_id, ts, name, float(value), json.dumps(tags)],
            ),
        )
