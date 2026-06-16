"""Heartbeats + health checks (spec Part 17, Phase 4).

Each scheduled job emits a heartbeat; missing heartbeats alert.
Health checks confirm data is fresh, jobs completed, and the DuckDB files are intact.

Health endpoint: GET /health → JSON report.
Used by:
  • docker-compose healthcheck (curls this endpoint every hour)
  • the dashboard's system health indicator
  • the promotion gate's startup guard
"""

from __future__ import annotations

import datetime
from pathlib import Path

import duckdb

from ._dbio import to_naive_utc, write_with_retry

_SCHEMA = """
CREATE TABLE IF NOT EXISTS heartbeats (
    job  VARCHAR,
    ts   TIMESTAMP,
    note VARCHAR
);
"""


class HealthMonitor:
    """Record and query heartbeats from scheduled jobs."""

    def __init__(self, store_path: Path):
        store_path.mkdir(parents=True, exist_ok=True)
        self._db = store_path / "obs.duckdb"
        # No read-write connect here: readers (the dashboard health panel, the API
        # /health endpoint) construct this too and must not take a cross-process write
        # lock. The table is created lazily on the first heartbeat() (the only writer).

    def heartbeat(self, job: str, ts, note: str = "") -> None:
        ts = to_naive_utc(ts)
        def _write(con: duckdb.DuckDBPyConnection) -> None:
            con.execute(_SCHEMA)
            con.execute("INSERT INTO heartbeats VALUES (?, ?, ?)", [job, ts, note])

        write_with_retry(self._db, _write)

    def last_heartbeat(self, job: str) -> datetime.datetime | None:
        """Return the most recent heartbeat timestamp for `job`, or None if none exist."""
        with duckdb.connect(str(self._db), read_only=True) as con:
            try:
                row = con.execute(
                    "SELECT MAX(ts) FROM heartbeats WHERE job = ?",
                    [job],
                ).fetchone()
                return row[0] if row and row[0] else None
            except Exception:
                return None

    def stale_jobs(self, ttl_hours: float = 25.0) -> list[str]:
        """Return job names whose last heartbeat is older than `ttl_hours`."""
        cutoff = to_naive_utc(
            datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=ttl_hours)
        )
        with duckdb.connect(str(self._db), read_only=True) as con:
            try:
                rows = con.execute(
                    """
                    SELECT job FROM (
                        SELECT job, MAX(ts) AS last_ts FROM heartbeats GROUP BY job
                    )
                    WHERE last_ts < ?
                    """,
                    [cutoff],
                ).fetchall()
                return [r[0] for r in rows]
            except Exception:
                return []


# ---------------------------------------------------------------------------
# DuckDB integrity checker
# ---------------------------------------------------------------------------

def _check_db_integrity(db_path: Path) -> dict[str, bool | str]:
    """Run basic integrity checks on one DuckDB file.

    Returns ``{ok: bool, error: str|None}`` where ``ok=True`` means the file
    opens cleanly and basic queries succeed.
    """
    if not db_path.exists():
        return {"ok": False, "error": f"file not found: {db_path}"}

    if db_path.stat().st_size == 0:
        return {"ok": False, "error": f"file is empty: {db_path}"}

    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            con.execute("SELECT 1").fetchone()
        return {"ok": True, "error": None}  # type: ignore[dict-item]
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Full health check (used by dashboard, health endpoint, promotion gate)
# ---------------------------------------------------------------------------

def health_check(
    store_path: Path,
    *,
    ttl_hours: float = 25.0,
) -> dict:
    """
    Run the full health check and return a structured report.

    The report is designed to be returned directly as a JSON HTTP response.

    Fields:
        healthy          bool:  True only if no issues were found.
        issues           list:  human-readable descriptions of each problem.
        last_heartbeat    str:  ISO timestamp of the most recent heartbeat, or null.
        stale_jobs       list:  job names whose last heartbeat exceeds ttl_hours.
        duckdb_integrity dict: per-database integrity results.
        checked_at       str:  ISO timestamp of this check.
    """
    issues: list[str] = []
    # Use timezone-aware UTC for compatibility with Python < 3.11
    utc_now = datetime.datetime.now(datetime.UTC)
    checked_at = utc_now.isoformat()

    # Check heartbeats
    monitor = HealthMonitor(store_path)
    last_hb = (
        monitor.last_heartbeat("daemon")
        or monitor.last_heartbeat("run_paper")
        or monitor.last_heartbeat("run_m1")
    )

    # stale_jobs needs fixing too
    stale = monitor.stale_jobs(ttl_hours=ttl_hours)

    if stale:
        issues.append(f"stale jobs (no heartbeat in {ttl_hours}h): {', '.join(stale)}")

    # Check DuckDB integrity
    db_names = ["obs.duckdb", "fits.duckdb", "llm_features.duckdb", "oms.duckdb"]
    duckdb_integrity: dict[str, bool | str] = {}
    for name in db_names:
        result = _check_db_integrity(store_path / name)
        duckdb_integrity[name] = result["ok"]
        if not result["ok"]:
            issues.append(f"duckdb integrity ({name}): {result['error']}")

    # Check OHLCV data freshness (at least one parquet file modified recently)
    ohlcv_dir = store_path / "ohlcv"
    data_stale = True
    if ohlcv_dir.exists():
        try:
            files = list(ohlcv_dir.rglob("*.parquet"))
            if files:
                latest_mtime = max(f.stat().st_mtime for f in files)
                age_hours = (datetime.datetime.now().timestamp() - latest_mtime) / 3600
                data_stale = age_hours > ttl_hours
                if data_stale:
                    issues.append(
                        f"OHLCV data is {age_hours:.1f}h old (> {ttl_hours}h stale threshold)"
                    )
        except Exception as exc:
            issues.append(f"could not check OHLCV data age: {exc}")

    return {
        "healthy": len(issues) == 0,
        "issues": issues,
        "stale_jobs": stale,
        "duckdb_integrity": duckdb_integrity,
        "ohlcv_data_stale": data_stale,
        "last_heartbeat": str(last_hb) if last_hb else None,
        "checked_at": checked_at,
        "store_path": str(store_path),
    }


# ---------------------------------------------------------------------------
# FastAPI-compatible health endpoint (can be mounted in api/app.py)
# ---------------------------------------------------------------------------

def health_endpoint(store_path: Path | None = None) -> dict:
    """HTTP-safe health check wrapper; returns the same dict as ``health_check``."""
    from signal_engine.config import get_settings

    if store_path is None:
        store_path = get_settings().store_path
    return health_check(store_path)
