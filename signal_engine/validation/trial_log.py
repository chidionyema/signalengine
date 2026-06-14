import datetime
import json
from typing import Any

import duckdb

from signal_engine.config import get_settings


def log_trial(
    run_id: str,
    strategy_name: str,
    params: dict[str, Any],
    metric_name: str,
    sharpe: float,
    dsr: float | None = None,
    ts: datetime.datetime | None = None,
) -> None:
    """
    Appends every evaluated configuration to the DuckDB trial log.
    This fulfills the requirement of tracking multiple testing for DSR.
    """
    settings = get_settings()
    db_path = settings.store_path / "metrics.duckdb"

    if ts is None:
        ts = datetime.datetime.now(datetime.UTC)

    # Serialize params to JSON for storage
    params_json = json.dumps(params)

    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS trials (
                run_id VARCHAR,
                strategy VARCHAR,
                params VARCHAR,
                metric VARCHAR,
                sharpe DOUBLE,
                dsr DOUBLE,
                ts TIMESTAMP
            )
            """
        )

        con.execute(
            "INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?)",
            [run_id, strategy_name, params_json, metric_name, sharpe, dsr, ts],
        )


def get_trial_count(strategy_name: str) -> int:
    """Retrieve the number of logged trials for a strategy."""
    settings = get_settings()
    db_path = settings.store_path / "metrics.duckdb"

    try:
        with duckdb.connect(str(db_path)) as con:
            res = con.execute(
                "SELECT COUNT(*) FROM trials WHERE strategy = ?", [strategy_name]
            ).fetchone()
            if res:
                return int(res[0])
            return 0
    except duckdb.CatalogException:
        # Table might not exist yet
        return 0
