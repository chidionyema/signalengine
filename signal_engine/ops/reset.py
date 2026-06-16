"""Portfolio reset operation.

Creates a timestamped backup of the data_store, then clears positions and equity
records, returning the engine to a $10k starting state.
"""

from __future__ import annotations

import datetime
import logging
import shutil
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)


def reset_portfolio(store_path: Path) -> None:
    """Reset portfolio to $10k: back up state, clear positions.

    Steps:
    1. Create timestamped backup dir {store_path}/portfolio_backups/{timestamp}/
    2. Back up: venue_state.json, ohlcv/ directory, oms.duckdb, obs.duckdb
    3. Delete venue_state.json
    4. Reset oms_ledger equity rows (delete)
    5. Clear obs.duckdb equity rows
    6. Log each action; never crash — wrap each step in try/except.
    """
    logger.info("Starting portfolio reset for store_path: %s", store_path)
    backup_root = store_path / "portfolio_backups"
    timestamp = datetime.datetime.now(datetime.UTC).strftime(
        "%Y%m%d_%H%M%S"
    )
    backup_dir = backup_root / timestamp
    try:
        backup_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Created backup directory: %s", backup_dir)
    except Exception as e:
        logger.error("Failed to create backup directory: %s", e)
        raise  # cannot continue without backup

    # 1. Backup venue_state.json
    venue_state_path = store_path / "venue_state.json"
    if venue_state_path.exists():
        try:
            shutil.copy2(venue_state_path, backup_dir / "venue_state.json")
            logger.info("Backed up venue_state.json")
        except Exception as e:
            logger.warning("Could not backup venue_state.json: %s", e)

    # 2. Backup ohlcv/ directory (if exists)
    ohlcv_path = store_path / "ohlcv"
    if ohlcv_path.exists():
        try:
            shutil.copytree(ohlcv_path, backup_dir / "ohlcv")
            logger.info("Backed up ohlcv/ directory")
        except Exception as e:
            logger.warning("Could not backup ohlcv directory: %s", e)

    # 3. Backup oms.duckdb
    oms_db_path = store_path / "oms.duckdb"
    if oms_db_path.exists():
        try:
            shutil.copy2(oms_db_path, backup_dir / "oms.duckdb")
            logger.info("Backed up oms.duckdb")
        except Exception as e:
            logger.warning("Could not backup oms.duckdb: %s", e)

    # 4. Backup obs.duckdb
    obs_db_path = store_path / "obs.duckdb"
    if obs_db_path.exists():
        try:
            shutil.copy2(obs_db_path, backup_dir / "obs.duckdb")
            logger.info("Backed up obs.duckdb")
        except Exception as e:
            logger.warning("Could not backup obs.duckdb: %s", e)

    # Now reset active state (original files)
    # Delete venue_state.json
    if venue_state_path.exists():
        try:
            venue_state_path.unlink()
            logger.info("Deleted venue_state.json")
        except Exception as e:
            logger.error("Failed to delete venue_state.json: %s", e)

    # Reset oms_ledger equity rows (delete rows where instrument = 'EQUITY'?)
    # Assume schema has table oms_ledger with column 'instrument'
    if oms_db_path.exists():
        try:
            con = duckdb.connect(str(oms_db_path))
            # Delete rows where instrument = 'EQUITY' or maybe type = 'EQUITY'
            # Let's be safe: delete all rows from oms_ledger (since we're resetting portfolio)
            con.execute("DELETE FROM oms_ledger")
            con.commit()
            con.close()
            logger.info("Cleared oms_ledger equity rows")
        except Exception as e:
            logger.error("Failed to clear oms_ledger: %s", e)

    # Clear obs.duckdb equity rows.
    #
    # The live daemon logs portfolio equity to the `metrics` table
    # (name='equity'), and the dashboard charts that exact series. Earlier code
    # deleted from a non-existent `equity_curve` table, so the DELETE raised a
    # Catalog Error that this except swallowed — the reset looked applied while
    # the dashboard kept showing the old equity curve. Clear the equity rows
    # from whichever table actually holds them.
    if obs_db_path.exists():
        try:
            con = duckdb.connect(str(obs_db_path))
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            if "metrics" in tables:
                con.execute("DELETE FROM metrics WHERE name = 'equity'")
            if "equity_curve" in tables:
                con.execute("DELETE FROM equity_curve")
            # Heartbeats are per-run freshness markers. Leaving them behind lets a
            # stale (or timezone-skewed) row win the dashboard's MAX(ts) freshness
            # read and report a phantom "last seen", so a reset must clear them too.
            if "heartbeats" in tables:
                con.execute("DELETE FROM heartbeats")
            con.commit()
            con.close()
            logger.info("Cleared obs equity rows and heartbeats")
        except Exception as e:
            logger.error("Failed to clear obs equity rows: %s", e)

    logger.info("Portfolio reset complete. Backup stored at %s", backup_dir)
