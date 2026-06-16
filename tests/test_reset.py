"""Regression tests for portfolio reset (signal_engine.ops.reset)."""

from __future__ import annotations

import datetime

import duckdb

from signal_engine.ops.reset import reset_portfolio


def _seed_obs(obs_path):
    """Create an obs.duckdb that mirrors the live daemon: equity in `metrics`."""
    con = duckdb.connect(str(obs_path))
    con.execute(
        "CREATE TABLE metrics ("
        "run_id VARCHAR, ts TIMESTAMP, name VARCHAR, value DOUBLE, tags VARCHAR)"
    )
    now = datetime.datetime(2026, 6, 16, 12, 0, 0)
    # equity series the dashboard charts
    for i in range(5):
        con.execute(
            "INSERT INTO metrics VALUES (?, ?, 'equity', ?, '{\"strategy\": \"portfolio\"}')",
            ["run1", now + datetime.timedelta(minutes=i), 9000.0 + i],
        )
    # an unrelated validation metric that must survive
    con.execute(
        "INSERT INTO metrics VALUES ('run1', ?, 'oos_sharpe_raw', 1.23, '{}')", [now]
    )
    # heartbeats (freshness markers) must be cleared on reset
    con.execute("CREATE TABLE heartbeats (job VARCHAR, ts TIMESTAMP, note VARCHAR)")
    con.execute("INSERT INTO heartbeats VALUES ('forward_daemon', ?, NULL)", [now])
    con.commit()
    con.close()


def test_reset_clears_equity_from_metrics_table(tmp_path):
    """T-RESET: equity rows in `metrics` are cleared (the real dashboard source).

    Regression: reset used to DELETE FROM equity_curve, a table the live schema
    never creates, so equity samples survived and the dashboard kept showing the
    pre-reset curve.
    """
    store = tmp_path
    obs_path = store / "obs.duckdb"
    _seed_obs(obs_path)

    reset_portfolio(store)

    con = duckdb.connect(str(obs_path), read_only=True)
    equity_rows = con.execute("SELECT COUNT(*) FROM metrics WHERE name = 'equity'").fetchone()[0]
    other_rows = con.execute("SELECT COUNT(*) FROM metrics WHERE name != 'equity'").fetchone()[0]
    heartbeat_rows = con.execute("SELECT COUNT(*) FROM heartbeats").fetchone()[0]
    con.close()

    assert equity_rows == 0, "equity rows must be cleared so the dashboard reads a fresh $10k"
    assert other_rows == 1, "non-equity metrics must be preserved"
    assert heartbeat_rows == 0, "heartbeats must be cleared so freshness starts from the new run"


def test_reset_backs_up_then_deletes_venue_state(tmp_path):
    """T-RESET-BACKUP: venue_state.json is backed up before deletion (reversible)."""
    store = tmp_path
    (store / "venue_state.json").write_text('{"cash": 9000.0}')

    reset_portfolio(store)

    assert not (store / "venue_state.json").exists(), "live venue_state must be removed"
    backups = list((store / "portfolio_backups").glob("*/venue_state.json"))
    assert len(backups) == 1, "venue_state must be backed up exactly once"
    assert backups[0].read_text() == '{"cash": 9000.0}'


def test_reset_survives_missing_obs(tmp_path):
    """T-RESET-EMPTY: reset on an empty store does not crash."""
    reset_portfolio(tmp_path)  # no files at all — must be a clean no-op
    assert (tmp_path / "portfolio_backups").exists()
