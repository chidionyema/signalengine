"""Regression: obs DBs store naive-UTC, never local-shifted wall-clock.

DuckDB's TIMESTAMP column is tz-naive. Binding a tz-AWARE datetime makes the
client convert the instant to the session-local zone and strip tzinfo, so a
12:00 UTC heartbeat lands as 13:00 in BST (+1h skew) and the dashboard reads a
"last cycle" timestamp in the future. HealthMonitor.heartbeat and
MetricsSink.record now normalise through to_naive_utc so storage matches the
engine's naive-UTC convention regardless of the caller's tz.
"""

import datetime

import duckdb

from signal_engine.obs._dbio import to_naive_utc
from signal_engine.obs.health import HealthMonitor
from signal_engine.obs.metrics_sink import MetricsSink


def test_to_naive_utc_offsets_and_passthrough():
    aware = datetime.datetime(2026, 6, 16, 12, 0, tzinfo=datetime.UTC)
    assert to_naive_utc(aware) == datetime.datetime(2026, 6, 16, 12, 0)
    assert to_naive_utc(aware).tzinfo is None
    bst = datetime.datetime(
        2026, 6, 16, 13, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=1))
    )
    assert to_naive_utc(bst) == datetime.datetime(2026, 6, 16, 12, 0)
    naive = datetime.datetime(2026, 6, 16, 12, 0)
    assert to_naive_utc(naive) == naive


def test_heartbeat_stores_naive_utc_wall_clock(tmp_path):
    aware = datetime.datetime(2026, 6, 16, 12, 0, 0, tzinfo=datetime.UTC)
    HealthMonitor(tmp_path).heartbeat("forward_daemon", aware)
    with duckdb.connect(str(tmp_path / "obs.duckdb"), read_only=True) as con:
        stored = con.execute(
            "SELECT ts FROM heartbeats WHERE job = 'forward_daemon'"
        ).fetchone()[0]
    # Must be the UTC wall-clock (12:00), not the local-shifted value.
    assert stored == datetime.datetime(2026, 6, 16, 12, 0, 0)
    assert stored.tzinfo is None


def test_metrics_record_stores_naive_utc_wall_clock(tmp_path):
    aware = datetime.datetime(2026, 6, 16, 12, 0, 0, tzinfo=datetime.UTC)
    MetricsSink(tmp_path).record("run", aware, "equity", 10000.0, strategy="portfolio")
    with duckdb.connect(str(tmp_path / "obs.duckdb"), read_only=True) as con:
        stored = con.execute(
            "SELECT ts FROM metrics WHERE name = 'equity'"
        ).fetchone()[0]
    assert stored == datetime.datetime(2026, 6, 16, 12, 0, 0)
    assert stored.tzinfo is None
