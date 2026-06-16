import datetime
from pathlib import Path

import duckdb
import pytest

from signal_engine.execution.killswitch import KillSwitch
from signal_engine.reconciliation.recon import (
    ReconReport,
    ShadowTracker,
    recon_halt_on_mismatch,
)


def test_shadow_tracker_recording(tmp_path: Path):
    tracker = ShadowTracker(tmp_path)
    tracker.record("strat_1", 0.01, 0.009) # 0.9 ratio
    tracker.record("strat_1", 0.01, 0.012) # 1.2 ratio

    with duckdb.connect(str(tmp_path / "shadow_tracking.duckdb"), read_only=True) as con:
        rows = con.execute("SELECT * FROM shadow_tracking ORDER BY ts ASC").fetchall()

    assert len(rows) == 2
    assert rows[0][1] == "strat_1"
    assert rows[0][4] == pytest.approx(0.9)
    assert rows[1][4] == pytest.approx(1.2)

def test_recon_halt_on_mismatch():
    ks = KillSwitch()

    # 1. Match
    report = ReconReport(
        ledger_match=True,
        cash_delta=0.0,
        position_mismatches={},
        slippage_realised_vs_modelled=0.0,
        tracking_ratio=1.0
    )
    assert recon_halt_on_mismatch(report, ks) is False
    assert ks.is_tripped() is False

    # 2. Cash mismatch
    report.cash_delta = 10.0
    report.ledger_match = False
    assert recon_halt_on_mismatch(report, ks) is True
    assert ks.is_tripped() is True
    assert "cash_delta=10.0" in ks.reason()

def test_narrative_audit_logging(tmp_path: Path):
    from signal_engine.agents.worldview_builder import WorldviewBuilder

    # We need to mock settings and other things to run build_hourly,
    # or just test _record_narrative_audit directly.
    builder = WorldviewBuilder()
    now = datetime.datetime.now(datetime.UTC)
    cache_path = tmp_path / "llm_features.duckdb"

    builder._record_narrative_audit(
        symbol="BTC/USDT",
        as_of=now,
        theme="AI_BOOM",
        reason="Test reason",
        model="haiku",
        cache_path=cache_path
    )

    with duckdb.connect(str(cache_path), read_only=True) as con:
        row = con.execute("SELECT * FROM narrative_audit").fetchone()

    assert row[1] == "BTC/USDT"
    assert row[2] == "AI_BOOM"
    assert row[3] == "Test reason"
    assert row[4] == "haiku"
