import datetime

import pytest

from signal_engine.execution.brokers.binance_testnet import BinanceTestnetVenue
from signal_engine.reconciliation.recon import (
    detect_overfit,
    reconcile_costs,
    reconcile_ledger,
)
from signal_engine.signals.output import Signal, TrackRecord


def test_recon_ledger():
    """T-RECON: after a sequence of paper fills, internal ledger equals venue account."""
    venue = BinanceTestnetVenue()

    # Fake venue state
    venue._positions = {"BTC/USDT": 1.5}
    venue.account = lambda: {"cash": 5000.0, "equity": 5000.0 + 1.5 * 50000}

    # 1. Exact match
    internal_cash = 5000.0
    internal_positions = {"BTC/USDT": 1.5}

    match, cash_delta, pos_mismatches = reconcile_ledger(internal_cash, internal_positions, venue)
    assert match is True
    assert cash_delta == 0.0
    assert len(pos_mismatches) == 0

    # 2. Cash mismatch
    internal_cash_bad = 5001.0
    match, cash_delta, pos_mismatches = reconcile_ledger(
        internal_cash_bad, internal_positions, venue
    )
    assert match is False
    assert cash_delta == -1.0  # 5000 - 5001

    # 3. Position mismatch
    internal_positions_bad = {"BTC/USDT": 1.0}
    match, cash_delta, pos_mismatches = reconcile_ledger(
        internal_cash, internal_positions_bad, venue
    )
    assert match is False
    assert pos_mismatches["BTC/USDT"] == 0.5  # 1.5 - 1.0


def test_recon_cost():
    """T-RECON-COST: recon computes and logs slippage_realised_vs_modelled."""
    modelled = 5.0
    realised = 7.5
    gap = reconcile_costs(modelled, realised)
    assert gap == 2.5  # Realised was higher by 2.5


def test_overfit_detector():
    """T-OVERFIT: tracking ratio computed."""
    expected = 100.0
    actual = 40.0

    ratio = detect_overfit(expected, actual)
    assert ratio == 0.4


def test_signal_schema():
    """T-SIGNAL-SCHEMA: emitted Signal validates against the full schema."""
    tr = TrackRecord(
        out_of_sample_sharpe_deflated=1.5,
        hit_rate=0.55,
        max_dd=-0.1,
        n_trades=100,
        since=datetime.datetime(2021, 1, 1),
    )

    # Should validate
    sig = Signal(
        instrument="BTC/USDT",
        direction=1,
        size=0.1,
        horizon="1d",
        strategy="ts_momentum",
        thesis="Momentum premium",
        track_record=tr,
        confidence=0.8,
        costs_assumed=0.001,
        generated_at=datetime.datetime.now(),
        status="live",
    )

    assert sig.instrument == "BTC/USDT"


def test_experimental_signal():
    """T-EXPERIMENTAL: an unpromoted strategy emits experimental with size 0."""
    tr = TrackRecord(
        out_of_sample_sharpe_deflated=0.0,
        hit_rate=0.5,
        max_dd=-0.2,
        n_trades=50,
        since=datetime.datetime(2021, 1, 1),
    )

    # Should raise because size is not 0
    with pytest.raises(ValueError, match="sized at 0.0"):
        Signal(
            instrument="BTC/USDT",
            direction=1,
            size=0.1,
            horizon="1d",
            strategy="ts_momentum",
            thesis="Momentum premium",
            track_record=tr,
            confidence=0.8,
            costs_assumed=0.001,
            generated_at=datetime.datetime.now(),
            status="experimental",
        )

    # Should succeed with size 0
    sig = Signal(
        instrument="BTC/USDT",
        direction=1,
        size=0.0,
        horizon="1d",
        strategy="ts_momentum",
        thesis="Momentum premium",
        track_record=tr,
        confidence=0.8,
        costs_assumed=0.001,
        generated_at=datetime.datetime.now(),
        status="experimental",
    )

    assert sig.size == 0.0
