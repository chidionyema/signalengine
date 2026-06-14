import datetime

import pytest

from signal_engine.config import CostConfig
from signal_engine.costs.cost_model import CostModel
from signal_engine.execution.paper import PaperVenue
from signal_engine.reconciliation.recon import (
    detect_overfit,
    reconcile_costs,
    reconcile_ledger,
    run_full_reconciliation,
)
from signal_engine.signals.output import Signal, TrackRecord


def test_recon_ledger():
    """T-RECON: after a real sequence of paper fills, an independently-derived internal
    ledger reconciles against the venue account, and a deliberately-skewed ledger is caught.

    This drives a *real* ``PaperVenue`` (no monkeypatched ``account()`` / ``_positions``):
    orders are placed and filled through the venue's own ``CostModel``, while the expected
    cash and position notionals are computed here from first principles so the reconciliation
    is a genuine cross-check rather than a tautology.
    """
    cfg = CostConfig(
        commission_bps=5.0,  # 5 bps
        spread_model="book_or_proxy",  # 2 bps
        slippage_model="vol_size_scaled",
        financing=False,
    )
    venue = PaperVenue(cost_model=CostModel(cfg), initial_cash=10000.0)

    # --- Independent expectation, recomputed by hand (NOT read back from the venue). ---
    # The CostModel charges, per fill: commission + spread + slippage (financing off).
    #   commission = |notional| * commission_bps / 1e4
    #   spread     = |notional| * 2 / 1e4
    #   slippage   = |notional| * volatility * 0.1      (adv == 0 -> size_penalty == 1.0)
    def expected_cost(notional: float, volatility: float) -> float:
        n = abs(notional)
        commission = n * 5.0 / 10000.0
        spread = n * 2.0 / 10000.0
        slippage = n * volatility * 0.1
        return commission + spread + slippage

    initial_cash = 10000.0
    expected_cash = initial_cash
    # Expected venue position notional == signed qty * avg-entry price. With no explicit
    # mark_to_market the mark equals avg entry, so for a single open per symbol this is just
    # the signed cost notional (buys add, sells subtract).
    expected_positions: dict[str, float] = {"BTC/USDT": 0.0, "ETH/USDT": 0.0}

    # Fill 1: buy 1000 of BTC at price 100, vol 0.05.
    venue.place_order("o1", "BTC/USDT", "buy", 1000.0)
    venue.process_fills(symbol="BTC/USDT", price=100.0, volatility=0.05)
    expected_cash -= 1000.0 + expected_cost(1000.0, 0.05)
    expected_positions["BTC/USDT"] += 1000.0

    # Fill 2: buy 600 more of BTC at the same price/vol (averages in at the same level).
    venue.place_order("o2", "BTC/USDT", "buy", 600.0)
    venue.process_fills(symbol="BTC/USDT", price=100.0, volatility=0.05)
    expected_cash -= 600.0 + expected_cost(600.0, 0.05)
    expected_positions["BTC/USDT"] += 600.0

    # Fill 3: open a short in ETH (sell 500) at price 50, vol 0.04.
    venue.place_order("o3", "ETH/USDT", "sell", 500.0)
    venue.process_fills(symbol="ETH/USDT", price=50.0, volatility=0.04)
    expected_cash += 500.0 - expected_cost(500.0, 0.04)
    expected_positions["ETH/USDT"] -= 500.0

    # 1. Honest ledger -> exact reconciliation (delta ~ 0, no mismatches).
    match, cash_delta, pos_mismatches = reconcile_ledger(
        expected_cash, expected_positions, venue
    )
    assert match is True
    assert abs(cash_delta) < 1e-6
    assert pos_mismatches == {}

    # The full report agrees and surfaces no ledger break.
    report = run_full_reconciliation(
        internal_cash=expected_cash,
        internal_positions=expected_positions,
        venue=venue,
        modelled_cost=5.0,
        realised_cost=5.0,
        backtest_expected_return=100.0,
        paper_forward_return=100.0,
    )
    assert report.ledger_match is True
    assert abs(report.cash_delta) < 1e-6
    assert report.position_mismatches == {}

    # 2. Deliberately-wrong internal ledger -> mismatch must be detected.
    skewed_cash = expected_cash + 1.0  # internal thinks it has $1 more than the venue
    skewed_positions = dict(expected_positions)
    skewed_positions["BTC/USDT"] -= 250.0  # internal under-counts BTC by 250 of notional

    match, cash_delta, pos_mismatches = reconcile_ledger(
        skewed_cash, skewed_positions, venue
    )
    assert match is False
    # venue_cash - internal_cash == -1.0 (internal over-stated its cash).
    assert abs(cash_delta - (-1.0)) < 1e-6
    # venue_notional - internal_notional == +250.0 for BTC.
    assert abs(pos_mismatches["BTC/USDT"] - 250.0) < 1e-6
    # ETH still matches, so it must NOT appear in the mismatches.
    assert "ETH/USDT" not in pos_mismatches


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
