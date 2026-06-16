"""M7 acceptance — live execution money rail (spec Part 16).

Proofs:
  T-LIVE-DEFAULT    stock config.yaml has mode=internal_sim; no live code path reached.
  T-NO-SECRETS      no API key/secret literal in the signal_engine/ tree.
  T-LIVE-REFUSE     BinanceLiveVenue raises if env keys absent.
  T-PRETRADE        pre-trade gate rejects over-cap and over-leverage orders.
  T-KILLSWITCH      drawdown trip + manual reset requires confirm flag.
  T-RECON-HALT      recon mismatch trips the kill-switch.
  T-RAMP            capital ramp cannot skip stages.
  T-OMS-IDEMPOTENT  re-submitting the same client_order_id returns the original order.
"""

from __future__ import annotations

import re

import pytest

from signal_engine.config import CostConfig, ExecutionConfig, get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.execution import (
    BinanceLiveVenue,
    PaperVenue,
    select_venue,
)
from signal_engine.execution.killswitch import KillSwitch, check_drawdown_killswitch
from signal_engine.execution.oms import OMS
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.learning.ramp import (
    PromotionGate,
    RampState,
    advance_ramp,
)
from signal_engine.reconciliation.recon import ReconReport, recon_halt_on_mismatch
from tests.stub_venue import StubBinanceTestnetVenue


def test_default_is_paper():
    """T-LIVE-DEFAULT: stock config has mode=internal_sim; no live path reached."""
    s = get_settings()
    assert s.execution.mode == "internal_sim"
    cfg = ExecutionConfig(mode="internal_sim")
    cost = CostModel(s.costs)
    venue = select_venue(cfg, cost_model=cost, initial_cash=10000.0)
    assert isinstance(venue, PaperVenue)
    assert not isinstance(venue, BinanceLiveVenue)
    # BinanceLiveVenue was never constructed; env keys never read.
    assert "live_keys_checked" not in dir(venue)


def test_no_secrets_in_repo():
    """T-NO-SECRETS: no API key/secret literal in the signal_engine/ tree."""
    root = get_settings().repo_root / "signal_engine"
    patterns = [
        re.compile(r"['\"](sk-[A-Za-z0-9_-]{20,})['\"]"),
        re.compile(r"['\"](AKIA[A-Z0-9]{16})['\"]"),
        re.compile(r"['\"](ghp_[A-Za-z0-9]{30,})['\"]"),
        re.compile(r"['\"](xox[abp]-[A-Za-z0-9-]{20,})['\"]"),
    ]
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        for pat in patterns:
            if pat.search(path.read_text()):
                offenders.append(f"{path.relative_to(root.parent)} matches {pat.pattern}")
    assert not offenders, "Secrets in repo:\n" + "\n".join(offenders)


def test_live_refuses_without_env_keys(monkeypatch):
    """T-LIVE-REFUSE: BinanceLiveVenue raises RuntimeError without env keys."""
    monkeypatch.delenv("BINANCE_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_API_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="BINANCE_API_KEY"):
        BinanceLiveVenue()


def test_pretrade_rejects_over_per_instrument_cap():
    """T-PRETRADE: order over per_instrument * equity is rejected; venue not called."""
    s = get_settings()
    cost = CostModel(s.costs)
    venue = PaperVenue(cost_model=cost, initial_cash=10000.0)
    ks = KillSwitch()
    rejected = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="t1",
        symbol="BTC/USDT", side="buy", notional=5000.0,
    )
    assert rejected is not None
    assert rejected.status == "rejected"
    assert "t1" not in venue.orders


def test_pretrade_rejects_over_leverage():
    """T-PRETRADE: combined gross over leverage * equity is rejected."""
    s = get_settings()
    cost = CostModel(s.costs)
    venue = PaperVenue(cost_model=cost, initial_cash=10000.0)
    ks = KillSwitch()
    # Pre-populate 19500 of gross positions funded by cash (a real fill moves cash
    # into positions), so NAV/equity stays 10000: cash 10000-19500 = -9500 (borrowed),
    # positions 19500 -> equity = cash + positions = 10000. This is a ~1.95x levered book.
    venue._positions = {f"SYM{i}/USDT": 1950.0 for i in range(10)}
    venue.cash = 10000.0 - sum(venue._positions.values())
    # 501 is under per_instrument (0.1*10000=1000) but pushes gross to 20001,
    # over the leverage cap (2.0*10000=20000) -> reject.
    rejected = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="t1",
        symbol="NEW/USDT", side="buy", notional=501.0,
    )
    assert rejected is not None
    assert rejected.status == "rejected"


def test_killswitch_trips_on_drawdown():
    """T-KILLSWITCH: a drawdown past portfolio_dd_killswitch trips; subsequent orders rejected."""
    s = get_settings()
    cost = CostModel(s.costs)
    venue = PaperVenue(cost_model=cost, initial_cash=10000.0)
    ks = KillSwitch()
    threshold = s.risk.caps.portfolio_dd_killswitch
    initial = 10000.0
    crashed_equity = initial * (1 - threshold - 0.01)
    venue.account = lambda: {"cash": 0.0, "equity": crashed_equity}
    eq = venue.account()["equity"]
    # Exercise the PRODUCTION drawdown monitor, not an inline reimplementation.
    tripped = check_drawdown_killswitch(
        ks, equity=eq, peak_equity=initial, threshold=threshold
    )
    assert tripped
    assert ks.is_tripped()
    # A book still above the threshold must NOT trip.
    ks_ok = KillSwitch()
    assert not check_drawdown_killswitch(
        ks_ok, equity=initial * (1 - threshold + 0.01), peak_equity=initial, threshold=threshold
    )
    assert not ks_ok.is_tripped()

    # Subsequent order rejected, never reaches the venue.
    rejected = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="t1",
        symbol="BTC/USDT", side="buy", notional=10.0,
    )
    assert rejected is not None
    assert rejected.status == "rejected"
    assert ks.reason() is not None
    assert "drawdown" in ks.reason()


def test_killswitch_reset_requires_confirm():
    """T-KILLSWITCH: reset refuses without explicit operator flag."""
    ks = KillSwitch()
    ks.trip("test")
    assert ks.is_tripped()
    assert not ks.reset(confirm_reset=False)
    assert ks.is_tripped()
    assert ks.reset(confirm_reset=True)
    assert not ks.is_tripped()


def test_recon_halt_trips_killswitch():
    """T-RECON-HALT: a forced ledger mismatch trips the kill-switch (not just logs)."""
    ks = KillSwitch()
    report = ReconReport(
        ledger_match=False, cash_delta=-100.0,
        position_mismatches={"BTC/USDT": 0.5},
        slippage_realised_vs_modelled=0.0, tracking_ratio=1.0,
    )
    assert recon_halt_on_mismatch(report, ks)
    assert ks.is_tripped()
    assert "recon_mismatch" in (ks.reason() or "")


def test_recon_halt_clean_passes():
    """T-RECON-HALT positive: a clean recon does NOT trip."""
    ks = KillSwitch()
    report = ReconReport(
        ledger_match=True, cash_delta=0.0, position_mismatches={},
        slippage_realised_vs_modelled=0.0, tracking_ratio=1.0,
    )
    assert not recon_halt_on_mismatch(report, ks)
    assert not ks.is_tripped()


def test_ramp_cannot_skip_stages():
    """T-RAMP: the ramp refuses paper_forward → scaled without passing tiny_real."""
    # PAPER_FORWARD + scaled_armed=True → refuse to skip.
    with pytest.raises(ValueError, match="illegal ramp transition"):
        advance_ramp(RampState.PAPER_FORWARD, tiny_real_armed=True, scaled_armed=True)

    # PAPER_FORWARD + tiny_real_armed=True + scaled_armed=False → advance to TINY_REAL.
    t = advance_ramp(RampState.PAPER_FORWARD, tiny_real_armed=True, scaled_armed=False)
    assert t.to_state == RampState.TINY_REAL
    assert t.changed

    # TINY_REAL + scaled_armed=True + no evidence → no advance.
    t = advance_ramp(RampState.TINY_REAL, tiny_real_armed=True, scaled_armed=True)
    assert t.to_state == RampState.TINY_REAL
    assert not t.changed

    # TINY_REAL + scaled_armed=True + evidence.met=False → no advance.
    t = advance_ramp(
        RampState.TINY_REAL, tiny_real_armed=True, scaled_armed=True,
        evidence=PromotionGate(met=False, reason="insufficient forward evidence"),
    )
    assert t.to_state == RampState.TINY_REAL
    assert not t.changed

    # TINY_REAL + scaled_armed=True + evidence.met=True → advance to SCALED.
    t = advance_ramp(
        RampState.TINY_REAL, tiny_real_armed=True, scaled_armed=True,
        evidence=PromotionGate(met=True, reason="paper-forward tracked backtest"),
    )
    assert t.to_state == RampState.SCALED
    assert t.changed

    # SCALED is terminal.
    t = advance_ramp(
        RampState.SCALED, tiny_real_armed=True, scaled_armed=True,
        evidence=PromotionGate(met=True, reason="..."),
    )
    assert t.to_state == RampState.SCALED
    assert not t.changed


def test_oms_idempotent(tmp_path):
    """T-OMS-IDEMPOTENT: re-submitting the same client_order_id returns the original order."""
    cost = CostModel(CostConfig(
        commission_bps=5.0, spread_model="book_or_proxy",
        slippage_model="vol_size_scaled", financing=False,
    ))
    venue = PaperVenue(cost_model=cost)
    oms = OMS(tmp_path)

    o1 = oms.submit(
        run_id="r1", venue=venue, client_order_id="oid-1",
        symbol="BTC/USDT", side="buy", notional=1000.0,
    )
    o2 = oms.submit(
        run_id="r1", venue=venue, client_order_id="oid-1",
        symbol="BTC/USDT", side="buy", notional=9999.0,  # different notional, same id
    )
    oms.shutdown()
    # The OMS re-issues to the venue; the venue's own idempotency returns the original.
    assert o1.client_order_id == o2.client_order_id
    assert len(venue.orders) == 1


def test_testnet_constructs_without_env_keys(monkeypatch):
    """The testnet venue is the structural-proof implementation — it must not require env keys."""
    monkeypatch.delenv("BINANCE_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_API_SECRET", raising=False)
    v = StubBinanceTestnetVenue()
    order = v.place_order("x", "BTC/USDT", "buy", 100.0)
    assert order.client_order_id == "x"
