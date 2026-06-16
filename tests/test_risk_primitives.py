"""Unit tests for the risk primitives (sizing, stop-loss, pre-trade, OMS gating).

Covers the small, pure rails added/extended for the live execution path:
  - signal_engine.portfolio.sizing.target_notional / diff_to_order
  - signal_engine.execution.stoploss.check_stop_loss / positions_to_flatten
  - signal_engine.execution.pretrade.check_pre_trade (max_positions, risk-reducing exemption)
  - signal_engine.execution.oms.OMS (per-attempt timeout retry, kill-switch gating)

Deterministic: no RNG, no network, no wall-clock dependence beyond a tiny per-attempt
timeout exercised against a stub venue that sleeps.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import pytest

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.execution import pretrade as pretrade_mod
from signal_engine.execution.killswitch import KillSwitch
from signal_engine.execution.oms import OMS
from signal_engine.execution.paper import PaperVenue
from signal_engine.execution.pretrade import check_pre_trade
from signal_engine.execution.stoploss import check_stop_loss, positions_to_flatten
from signal_engine.execution.venue import ExecutionVenue, Order, Position
from signal_engine.portfolio.sizing import diff_to_order, target_notional


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _settings_with_caps(**overrides: object):
    """Return a Settings copy with risk.caps overridden by `overrides`.

    Used to monkeypatch `pretrade.get_settings` so the pre-trade gate sees the caps
    we want to exercise without touching the on-disk config.yaml.
    """
    base = get_settings()
    new_caps = base.risk.caps.model_copy(update=overrides)
    new_risk = base.risk.model_copy(update={"caps": new_caps})
    return base.model_copy(update={"risk": new_risk})


class _StubVenue(ExecutionVenue):
    """Minimal venue with explicit positions/equity and a tunable place_order.

    `sleep_for` makes place_order block (to exercise the OMS per-attempt timeout);
    `should_fill` controls whether the venue ever runs at all for kill-switch tests.
    """

    def __init__(
        self,
        *,
        equity: float = 10_000.0,
        positions: list[Position] | None = None,
        sleep_for: float = 0.0,
    ) -> None:
        self._equity = equity
        self._positions = positions or []
        self._sleep_for = sleep_for
        self.orders: dict[str, Order] = {}
        self.place_calls = 0

    def place_order(
        self,
        client_order_id: str,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
    ) -> Order:
        self.place_calls += 1
        if self._sleep_for > 0.0:
            time.sleep(self._sleep_for)
        order = Order(
            client_order_id=client_order_id, symbol=symbol, side=side,
            notional=notional, status="open",
        )
        self.orders[client_order_id] = order
        return order

    def cancel_order(self, client_order_id: str) -> bool:  # pragma: no cover - unused
        return False

    def positions(self) -> list[Position]:
        return list(self._positions)

    def account(self) -> dict[str, float]:
        return {"cash": self._equity, "equity": self._equity}


# --------------------------------------------------------------------------- #
# 1. sizing — target_notional + diff_to_order
# --------------------------------------------------------------------------- #
def test_target_notional_is_signed_weight_times_equity():
    assert target_notional(weight=0.25, equity=10_000.0) == 2_500.0
    # Sign carries direction: a negative weight is a short target.
    assert target_notional(weight=-0.4, equity=10_000.0) == -4_000.0
    assert target_notional(weight=0.0, equity=10_000.0) == 0.0


def test_diff_to_order_buy_when_increasing_exposure():
    order = diff_to_order(target_notional=3_000.0, current_notional=1_000.0)
    assert order == ("buy", 2_000.0)


def test_diff_to_order_sell_when_decreasing_exposure():
    order = diff_to_order(target_notional=1_000.0, current_notional=3_000.0)
    assert order == ("sell", 2_000.0)


def test_diff_to_order_none_within_epsilon():
    # Gap exactly at epsilon is treated as no-trade dust.
    assert diff_to_order(
        target_notional=1_000.0, current_notional=1_000.0 - 1e-9, epsilon=1e-9
    ) is None
    # Identical exposures => no order.
    assert diff_to_order(target_notional=500.0, current_notional=500.0) is None
    # Just outside the band => an order is emitted.
    assert diff_to_order(
        target_notional=1_000.0, current_notional=1_000.0 - 1e-6, epsilon=1e-9
    ) == ("buy", pytest.approx(1e-6))


# --------------------------------------------------------------------------- #
# 2. stoploss — check_stop_loss + positions_to_flatten
# --------------------------------------------------------------------------- #
def test_long_stop_fires_only_on_breach_below_threshold():
    # Long down 6% with a 5% stop => breach.
    assert check_stop_loss(
        entry_price=100.0, current_price=94.0, side="long", stop_pct=0.05
    )
    # Long down exactly 5% => breach (<= boundary).
    assert check_stop_loss(
        entry_price=100.0, current_price=95.0, side="long", stop_pct=0.05
    )
    # Long down only 4% => inside the band, no trip.
    assert not check_stop_loss(
        entry_price=100.0, current_price=96.0, side="long", stop_pct=0.05
    )


def test_short_stop_fires_only_on_breach_above_threshold():
    # Short up 6% with a 5% stop => breach.
    assert check_stop_loss(
        entry_price=100.0, current_price=106.0, side="short", stop_pct=0.05
    )
    # Short up exactly 5% => breach (>= boundary).
    assert check_stop_loss(
        entry_price=100.0, current_price=105.0, side="short", stop_pct=0.05
    )
    # Short up only 4% => no trip.
    assert not check_stop_loss(
        entry_price=100.0, current_price=104.0, side="short", stop_pct=0.05
    )


def test_stop_disabled_when_stop_pct_non_positive():
    # A non-positive stop_pct disables the stop entirely, even on a huge loss.
    assert not check_stop_loss(
        entry_price=100.0, current_price=1.0, side="long", stop_pct=0.0
    )
    assert not check_stop_loss(
        entry_price=100.0, current_price=1.0, side="long", stop_pct=-0.1
    )


def test_positions_to_flatten_returns_only_breached_symbols():
    entries = {"AAA": 100.0, "BBB": 100.0, "CCC": 100.0, "DDD": 100.0}
    marks = {"AAA": 94.0, "BBB": 96.0, "CCC": 106.0, "DDD": 104.0}
    sides = {"AAA": "long", "BBB": "long", "CCC": "short", "DDD": "short"}
    # AAA long -6% (breach), BBB long -4% (ok), CCC short +6% (breach), DDD short +4% (ok).
    breached = positions_to_flatten(
        entries=entries, marks=marks, sides=sides, stop_pct=0.05
    )
    assert breached == ["AAA", "CCC"]


def test_positions_to_flatten_skips_symbols_missing_marks_or_sides():
    entries = {"AAA": 100.0, "BBB": 100.0}
    marks = {"AAA": 90.0}  # BBB has no mark
    sides = {"AAA": "long", "BBB": "long"}
    assert positions_to_flatten(
        entries=entries, marks=marks, sides=sides, stop_pct=0.05
    ) == ["AAA"]


# --------------------------------------------------------------------------- #
# 3. pretrade — max_positions cap
# --------------------------------------------------------------------------- #
def test_max_positions_rejects_new_symbol_but_allows_existing(monkeypatch):
    # Two distinct open positions, max_positions == 2 => the book is full.
    held = [Position(symbol="AAA/USDT", notional=1.0),
            Position(symbol="BBB/USDT", notional=1.0)]
    venue = _StubVenue(equity=10_000.0, positions=held)
    ks = KillSwitch()
    # Give generous notional/leverage caps so ONLY max_positions can bite.
    monkeypatch.setattr(
        pretrade_mod, "get_settings",
        lambda: _settings_with_caps(max_positions=2, per_instrument=10.0, leverage=100.0),
    )

    # A brand-new symbol is rejected: the book already holds the max distinct positions.
    rejected_new = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="new",
        symbol="CCC/USDT", side="buy", notional=10.0,
    )
    assert rejected_new is not None
    assert rejected_new.status == "rejected"

    # An order on an already-held symbol passes (no new distinct position opened).
    allowed_existing = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="existing",
        symbol="AAA/USDT", side="buy", notional=10.0,
    )
    assert allowed_existing is None


# --------------------------------------------------------------------------- #
# 4. pretrade — risk-reducing exemption
# --------------------------------------------------------------------------- #
def test_risk_reducing_trim_passes_while_increase_is_rejected(monkeypatch):
    # A single long position of +5000 that is already over the per-instrument cap.
    held = [Position(symbol="BTC/USDT", notional=5_000.0)]
    venue = _StubVenue(equity=10_000.0, positions=held)
    ks = KillSwitch()
    # per_instrument cap = 0.1*equity = 1000 (held 5000 is way over); max_positions disabled.
    monkeypatch.setattr(
        pretrade_mod, "get_settings",
        lambda: _settings_with_caps(per_instrument=0.1, leverage=2.0, max_positions=0),
    )

    # Increasing exposure with an order itself over the per-instrument cap (1200 > 1000)
    # => rejected by the (non-exempt) per-instrument check.
    rejected_increase = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="inc",
        symbol="BTC/USDT", side="buy", notional=1_200.0,
    )
    assert rejected_increase is not None
    assert rejected_increase.status == "rejected"

    # A same-sized opposite-side trim (sell 1200, reducing +5000 toward zero without
    # flipping) is risk-reducing, so it bypasses the per-instrument cap => allowed,
    # even though the order notional (1200) is over the 1000 cap.
    allowed_trim = check_pre_trade(
        venue=venue, kill_switch=ks, client_order_id="trim",
        symbol="BTC/USDT", side="sell", notional=1_200.0,
    )
    assert allowed_trim is None


# --------------------------------------------------------------------------- #
# 5. oms — per-attempt timeout retry + kill-switch gating
# --------------------------------------------------------------------------- #
def test_oms_rejects_when_every_attempt_times_out(tmp_path: Path):
    # Venue sleeps longer than the per-attempt timeout on every attempt.
    venue = _StubVenue(sleep_for=0.3)
    oms = OMS(tmp_path)
    oms.submit(
        run_id="r1", venue=venue, client_order_id="slow-1",
        symbol="BTC/USDT", side="buy", notional=100.0,
        max_attempts=2, timeout_sec=0.05,  # type: ignore[arg-type]
    )
    oms.shutdown()
    import duckdb
    with duckdb.connect(str(oms._db), read_only=True) as con:
        status = con.execute(
            "SELECT status FROM oms_ledger WHERE client_order_id = 'slow-1'"
        ).fetchone()[0]
    assert status == "rejected"
    # Every one of the bounded attempts was made.
    assert venue.place_calls == 2


def test_oms_kill_switch_gates_submission(tmp_path: Path):
    # A tripped kill-switch must reject before the venue is ever contacted.
    venue = _StubVenue(equity=10_000.0)
    ks = KillSwitch()
    ks.trip("manual halt")
    oms = OMS(tmp_path)
    oms.submit(
        run_id="r1", venue=venue, client_order_id="gated-1",
        symbol="BTC/USDT", side="buy", notional=100.0,
        kill_switch=ks,
    )
    oms.shutdown()
    import duckdb
    with duckdb.connect(str(oms._db), read_only=True) as con:
        status = con.execute(
            "SELECT status FROM oms_ledger WHERE client_order_id = 'gated-1'"
        ).fetchone()[0]
    assert status == "rejected"
    # The venue's place_order was never called: no fill, no order recorded.
    assert venue.place_calls == 0
    assert "gated-1" not in venue.orders


def test_oms_submits_to_venue_when_kill_switch_clear(tmp_path: Path):
    # Sanity counterpart: a clear kill-switch lets a within-cap order through to the venue.
    cost = CostModel(get_settings().costs)
    venue = PaperVenue(cost_model=cost, initial_cash=10_000.0)
    ks = KillSwitch()
    oms = OMS(tmp_path)
    oms.submit(
        run_id="r1", venue=venue, client_order_id="ok-1",
        symbol="BTC/USDT", side="buy", notional=100.0,
        kill_switch=ks,
    )
    oms.shutdown()
    import duckdb
    with duckdb.connect(str(oms._db), read_only=True) as con:
        status = con.execute(
            "SELECT status FROM oms_ledger WHERE client_order_id = 'ok-1'"
        ).fetchone()[0]
    assert status == "open"
    assert "ok-1" in venue.orders
