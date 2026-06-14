"""Pre-trade risk gate (M7, spec Part 16 — always-on between signal and order).

Wraps the venue's `place_order` with the always-on risk checks:
  - kill-switch (if tripped, reject unconditionally)
  - per-instrument notional cap (fraction of equity)
  - portfolio leverage cap (gross notional / equity)
  - fat-finger absolute-notional cap (sanity)

Rejected orders return an `Order` with `status="rejected"` and never reach the venue.
"""

from __future__ import annotations

from typing import Literal

from signal_engine.config import get_settings
from signal_engine.execution.killswitch import KillSwitch
from signal_engine.execution.venue import ExecutionVenue, Order


def check_pre_trade(
    *,
    venue: ExecutionVenue,
    kill_switch: KillSwitch,
    client_order_id: str,
    symbol: str,
    side: Literal["buy", "sell"],
    notional: float,
) -> Order | None:
    """Run all pre-trade checks. Returns a rejected Order if any fails; None if it passes.

    The caller issues the actual `venue.place_order(...)` only when this returns None.
    """
    settings = get_settings()
    caps = settings.risk.caps
    abs_notional = abs(notional)

    def reject() -> Order:
        return Order(
            client_order_id=client_order_id, symbol=symbol, side=side,
            notional=notional, status="rejected",
        )

    if kill_switch.is_tripped():
        return reject()

    account = venue.account()
    equity = float(account.get("equity", 0.0))
    if equity <= 0.0:
        return reject()

    if abs_notional > caps.per_instrument * equity:
        return reject()

    open_gross = sum(abs(p.notional) for p in venue.positions())
    if (open_gross + abs_notional) > caps.leverage * equity:
        return reject()

    # Fat-finger: a single order > 50% of equity is almost always a typo.
    if abs_notional > 0.5 * equity:
        return reject()

    return None
