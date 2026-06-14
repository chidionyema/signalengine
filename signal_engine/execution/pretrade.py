"""Pre-trade risk gate (M7, spec Part 16 — always-on between signal and order).

Wraps the venue's `place_order` with the always-on risk checks:
  - kill-switch (if tripped, reject unconditionally)
  - per-instrument notional cap (fraction of equity)
  - portfolio leverage cap (gross notional / equity)
  - fat-finger absolute-notional cap (sanity)
  - max distinct open positions (Tier2)
  - risk-reducing exemption: de-risking orders bypass the notional/leverage caps (Tier3)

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

    # Kill-switch applies unconditionally, even to risk-reducing orders.
    if kill_switch.is_tripped():
        return reject()

    account = venue.account()
    equity = float(account.get("equity", 0.0))
    if equity <= 0.0:
        return reject()

    # Signed order notional: a buy adds exposure (+), a sell removes it (-).
    order_signed = abs_notional if side == "buy" else -abs_notional

    positions = venue.positions()
    # Current signed exposure for this symbol (0.0 if not held).
    held_signed = sum(p.notional for p in positions if p.symbol == symbol)
    new_signed = held_signed + order_signed

    # Tier3 — risk-reducing exemption (exposure netting): an order is de-risking when
    # it is opposite-side to the held position AND does not flip past zero into a
    # *larger* opposite exposure. De-risking must always be permitted, so it bypasses
    # the per-instrument cap and the gross-leverage cap (kill-switch + fat-finger still
    # apply below).
    is_risk_reducing = (
        held_signed != 0.0
        and (order_signed * held_signed) < 0.0  # opposite side
        and abs(new_signed) <= abs(held_signed)  # not a larger opposite exposure
    )

    if not is_risk_reducing:
        # Tier2 — max distinct open positions: block opening a brand-new symbol once
        # we already hold the configured maximum number of distinct nonzero positions.
        if caps.max_positions > 0:
            distinct_open = {p.symbol for p in positions if p.notional != 0.0}
            if symbol not in distinct_open and len(distinct_open) >= caps.max_positions:
                return reject()

        if abs_notional > caps.per_instrument * equity:
            return reject()

        open_gross = sum(abs(p.notional) for p in positions)
        if (open_gross + abs_notional) > caps.leverage * equity:
            return reject()

    # Fat-finger: a single order > 50% of equity is almost always a typo.
    # Applies even to risk-reducing orders.
    if abs_notional > 0.5 * equity:
        return reject()

    return None
