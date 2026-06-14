"""Tier-1 sizing bridge: turn a portfolio weight into a dollar order (the missing rail).

`risk.correlation_combine` produces signed, vol-targeted, leverage-capped per-strategy *weights*,
and the execution layer consumes signed dollar *orders* — but nothing connected the two. This module
is that bridge:

  1. `target_notional`  — weight x equity => the signed dollar exposure we want to be holding;
  2. `diff_to_order`    — compare that target against what we currently hold and emit the (side,
                          amount) order that closes the gap (or nothing, if we are already there).

Pure functions: no side effects, no I/O, no RNG. Same inputs => same order, so this sits cleanly
inside the determinism boundary (Part 7).
"""

from __future__ import annotations

from typing import Literal


def target_notional(*, weight: float, equity: float) -> float:
    """Signed target dollar exposure for a single instrument/strategy.

    Args:
        weight: the already vol-targeted, leverage-capped combined weight (leverage units; a
            single instrument may exceed 1.0 in gross terms). Sign carries direction: positive is
            long, negative is short.
        equity: account equity in dollars to size against (assumed >= 0 by the caller).

    Returns:
        `weight * equity` — the signed notional we want to be holding. No clamping happens here;
        leverage/gross caps are already baked into `weight` upstream by `correlation_combine`.
    """
    return weight * equity


def diff_to_order(
    *,
    target_notional: float,
    current_notional: float,
    epsilon: float = 1e-9,
) -> tuple[Literal["buy", "sell"], float] | None:
    """Order that moves current signed exposure to the target signed exposure.

    Args:
        target_notional: signed dollar exposure we want (typically from `target_notional`).
        current_notional: signed dollar exposure we currently hold.
        epsilon: no-trade band; if the gap is this small or smaller we emit no order to avoid
            churning on rounding dust.

    Returns:
        `(side, abs_notional)` where `side` is ``"buy"`` when we must *increase* exposure
        (target > current) and ``"sell"`` when we must *decrease* it, and `abs_notional` is the
        absolute size of the move. Returns ``None`` when ``|target - current| <= epsilon``.
    """
    delta = target_notional - current_notional
    if abs(delta) <= epsilon:
        return None
    side: Literal["buy", "sell"] = "buy" if delta > 0 else "sell"
    return side, abs(delta)
