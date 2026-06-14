"""Tier-3 per-position stop-loss (previously entirely absent).

Pure stop-loss primitives operating on explicit inputs — no venue coupling. The live loop
supplies entry prices, current marks, and sides; these functions decide whether a position
has breached its stop. A non-positive `stop_pct` disables the stop (returns no breach).
"""

from __future__ import annotations

from typing import Literal


def check_stop_loss(
    *,
    entry_price: float,
    current_price: float,
    side: Literal["long", "short"],
    stop_pct: float,
) -> bool:
    """Return True if the position should be stopped out.

    For a "long", the stop fires when the return falls to or below `-stop_pct`:
    `(current - entry) / entry <= -stop_pct`. For a "short", the stop fires when the return
    rises to or above `stop_pct`: `(current - entry) / entry >= stop_pct`.

    If `stop_pct <= 0.0` the stop is disabled and this returns False. If `entry_price <= 0.0`
    the return is undefined, so this returns False (no breach) as a guard.
    """
    if stop_pct <= 0.0:
        return False
    if entry_price <= 0.0:
        return False
    ret = (current_price - entry_price) / entry_price
    if side == "long":
        return ret <= -stop_pct
    return ret >= stop_pct


def positions_to_flatten(
    *,
    entries: dict[str, float],
    marks: dict[str, float],
    sides: dict[str, str],
    stop_pct: float,
) -> list[str]:
    """Return the symbols whose stop-loss is breached.

    Applies `check_stop_loss` to every symbol present in all three of `entries`, `marks`,
    and `sides`. Symbols missing from any dict are skipped. The returned list preserves the
    iteration order of `entries`.
    """
    breached: list[str] = []
    for symbol, entry_price in entries.items():
        if symbol not in marks or symbol not in sides:
            continue
        side: Literal["long", "short"]
        if sides[symbol] == "long":
            side = "long"
        elif sides[symbol] == "short":
            side = "short"
        else:
            continue
        if check_stop_loss(
            entry_price=entry_price,
            current_price=marks[symbol],
            side=side,
            stop_pct=stop_pct,
        ):
            breached.append(symbol)
    return breached
