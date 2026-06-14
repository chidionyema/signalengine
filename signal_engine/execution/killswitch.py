"""Kill-switch (M7, spec Part 16).

A single, shared state: tripped or not. Once tripped, all pre-trade-gated orders are rejected
until explicitly reset. Trips on portfolio drawdown past the configured threshold, on
reconciliation mismatch, or manually via `trip(reason)`. Reset requires an explicit operator
flag — silent reset is impossible.
"""

from __future__ import annotations

import threading


class KillSwitch:
    def __init__(self) -> None:
        self._tripped = False
        self._reason: str | None = None
        self._lock = threading.Lock()

    def is_tripped(self) -> bool:
        with self._lock:
            return self._tripped

    def trip(self, reason: str) -> None:
        with self._lock:
            if not self._tripped:
                self._tripped = True
                self._reason = reason

    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def reset(self, *, confirm_reset: bool = False) -> bool:
        if not confirm_reset:
            return False
        with self._lock:
            self._tripped = False
            self._reason = None
        return True


def check_drawdown_killswitch(
    kill_switch: KillSwitch,
    *,
    equity: float,
    peak_equity: float,
    threshold: float,
) -> bool:
    """Trip the kill-switch if peak-to-trough drawdown exceeds `threshold`. Returns True if tripped.

    drawdown = (peak_equity - equity) / peak_equity, compared against
    `settings.risk.caps.portfolio_dd_killswitch` (a fraction, e.g. 0.15). This is the
    production safety primitive the live loop calls each cycle with current NAV and the
    running high-water mark — the kill-switch's drawdown trip lives here, not inline in a test.
    """
    if peak_equity <= 0.0:
        return False
    drawdown = (peak_equity - equity) / peak_equity
    if drawdown > threshold:
        kill_switch.trip(f"portfolio_drawdown {drawdown:.4f} > threshold {threshold:.4f}")
        return True
    return False
