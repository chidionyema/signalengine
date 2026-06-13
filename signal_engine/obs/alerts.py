"""Alerting (spec Part 17).

Push (Telegram/email) on: errors, risk-limit breaches, broker disconnects, data gaps,
reconciliation mismatches (which also halt trading, Part 16), and LLM budget breaches.
M0 ships the log-only channel; real channels are wired in a later milestone. Alerts are
actionable, not noise.
"""

from __future__ import annotations

from .logging import get_logger

_VALID_LEVELS = {"info", "warn", "error", "critical"}


def alert(level: str, msg: str, **ctx: object) -> None:
    if level not in _VALID_LEVELS:
        raise ValueError(f"invalid alert level {level!r}; expected one of {sorted(_VALID_LEVELS)}")
    log = get_logger("alerts", **ctx)
    method = {"info": log.info, "warn": log.warning, "error": log.error, "critical": log.critical}[
        level
    ]
    method(msg, alert=True)
