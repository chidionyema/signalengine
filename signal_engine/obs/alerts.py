"""Alerting bridge for Signal Engine (Telegram/Slack/Log)."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

# requests is deferred to first use inside send_alert() (saves ~1s on daemon cold-start).
from .logging import get_logger

if TYPE_CHECKING:
    from signal_engine.signals.output import Signal

logger = logging.getLogger(__name__)

_VALID_LEVELS = {"info", "warn", "error", "critical"}


def alert(level: str, msg: str, **ctx: object) -> None:
    """Emit an actionable, structured JSON alert line (M1 contract, spec Part 17).

    Distinct from ``send_alert`` (the Telegram/Slack text bridge below): this is the
    observability channel — each level emits a JSON line tagged ``alert=True``; an
    unknown ``level`` raises ``ValueError``.
    """
    if level not in _VALID_LEVELS:
        raise ValueError(f"invalid alert level {level!r}; expected one of {sorted(_VALID_LEVELS)}")
    log = get_logger("alerts", **ctx)
    method = {"info": log.info, "warn": log.warning, "error": log.error, "critical": log.critical}[
        level
    ]
    method(msg, alert=True)


def send_alert(message: str) -> None:
    """Send a generic text alert to all configured channels."""
    _send_to_log(message)
    _send_to_telegram(message)
    _send_to_slack(message)

def alert_signal(signal: Signal) -> None:
    """Send a formatted alert for a new trade signal."""
    emoji = "🚀" if signal.direction == 1 else ("🔻" if signal.direction == -1 else "⏹")
    action = "BUY" if signal.direction == 1 else ("SELL" if signal.direction == -1 else "FLATTEN")

    msg = (
        f"{emoji} *NEW SIGNAL: {signal.instrument}*\n"
        f"Action: {action}\n"
        f"Strategy: {signal.strategy}\n"
        f"Confidence: {signal.confidence:.2f}\n"
        f"Status: {signal.status}\n"
        f"Thesis: {signal.thesis}"
    )
    send_alert(msg)

def alert_risk_halt(reason: str) -> None:
    """Send a high-priority alert for risk-related halts."""
    msg = f"🚨 *RISK HALT TRIPPED*\nReason: {reason}\nSystem has stopped generating new signals."
    send_alert(msg)

def _send_to_log(message: str) -> None:
    logger.info("ALERT: %s", message)

def _send_to_telegram(message: str) -> None:
    import time

    import requests  # deferred: ~1s import, only needed for live alerts

    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not bot_token or not chat_id:
        return

    # ── Rate-limit guard ──────────────────────────────────────────────────
    # Telegram enforces ~20 msg/min per chat for bots. Without this guard,
    # a persistent daemon error sends an HTTP POST every tick cycle → 429
    # avalanche. We enforce a minimum 60s cooldown per distinct message so
    # repeated identical errors (e.g. DuckDB lock) fire at most once/minute.
    now = time.monotonic()
    cooldown_sec = 60
    msg_key = message[:120]  # deduplicate on first 120 chars of message

    if not hasattr(_send_to_telegram, "_last_sent"):
        _send_to_telegram._last_sent = {}  # type: ignore[attr-defined]

    last = _send_to_telegram._last_sent.get(msg_key, 0.0)  # type: ignore[attr-defined]
    if now - last < cooldown_sec:
        # Suppressed: same message sent too recently
        return

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        response = requests.post(url, json={
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "Markdown",
        }, timeout=5)
        response.raise_for_status()
        _send_to_telegram._last_sent[msg_key] = now  # type: ignore[attr-defined]
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else 0
        if status == 429:
            # Telegram explicitly rate-limited us — back off hard
            retry_after = int(e.response.headers.get("Retry-After", "120")) if e.response else 120
            _send_to_telegram._last_sent[msg_key] = now + retry_after  # type: ignore[attr-defined]
            logger.warning(
                "Telegram rate-limited (429). Backing off %ds", retry_after,
            )
        else:
            logger.warning("Failed to send Telegram alert: %s", e)
    except Exception as e:
        logger.warning("Failed to send Telegram alert: %s", e)

def _send_to_slack(message: str) -> None:
    import requests  # deferred: ~1s import, only needed for live alerts
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        return

    try:
        response = requests.post(webhook_url, json={"text": message}, timeout=5)
        response.raise_for_status()
    except Exception as e:
        logger.warning("Failed to send Slack alert: %s", e)
