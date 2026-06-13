"""Structured JSON logging (spec Part 17).

Every decision, signal, order, fill, reconciliation result and error is logged as structured
JSON with context (run_id, strategy, instrument, timestamps). This is the audit trail that
makes any result reproducible and disputable — not free-text.
"""

from __future__ import annotations

import logging
import sys

import structlog


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structlog to emit JSON lines to stdout. Idempotent."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str, **context: object) -> structlog.stdlib.BoundLogger:
    """Return a JSON logger bound with the given context (e.g. run_id, strategy)."""
    return structlog.get_logger(name).bind(**context)
