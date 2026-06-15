"""Execution subsystem — lazy-loaded to avoid importing ccxt/Binance at module level.

Saves ~0.5s on daemon cold-start by deferring broker imports to first use.
"""

from __future__ import annotations

from signal_engine.execution.paper import PaperVenue
from signal_engine.execution.venue import ExecutionVenue, Order, Position

__all__ = [
    "ExecutionVenue", "Order", "Position",
    "PaperVenue",
    "select_venue",
]


def __getattr__(name: str):
    if name == "select_venue":
        from signal_engine.execution._venue_select import select_venue

        globals()["select_venue"] = select_venue
        return select_venue
    if name in ("BinanceTestnetVenue", "BinanceLiveVenue"):
        from importlib import import_module

        mod_name = (
            ".brokers.binance_testnet"
            if name == "BinanceTestnetVenue"
            else ".brokers.binance_live"
        )
        mod = import_module(mod_name, __package__)
        cls = getattr(mod, name)
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
