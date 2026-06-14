from . import killswitch, oms, pretrade
from .brokers.binance_live import BinanceLiveVenue
from .brokers.binance_testnet import BinanceTestnetVenue
from .paper import PaperVenue
from .venue import ExecutionVenue, Order, Position


def select_venue(config, cost_model=None, initial_cash: float = 10000.0):
    """Select a venue by `ExecutionConfig.mode`. Live refuses without env keys.

    `internal_sim` → PaperVenue (cost_model required, else no cost).
    `testnet`     → BinanceTestnetVenue (no env keys required for the structural proof).
    `live`        → BinanceLiveVenue (env keys required; raises RuntimeError if missing).
    """
    if config.mode == "internal_sim":
        if cost_model is None:
            from signal_engine.config import get_settings
            from signal_engine.costs.cost_model import CostModel as _CM
            cost_model = _CM(get_settings().costs)
        return PaperVenue(cost_model=cost_model, initial_cash=initial_cash)
    if config.mode == "testnet":
        return BinanceTestnetVenue()
    if config.mode == "live":
        return BinanceLiveVenue()  # raises if env keys missing
    raise ValueError(f"unknown execution mode {config.mode!r}")


__all__ = [
    "ExecutionVenue", "Order", "Position",
    "PaperVenue", "BinanceTestnetVenue", "BinanceLiveVenue",
    "oms", "pretrade", "killswitch",
    "select_venue",
]
