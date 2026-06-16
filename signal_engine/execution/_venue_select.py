"""Venue selection logic — isolated so it can be lazy-loaded without
importing the broker classes (ccxt) at module level.
"""

from __future__ import annotations


def select_venue(config, cost_model=None, initial_cash: float = 10000.0):
    """Select a venue by ``ExecutionConfig.mode``.

    ``internal_sim`` → PaperVenue (cost_model required, else no cost).
    ``testnet``     → BinanceTestnetVenue (no env keys required for the structural proof).
    ``live``        → BinanceLiveVenue (env keys required; raises RuntimeError if missing).
    """
    if config.mode == "internal_sim":
        if cost_model is None:
            from signal_engine.config import get_settings
            from signal_engine.costs.cost_model import CostModel as _CM

            cost_model = _CM(get_settings().costs)
        from signal_engine.execution.paper import PaperVenue

        return PaperVenue(cost_model=cost_model, initial_cash=initial_cash)
    if config.mode == "testnet":
        from signal_engine.execution.brokers.binance_testnet import BinanceTestnetVenue

        return BinanceTestnetVenue()
    if config.mode == "test_stub":
        # Hidden mode for unit tests only
        from tests.stub_venue import StubBinanceTestnetVenue
        return StubBinanceTestnetVenue()
    if config.mode == "live":
        from signal_engine.execution.brokers.binance_live import BinanceLiveVenue

        return BinanceLiveVenue()  # raises if env keys missing
    raise ValueError(f"unknown execution mode {config.mode!r}")
