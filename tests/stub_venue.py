import logging
from typing import Literal

from signal_engine.execution.venue import ExecutionVenue, Order, Position


class StubBinanceTestnetVenue(ExecutionVenue):
    """
    STUB for Binance Testnet used in unit tests.
    Returns hardcoded values to ensure tests are fast and hermetic.
    """
    def __init__(self, api_key: str = "test-key", secret: str = "test-secret"):
        self.api_key = api_key
        self.secret = secret
        self.logger = logging.getLogger("stub_binance_testnet")
        self._positions: dict[str, float] = {}
        self.orders: dict[str, Order] = {}

    def place_order(
        self,
        client_order_id: str,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
    ) -> Order:
        if client_order_id in self.orders:
            return self.orders[client_order_id]
        order = Order(
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            notional=notional,
            status="open",
        )
        self.orders[client_order_id] = order
        return order

    def cancel_order(self, client_order_id: str) -> bool:
        if client_order_id in self.orders and self.orders[client_order_id].status == "open":
            self.orders[client_order_id].status = "canceled"
            return True
        return False

    def positions(self) -> list[Position]:
        return [Position(symbol=k, notional=v) for k, v in self._positions.items() if v != 0]

    def account(self) -> dict[str, float]:
        return {
            "cash": 10000.0,
            "equity": 10000.0,
        }
