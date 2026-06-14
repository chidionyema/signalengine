import abc
from dataclasses import dataclass
from typing import Literal


@dataclass
class Order:
    client_order_id: str
    symbol: str
    side: Literal["buy", "sell"]
    notional: float
    status: Literal["open", "filled", "rejected", "canceled"]
    filled_notional: float = 0.0
    average_fill_price: float = 0.0
    realised_cost: float = 0.0  # execution cost the venue actually charged on the fill


@dataclass
class Position:
    symbol: str
    notional: float


class ExecutionVenue(abc.ABC):
    """Abstract execution venue interface."""

    @abc.abstractmethod
    def place_order(
        self,
        client_order_id: str,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
    ) -> Order:
        """Place an order. Must be idempotent by client_order_id."""
        pass

    @abc.abstractmethod
    def cancel_order(self, client_order_id: str) -> bool:
        """Cancel an open order."""
        pass

    @abc.abstractmethod
    def positions(self) -> list[Position]:
        """Get current positions."""
        pass

    @abc.abstractmethod
    def account(self) -> dict[str, float]:
        """Get account summary (cash, equity, margin)."""
        pass
