from typing import Literal

from signal_engine.costs.cost_model import CostModel
from signal_engine.execution.venue import ExecutionVenue, Order, Position


class PaperVenue(ExecutionVenue):
    """
    Internal simulation venue.
    Fills intended orders against the next bar's price + CostModel.
    Idempotent client_order_id.
    """

    def __init__(self, cost_model: CostModel, initial_cash: float = 10000.0):
        self.cost_model = cost_model
        self.cash = initial_cash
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
            # Idempotency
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
        total_equity = self.cash + sum(self._positions.values())
        return {
            "cash": self.cash,
            "equity": total_equity,
        }

    def process_fills(self, symbol: str, price: float, volatility: float, adv: float = 0.0) -> None:
        """Simulate market advancing and filling open orders."""
        for order in self.orders.values():
            if order.status == "open" and order.symbol == symbol:
                cost_breakdown = self.cost_model.cost(
                    notional=order.notional,
                    side=order.side,
                    price=price,
                    volatility=volatility,
                    adv=adv,
                )

                # Apply cost
                fill_notional = order.notional
                if order.side == "buy":
                    self.cash -= fill_notional + cost_breakdown.total
                    current_pos = self._positions.get(symbol, 0.0)
                    self._positions[symbol] = current_pos + fill_notional
                else:
                    self.cash += fill_notional - cost_breakdown.total
                    current_pos = self._positions.get(symbol, 0.0)
                    self._positions[symbol] = current_pos - fill_notional

                order.status = "filled"
                order.filled_notional = fill_notional
                order.average_fill_price = price
                order.realised_cost = cost_breakdown.total
