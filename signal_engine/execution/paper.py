import json
from pathlib import Path
from typing import Literal

from signal_engine.costs.cost_model import CostModel
from signal_engine.execution.venue import ExecutionVenue, Order, Position


class PaperVenue(ExecutionVenue):
    """
    Internal simulation venue.
    Fills intended orders against the next bar's price + CostModel.
    Idempotent client_order_id.

    Holds a real book over time: per-symbol signed quantity and volume-weighted
    average entry price, last-seen mark prices, an equity curve, peak equity and
    realised P&L. ``account()["equity"]`` reflects marked value
    (cash + sum(qty * mark)); before any ``mark_to_market`` call the mark equals
    the average entry price, so equity equals cash + cost notional.
    """

    def __init__(self, cost_model: CostModel, initial_cash: float = 10000.0):
        self.cost_model = cost_model
        self.cash = initial_cash
        # Signed notional at cost, kept for backward compatibility.
        self._positions: dict[str, float] = {}
        # Signed quantity per symbol (long > 0, short < 0).
        self._qty: dict[str, float] = {}
        # Volume-weighted average entry price per symbol.
        self._avg_entry: dict[str, float] = {}
        # Last-seen mark price per symbol, seeded to the fill price.
        self._marks: dict[str, float] = {}
        self.orders: dict[str, Order] = {}
        self.realised_pnl: float = 0.0
        # Equity curve starts with the initial (cash-only) equity.
        self.equity_history: list[float] = [initial_cash]
        self.peak_equity: float = initial_cash

    def save_state(self, path: Path) -> None:
        """Persist the current venue state to a JSON file."""
        state = {
            "cash": self.cash,
            "_positions": self._positions,
            "_qty": self._qty,
            "_avg_entry": self._avg_entry,
            "_marks": self._marks,
            "realised_pnl": self.realised_pnl,
            "equity_history": self.equity_history,
            "peak_equity": self.peak_equity,
            "orders": {
                k: {
                    "client_order_id": o.client_order_id,
                    "symbol": o.symbol,
                    "side": o.side,
                    "notional": o.notional,
                    "status": o.status,
                    "filled_notional": getattr(o, "filled_notional", 0.0),
                    "average_fill_price": getattr(o, "average_fill_price", 0.0),
                    "realised_cost": getattr(o, "realised_cost", 0.0),
                }
                for k, o in self.orders.items()
            }
        }
        with path.open("w") as f:
            json.dump(state, f, indent=2)

    def load_state(self, path: Path) -> None:
        """Load venue state from a JSON file."""
        if not path.exists():
            return
        with path.open("r") as f:
            state = json.load(f)
        
        self.cash = float(state.get("cash", self.cash))
        self._positions = state.get("_positions", {})
        self._qty = state.get("_qty", {})
        self._avg_entry = state.get("_avg_entry", {})
        self._marks = state.get("_marks", {})
        self.realised_pnl = float(state.get("realised_pnl", 0.0))
        self.equity_history = state.get("equity_history", [self.cash])
        self.peak_equity = float(state.get("peak_equity", self.cash))
        
        self.orders = {}
        for k, o_data in state.get("orders", {}).items():
            order = Order(
                client_order_id=o_data["client_order_id"],
                symbol=o_data["symbol"],
                side=o_data["side"],
                notional=float(o_data["notional"]),
                status=o_data["status"]
            )
            order.filled_notional = float(o_data.get("filled_notional", 0.0))
            order.average_fill_price = float(o_data.get("average_fill_price", 0.0))
            order.realised_cost = float(o_data.get("realised_cost", 0.0))
            self.orders[k] = order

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
        return [
            Position(symbol=k, notional=qty * self._marks.get(k, self._avg_entry.get(k, 0.0)))
            for k, qty in self._qty.items()
            if qty != 0
        ]

    def _marked_equity(self) -> float:
        """Cash plus the marked value of every open position."""
        total = self.cash
        for symbol, qty in self._qty.items():
            if qty == 0:
                continue
            mark = self._marks.get(symbol, self._avg_entry.get(symbol, 0.0))
            total += qty * mark
        return total

    def account(self) -> dict[str, float]:
        return {
            "cash": self.cash,
            "equity": self._marked_equity(),
        }

    def mark_to_market(self, prices: dict[str, float]) -> None:
        """Update marks for the given symbols, then record the marked equity."""
        for symbol, price in prices.items():
            self._marks[symbol] = price
        equity = self._marked_equity()
        self.equity_history.append(equity)
        if equity > self.peak_equity:
            self.peak_equity = equity

    def drawdown(self) -> float:
        """Current drawdown from peak equity using the marked equity."""
        if self.peak_equity <= 0:
            return 0.0
        return (self.peak_equity - self._marked_equity()) / self.peak_equity

    def _apply_fill(
        self,
        symbol: str,
        side: Literal["buy", "sell"],
        notional: float,
        price: float,
    ) -> None:
        """
        Update signed quantity, average entry price and realised P&L for a fill.

        Sign convention: buy adds +qty, sell adds -qty. A long has qty > 0 and a
        short has qty < 0. Realised P&L accrues only on the portion of a fill that
        reduces |position| (closing or trimming), as
        closed_qty * (exit_price - avg_entry) with the long/short sign baked in.
        """
        # Seed the mark to the fill price on first contact with the symbol.
        if symbol not in self._marks:
            self._marks[symbol] = price

        trade_qty = (notional / price) if price != 0 else 0.0
        if side == "sell":
            trade_qty = -trade_qty

        old_qty = self._qty.get(symbol, 0.0)
        avg_entry = self._avg_entry.get(symbol, 0.0)
        new_qty = old_qty + trade_qty

        if old_qty == 0 or (old_qty > 0) == (trade_qty > 0):
            # Opening or increasing the position in its current direction:
            # roll the volume-weighted average entry price.
            total_abs = abs(old_qty) + abs(trade_qty)
            if total_abs > 0:
                avg_entry = (abs(old_qty) * avg_entry + abs(trade_qty) * price) / total_abs
            self._avg_entry[symbol] = avg_entry
        else:
            # Trade opposes the position: it reduces (and may flip) it.
            closed_qty = min(abs(trade_qty), abs(old_qty))
            # For a long (old_qty > 0) we realise (exit - entry) per unit closed;
            # for a short (old_qty < 0) we realise (entry - exit) per unit closed.
            direction = 1.0 if old_qty > 0 else -1.0
            self.realised_pnl += direction * closed_qty * (price - avg_entry)

            if abs(trade_qty) > abs(old_qty):
                # Position flipped through zero: the residual opens fresh at price.
                self._avg_entry[symbol] = price
            elif new_qty == 0:
                self._avg_entry[symbol] = 0.0
            # Pure trim (no flip): average entry of the remainder is unchanged.

        self._qty[symbol] = new_qty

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

                # Update signed quantity / average entry / realised P&L.
                self._apply_fill(symbol, order.side, fill_notional, price)
                # Until an explicit mark_to_market, the mark tracks the average
                # entry so marked equity equals cash + cost notional.
                if self._qty.get(symbol, 0.0) != 0:
                    self._marks[symbol] = self._avg_entry[symbol]

                order.status = "filled"
                order.filled_notional = fill_notional
                order.average_fill_price = price
                order.realised_cost = cost_breakdown.total
