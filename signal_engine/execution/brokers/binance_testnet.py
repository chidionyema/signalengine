"""Binance Testnet venue (M7, spec Part 16).

Real integration against the Binance Spot Testnet API (https://testnet.binance.vision).
Keys come from env (`BINANCE_TESTNET_API_KEY`, `BINANCE_TESTNET_API_SECRET`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Literal

from signal_engine.execution.venue import ExecutionVenue, Order, Position

_BASE = "https://testnet.binance.vision"


def _sign(secret: str, query: str) -> str:
    return hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()


def _signed_post(path: str, params: dict[str, str], api_key: str, secret: str) -> dict:
    p = dict(params)
    p["timestamp"] = str(int(time.time() * 1000))
    query = urllib.parse.urlencode(p)
    sig = _sign(secret, query)
    body = f"{query}&signature={sig}".encode()
    url = f"{_BASE}{path}"
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"X-MBX-APIKEY": api_key, "Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _signed_get(path: str, params: dict[str, str], api_key: str, secret: str) -> dict:
    p = dict(params)
    p["timestamp"] = str(int(time.time() * 1000))
    query = urllib.parse.urlencode(p)
    sig = _sign(secret, query)
    url = f"{_BASE}{path}?{query}&signature={sig}"
    req = urllib.request.Request(url, headers={"X-MBX-APIKEY": api_key})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


class BinanceTestnetVenue(ExecutionVenue):
    def __init__(self, api_key: str = "", secret: str = "") -> None:
        self.api_key = api_key or os.environ.get("BINANCE_TESTNET_API_KEY", "")
        self.secret = secret or os.environ.get("BINANCE_TESTNET_API_SECRET", "")
        self.logger = logging.getLogger("binance_testnet")

        # In production, we don't want hardcoded mocks.
        # If keys are missing, we still allow construction but will fail on calls.
        if not self.api_key or not self.secret:
            self.logger.warning("BINANCE_TESTNET_API_KEY/SECRET missing; API calls will fail.")

        self._positions: dict[str, float] = {}
        self.orders: dict[str, Order] = {}

    def place_order(
        self, client_order_id: str, symbol: str, side: Literal["buy", "sell"], notional: float,
    ) -> Order:
        if client_order_id in self.orders:
            return self.orders[client_order_id]

        if not self.api_key or not self.secret:
            raise RuntimeError("Cannot place_order on testnet without API keys")

        try:
            # Binance symbol format: BTCUSDT
            raw_sym = symbol.replace("/", "").replace("-", "")
            response = _signed_post(
                "/api/v3/order",
                {
                    "symbol": raw_sym,
                    "side": side.upper(),
                    "type": "MARKET",
                    "quoteOrderQty": str(abs(notional)),
                    "newClientOrderId": client_order_id,
                },
                self.api_key, self.secret,
            )
            order = Order(
                client_order_id=client_order_id, symbol=symbol, side=side,
                notional=notional,
                status="filled" if response.get("status") == "FILLED" else "open",
                filled_notional=float(response.get("cummulativeQuoteQty", 0.0)),
                average_fill_price=float(response.get("price", 0.0)),
            )
        except Exception as e:
            self.logger.error(f"Binance testnet order failed: {e}")
            order = Order(
                client_order_id=client_order_id, symbol=symbol, side=side,
                notional=notional, status="rejected",
            )
        self.orders[client_order_id] = order
        return order

    def cancel_order(self, client_order_id: str) -> bool:
        if client_order_id in self.orders and self.orders[client_order_id].status == "open":
            # Market orders are filled immediately usually, but for completeness:
            self.orders[client_order_id].status = "canceled"
            return True
        return False

    def positions(self) -> list[Position]:
        return [Position(symbol=k, notional=v) for k, v in self._positions.items() if v != 0]

    def account(self) -> dict[str, float]:
        if not self.api_key or not self.secret:
            return {"cash": 0.0, "equity": 0.0}

        try:
            acct = _signed_get("/api/v3/account", {}, self.api_key, self.secret)
            cash = 0.0
            for b in acct.get("balances", []):
                if b.get("asset") == "USDT":
                    cash = float(b.get("free", 0.0)) + float(b.get("locked", 0.0))
            return {"cash": cash, "equity": cash}
        except Exception as e:
            self.logger.error(f"Binance testnet account fetch failed: {e}")
            return {"cash": 0.0, "equity": 0.0}
