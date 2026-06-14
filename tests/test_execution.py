from signal_engine.config import CostConfig
from signal_engine.costs.cost_model import CostModel
from signal_engine.execution.brokers.binance_testnet import BinanceTestnetVenue
from signal_engine.execution.paper import PaperVenue
from signal_engine.execution.venue import ExecutionVenue


def test_venue_interface():
    """T-VENUE-IFACE: PaperVenue + a stub LiveVenue satisfy the same interface."""
    cfg = CostConfig(
        commission_bps=5.0,
        spread_model="book_or_proxy",
        slippage_model="vol_size_scaled",
        financing=True,
    )
    cost_model = CostModel(cfg)

    paper: ExecutionVenue = PaperVenue(cost_model=cost_model)
    testnet: ExecutionVenue = BinanceTestnetVenue()

    # Both should be able to place an order
    order1 = paper.place_order("id1", "BTC/USDT", "buy", 1000.0)
    order2 = testnet.place_order("id2", "ETH/USDT", "sell", 500.0)

    assert order1.client_order_id == "id1"
    assert order2.client_order_id == "id2"


def test_paper_fill():
    """T-PAPER-FILL: an intended order fills at the next real bar price plus modelled cost."""
    cfg = CostConfig(
        commission_bps=5.0,  # 5 bps
        spread_model="book_or_proxy",  # 2 bps
        slippage_model="vol_size_scaled",  # 1000 * 0.05 * 0.1 = 5
        financing=False,
    )
    cost_model = CostModel(cfg)

    initial_cash = 10000.0
    venue = PaperVenue(cost_model=cost_model, initial_cash=initial_cash)

    order = venue.place_order("id1", "BTC/USDT", "buy", 1000.0)
    assert order.status == "open"

    # Process fill against next bar
    venue.process_fills(symbol="BTC/USDT", price=100.0, volatility=0.05)

    # Cost calculation:
    # notional = 1000.0
    # commission = 1000 * 0.0005 = 0.5
    # spread = 1000 * 0.0002 = 0.2
    # slippage = 1000 * 0.05 * 1.0 * 0.1 = 5.0
    # financing = 0.0
    # total cost = 5.7

    # Total deduction from cash should be 1000 + 5.7 = 1005.7
    expected_cash = initial_cash - 1005.7

    assert venue.orders["id1"].status == "filled"
    assert abs(venue.cash - expected_cash) < 1e-9

    positions = venue.positions()
    assert len(positions) == 1
    assert positions[0].symbol == "BTC/USDT"
    assert positions[0].notional == 1000.0


def test_oms_idempotency():
    """T-OMS-IDEMPOTENT: a resubmitted client-order-id never doubles an order."""
    cfg = CostConfig(
        commission_bps=5.0,
        spread_model="book_or_proxy",
        slippage_model="vol_size_scaled",
        financing=False,
    )
    cost_model = CostModel(cfg)
    venue = PaperVenue(cost_model=cost_model)

    order1 = venue.place_order("id1", "BTC/USDT", "buy", 1000.0)

    # Same client_order_id, different params (should be ignored, returns original order)
    order2 = venue.place_order("id1", "BTC/USDT", "buy", 2000.0)

    assert order1 is order2
    assert venue.orders["id1"].notional == 1000.0
    assert len(venue.orders) == 1
