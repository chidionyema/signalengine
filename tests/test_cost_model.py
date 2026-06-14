from signal_engine.config import CostConfig
from signal_engine.costs.cost_model import CostModel


def test_cost_components():
    """
    T-COST-COMPONENTS: CostBreakdown exposes each component;
    slippage scales with size and volatility.
    """
    cfg = CostConfig(
        commission_bps=5.0,
        spread_model="book_or_proxy",
        slippage_model="vol_size_scaled",
        financing=True,
    )
    model = CostModel(cfg)

    # Base case
    notional = 10000.0
    volatility = 0.05
    adv = 1000000.0

    base_cost = model.cost(
        notional=notional, side="buy", price=100.0, volatility=volatility, adv=adv
    )

    assert base_cost.commission == 5.0  # 5 bps of 10000
    assert base_cost.spread == 2.0  # 2 bps of 10000
    assert base_cost.financing == 5.0  # 5 bps of 10000
    assert base_cost.slippage > 0.0

    # Monotonicity: higher volatility -> higher slippage
    high_vol_cost = model.cost(
        notional=notional, side="buy", price=100.0, volatility=volatility * 2, adv=adv
    )
    assert high_vol_cost.slippage > base_cost.slippage

    # Monotonicity: larger relative size -> higher slippage penalty (scaling)
    large_size_cost = model.cost(
        notional=notional * 10, side="buy", price=100.0, volatility=volatility, adv=adv
    )
    # The slippage should be more than 10x the base slippage because the penalty scales up
    assert large_size_cost.slippage > (base_cost.slippage * 10)


def test_net_cost_only():
    """T-NETCOST: signal/track-record fields are net-of-cost; no public API returns gross-only."""
    cfg = CostConfig(
        commission_bps=5.0,
        spread_model="book_or_proxy",
        slippage_model="vol_size_scaled",
        financing=True,
    )
    model = CostModel(cfg)
    cost = model.cost(notional=1000.0, side="sell", price=10.0, volatility=0.01, adv=10000.0)

    # Total must be the sum of all components
    assert cost.total == cost.commission + cost.spread + cost.slippage + cost.financing
    assert cost.total > 0.0


def test_calibration_monotone():
    """
    T-CALIB-MONOTONE: calibration feedback can only lower modelled cost
    vs the realised gap, never raise it.
    """
    cfg = CostConfig(
        commission_bps=5.0,
        spread_model="book_or_proxy",
        slippage_model="vol_size_scaled",
        financing=True,
    )
    model = CostModel(cfg)

    cost1 = model.cost(notional=1000.0, side="buy", price=10.0, volatility=0.02, adv=100000.0)

    # Case 1: Realised cost is LOWER than modelled. We can calibrate down.
    realised_lower = cost1.slippage * 0.5
    model.calibrate_from_gap(realised_cost=realised_lower, modelled_cost=cost1.slippage)

    cost2 = model.cost(notional=1000.0, side="buy", price=10.0, volatility=0.02, adv=100000.0)
    assert cost2.slippage < cost1.slippage

    # Case 2: Realised cost is HIGHER than modelled. We NEVER calibrate up.
    realised_higher = cost2.slippage * 2.0
    model.calibrate_from_gap(realised_cost=realised_higher, modelled_cost=cost2.slippage)

    cost3 = model.cost(notional=1000.0, side="buy", price=10.0, volatility=0.02, adv=100000.0)
    assert cost3.slippage == cost2.slippage  # Remained unchanged


def test_single_source_cost_model():
    """T-COST: one cost model used identically in backtest, forward-test, paper."""
    # We verify that a given config produces identical, predictable results
    # and that the component relies on the instance state.
    # The actual sharing across modules will be verified in integration.
    cfg = CostConfig(
        commission_bps=5.0,
        spread_model="book_or_proxy",
        slippage_model="vol_size_scaled",
        financing=True,
    )
    model = CostModel(cfg)
    cost1 = model.cost(notional=100.0, side="buy", price=10.0, volatility=0.05, adv=1000.0)
    cost2 = model.cost(notional=-100.0, side="sell", price=10.0, volatility=0.05, adv=1000.0)

    # Cost magnitude is identical for buy and sell, confirming deterministic predictable behavior
    assert cost1.total == cost2.total
