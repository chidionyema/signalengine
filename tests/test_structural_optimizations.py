"""Tests for Tier 4 Structural Optimizations."""

import datetime
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.research.fit_store import FitStore
from signal_engine.research.fitter import fit_pooled


@pytest.fixture
def temp_store_path(tmp_path):
    return tmp_path / "test_fit_opt.duckdb"


def test_fitter_result_caching(temp_store_path):
    # 1. Setup mock data
    as_of = datetime.datetime(2021, 1, 1, tzinfo=datetime.UTC)
    df = pl.DataFrame({
        "symbol": ["BTC/USDT"] * 50,
        "timestamp_utc": [as_of - datetime.timedelta(days=i) for i in range(50)],
        "close": [100.0 + i for i in range(50)],
        "as_of": [as_of - datetime.timedelta(days=i-1) for i in range(50)],
    })
    frames = {"BTC/USDT": df}
    
    settings = get_settings()
    cost_model = CostModel(settings.costs)
    store = FitStore(temp_store_path)
    
    # 2. First fit run (should compute)
    with patch("signal_engine.research.fitter.walk_forward") as mock_wf:
        # Mock walk_forward return
        mock_wf.return_value = MagicMock(
            oos_returns=[0.01, 0.02],
            oos_metrics={"sharpe": 1.5},
            params={"lookback": 10}
        )
        
        # We need to mock instantiate_all to return a strategy with our params
        mock_strat = MagicMock()
        mock_strat.meta.name = "ts_momentum"
        mock_strat.meta.param_ranges = {"lookback": [10]}
        
        with patch("signal_engine.strategies.registry.instantiate_all", return_value=[mock_strat]):
            with patch("signal_engine.strategies.registry.get", return_value=mock_strat):
                fit_pooled(
                    frames=frames,
                    cost_model=cost_model,
                    train_bars=20,
                    test_bars=10,
                    step_bars=10,
                    vol_target=0.1,
                    max_leverage=1.0,
                    as_of=as_of,
                    store=store,
                    max_workers=0 # Serial for easier mocking
                )
        
        assert mock_wf.call_count > 0

    # 3. Second fit run (should use cache)
    with patch("signal_engine.research.fitter.walk_forward") as mock_wf_cached:
        with patch("signal_engine.strategies.registry.instantiate_all", return_value=[mock_strat]):
            with patch("signal_engine.strategies.registry.get", return_value=mock_strat):
                fit_pooled(
                    frames=frames,
                    cost_model=cost_model,
                    train_bars=20,
                    test_bars=10,
                    step_bars=10,
                    vol_target=0.1,
                    max_leverage=1.0,
                    as_of=as_of,
                    store=store,
                    max_workers=0
                )
        
        # Should NOT call walk_forward again
        assert mock_wf_cached.call_count == 0


def test_cpcv_memoization():
    from signal_engine.validation.cpcv import _CPCV_CACHE, cpcv_oos_returns
    
    as_of = datetime.datetime(2021, 1, 1, tzinfo=datetime.UTC)
    df = pl.DataFrame({
        "symbol": ["BTC/USDT"] * 50,
        "timestamp_utc": [as_of - datetime.timedelta(days=i) for i in range(50)],
        "close": [100.0 + i for i in range(50)],
        "as_of": [as_of - datetime.timedelta(days=i-1) for i in range(50)],
    })
    
    mock_strat = MagicMock()
    mock_strat.meta.name = "TestStrat"
    cost_model = CostModel(get_settings().costs)
    params = {"lookback": 10}
    
    _CPCV_CACHE.clear()
    
    # First call
    with patch(
        "signal_engine.validation.cpcv.simulate_segment",
        return_value=([0.01], [0.001], [0.01]),
    ) as mock_sim:
        cpcv_oos_returns(mock_strat, df, cost_model, params, 5, 5, 5)
        assert mock_sim.call_count > 0
        
    # Second call
    with patch("signal_engine.validation.cpcv.simulate_segment") as mock_sim_cached:
        cpcv_oos_returns(mock_strat, df, cost_model, params, 5, 5, 5)
        assert mock_sim_cached.call_count == 0
