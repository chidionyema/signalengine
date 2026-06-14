import datetime

import polars as pl
import pytest
from pydantic import ValidationError

from signal_engine.strategies.base import StrategyMeta
from signal_engine.strategies.ts_momentum import TimeSeriesMomentum


def test_strategy_thesis():
    """T-THESIS: constructing a strategy with empty meta.thesis raises."""
    with pytest.raises(ValidationError):
        StrategyMeta(
            name="bad_strategy",
            thesis="",  # Empty thesis
            asset_classes=["crypto"],
            frequency="1d",
            params={},
            param_ranges={},
        )


def test_strategy_iface():
    """T-IFACE: ts_momentum satisfies the protocol; target_position output is clamped to [-1,1]."""
    strategy = TimeSeriesMomentum()

    # Create dummy feature data
    df = pl.DataFrame(
        {
            "symbol": ["BTC/USDT", "ETH/USDT", "SOL/USDT"],
            "timestamp_utc": [
                datetime.datetime(2021, 1, 1),
                datetime.datetime(2021, 1, 1),
                datetime.datetime(2021, 1, 1),
            ],
            # Extremely large momentum values
            "momentum_30d": [5.0, -10.0, 0.0],
        }
    )

    targets = strategy.target_position(df, params={"lookback": 30})

    assert targets["BTC/USDT"] == 1.0  # Clamped to 1.0
    assert targets["ETH/USDT"] == -1.0  # Clamped to -1.0
    assert targets["SOL/USDT"] == 0.0  # Remains 0.0
