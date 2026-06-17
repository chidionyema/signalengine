"""T-DET: the numeric core is byte-for-byte deterministic.

Re-running the same backtest over the same data must produce an identical result
hash. We hash the FULL stitched out-of-sample return series (the actual numeric
output of the core), not a couple of summary floats — a weak summary hash can
collide while the underlying series differs.

This test deliberately uses an in-memory, seeded, NON-periodic price series and
calls the numeric core directly (no ccxt, no store). It therefore (a) never
touches the live data store, and (b) exercises a series on which the momentum
strategy genuinely trades, so the determinism proof cannot pass vacuously on an
all-zero return stream.
"""

from __future__ import annotations

import datetime
import hashlib

import numpy as np
import pytest
import polars as pl

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.strategies.ts_momentum import TimeSeriesMomentum
from signal_engine.validation.walkforward import walk_forward


def _deterministic_ohlcv(n: int = 500) -> pl.DataFrame:
    """A seeded geometric random walk with drift — reproducible and non-periodic."""
    rng = np.random.default_rng(42)
    log_rets = rng.normal(loc=0.0008, scale=0.02, size=n)
    close = 100.0 * np.exp(np.cumsum(log_rets))
    base = datetime.datetime(2021, 1, 1)
    ts = [base + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "symbol": ["BTC/USDT"] * n,
            "timestamp_utc": ts,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": [1_000_000.0] * n,
            "source": ["synthetic"] * n,
            "as_of": ts,
        }
    )


def _run_core_hash() -> tuple[str, list[float]]:
    settings = get_settings()
    strategy = TimeSeriesMomentum()
    cost_model = CostModel(settings.costs)

    df = _deterministic_ohlcv()
    as_of = df["timestamp_utc"].max()
    df_feat = strategy.features(df, as_of=as_of)

    res = walk_forward(
        strategy=strategy,
        data=df_feat,
        cost_model=cost_model,
        params={"lookback": 60, "vol_window": 30, "holding": 1},
        train_bars=settings.validation.train_bars,
        test_bars=settings.validation.test_bars,
        step_bars=settings.validation.step_bars,
    )
    # Hash the actual numeric output: the full OOS return series, fixed precision.
    payload = ",".join(f"{r:.12e}" for r in res.oos_returns)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return digest, res.oos_returns


@pytest.mark.slow
def test_determinism():
    hash1, returns1 = _run_core_hash()
    hash2, _ = _run_core_hash()

    # Identical re-run → identical hash.
    assert hash1 == hash2

    # Guard against a vacuous pass: the strategy must actually have traded, so the
    # OOS series is non-empty and not all-zero.
    assert len(returns1) > 0
    assert any(abs(r) > 0.0 for r in returns1)
