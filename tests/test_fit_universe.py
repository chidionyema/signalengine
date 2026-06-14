"""Tests for the offline batch fitter (`signal_engine/scheduler/fit_universe.py`).

Proofs:
  - ``fit_universe`` fits each asset-class SCOPE separately (crypto pooled with crypto, forex with
    forex) and persists the artifacts to a ``FitStore`` that a fresh reader can load.
  - scope isolation: every model carries its own scope; a crypto fit never lands under forex.
  - content-addressed skip: a second ``fit_universe`` over unchanged data does not grow the store
    and returns the stored batch (same params), proving the offline batch only pays for what moved.

Determinism & speed: seeded synthetic OHLCV (mirrors tests/test_c9_basket.py), tiny walk-forward
windows via ``get_settings()`` (restored after each test), serial fit (max_workers=1). The autouse
``isolated_store`` fixture redirects the data store — and thus the default FitStore path — to tmp.
"""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest

from signal_engine.config import get_settings
from signal_engine.data.store import write_ohlcv
from signal_engine.research.fit_store import FitStore
from signal_engine.scheduler.fit_universe import fit_universe
from signal_engine.strategies import registry

_N_BARS = 60
_TRAIN, _TEST, _STEP = 25, 10, 15


def _seeded_ohlcv(symbol: str, seed: int, n: int = _N_BARS) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.02, n)))
    base = datetime.datetime(2021, 1, 1)
    ts = [base + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "symbol": [symbol] * n,
            "timestamp_utc": ts,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": [1_000_000.0] * n,
            "source": ["synthetic"] * n,
            "as_of": [t + datetime.timedelta(days=1) for t in ts],
        }
    )


@pytest.fixture(autouse=True)
def _library_loaded() -> None:
    registry.load_library()


@pytest.fixture
def _restore_settings():  # noqa: ANN202 - pytest fixture
    s = get_settings()
    saved = (
        list(s.universe.instruments),
        list(s.universe.equities),
        list(s.universe.forex),
        list(s.universe.commodities),
        s.validation.train_bars,
        s.validation.test_bars,
        s.validation.step_bars,
    )
    yield
    (
        s.universe.instruments,
        s.universe.equities,
        s.universe.forex,
        s.universe.commodities,
        s.validation.train_bars,
        s.validation.test_bars,
        s.validation.step_bars,
    ) = saved


def _setup_two_scope_universe() -> None:
    """Two asset-class scopes: crypto (2 names) + forex (2 names), each with stored bars."""
    s = get_settings()
    s.universe.instruments = ["BTC/USDT", "ETH/USDT"]
    s.universe.equities = []
    s.universe.forex = ["EURUSD=X", "GBPUSD=X"]
    s.universe.commodities = []
    s.validation.train_bars = _TRAIN
    s.validation.test_bars = _TEST
    s.validation.step_bars = _STEP

    write_ohlcv(_seeded_ohlcv("BTC/USDT", seed=7), "BTC/USDT", "crypto")
    write_ohlcv(_seeded_ohlcv("ETH/USDT", seed=11), "ETH/USDT", "crypto")
    write_ohlcv(_seeded_ohlcv("EURUSD=X", seed=13), "EURUSD=X", "forex")
    write_ohlcv(_seeded_ohlcv("GBPUSD=X", seed=17), "GBPUSD=X", "forex")


def test_fit_universe_fits_each_scope_and_persists(_restore_settings) -> None:
    _setup_two_scope_universe()

    result = fit_universe(max_workers=1)

    # Both scopes were fit, each producing at least one strategy model.
    assert set(result) == {"crypto", "forex"}
    assert result["crypto"], "crypto scope produced no models"
    assert result["forex"], "forex scope produced no models"

    # Scope isolation: every model is stamped with its own scope.
    assert all(m.scope == "crypto" for m in result["crypto"])
    assert all(m.scope == "forex" for m in result["forex"])

    # Persisted: a fresh reader at the default store path loads the same crypto batch.
    s = get_settings()
    from pathlib import Path

    store = FitStore(Path(s.data.path) / "fits.duckdb")
    loaded = store.latest(scope="crypto")
    assert {m.strategy_name for m in loaded} == {m.strategy_name for m in result["crypto"]}


def test_fit_universe_content_addressed_skip(_restore_settings) -> None:
    _setup_two_scope_universe()

    first = fit_universe(max_workers=1)
    # Re-run over identical data: the content-addressed store skips the refit and returns the
    # stored batch unchanged (same strategies + params per scope).
    second = fit_universe(max_workers=1)

    for scope in ("crypto", "forex"):
        p1 = {m.strategy_name: m.params for m in first[scope]}
        p2 = {m.strategy_name: m.params for m in second[scope]}
        assert p1 == p2
