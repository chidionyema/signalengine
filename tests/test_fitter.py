"""Tests for the pooled, content-addressed fitter (`signal_engine/research/fitter.py`).

Proofs:
  - fit_pooled (serial, max_workers=1) returns a FittedModel list whose params are SHARED across
    the whole universe: each strategy yields exactly ONE param-set (one FittedModel), not one per
    symbol.
  - a second fit_pooled call against the same FitStore SKIPS the refit via the content-addressed
    `has_fit` check (same `fit_data_hash`) and returns the stored batch unchanged.
  - the pooled fit produces ONE param set per strategy regardless of universe size (1 vs 2 symbols).
  - parity between the serial path (max_workers=1) and the process-pool path (max_workers=2):
    same strategies, same params, same data_hash, same weights.

Determinism & speed: synthetic multi-symbol OHLCV mirrors `tests/test_c9_basket.py` (seeded RNG),
shrunk to tiny frames, and the walk-forward windows are shrunk to tiny values via `get_settings()`
(restored after the module). The expensive serial fit over the full strategy library is computed
ONCE in a module-scoped fixture and reused across assertions; only the distinct universes
(1-symbol, max_workers=2) are fitted separately.
"""

from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.research.fit_store import FitStore, FittedModel, fit_data_hash
from signal_engine.research.fitter import _chunk, fit_pooled
from signal_engine.strategies import registry

# Tiny walk-forward windows + short frames keep the full-library sweep fast yet still produce a
# real OOS series for every strategy (verified: all 13 library strategies fit on this data).
_N_BARS = 60
_TRAIN, _TEST, _STEP = 25, 10, 15
_AS_OF = datetime.datetime(2021, 12, 31)


def _seeded_ohlcv(symbol: str, seed: int, n: int = _N_BARS) -> pl.DataFrame:
    """Seeded synthetic OHLCV frame (mirrors tests/test_c9_basket.py)."""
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


def _universe() -> dict[str, pl.DataFrame]:
    """Two-symbol synthetic universe with distinct (but deterministic) price paths."""
    return {
        "BTC/USDT": _seeded_ohlcv("BTC/USDT", seed=7),
        "ETH/USDT": _seeded_ohlcv("ETH/USDT", seed=11),
    }


def _fit_kwargs() -> dict:
    return {
        "cost_model": CostModel(get_settings().costs),
        "train_bars": _TRAIN,
        "test_bars": _TEST,
        "step_bars": _STEP,
        "vol_target": 0.10,
        "max_leverage": 2.0,
        "as_of": _AS_OF,
    }


@pytest.fixture(scope="module", autouse=True)
def _tiny_windows():
    """Shrink the walk-forward windows for the whole module; restore afterwards.

    Module-scoped so every fit in the module sees the same tiny windows (mutates the cached
    Settings object in place, same pattern as test_c9_basket).
    """
    registry.load_library()
    s = get_settings()
    saved = (s.validation.train_bars, s.validation.test_bars, s.validation.step_bars)
    s.validation.train_bars = _TRAIN
    s.validation.test_bars = _TEST
    s.validation.step_bars = _STEP
    yield
    s.validation.train_bars, s.validation.test_bars, s.validation.step_bars = saved


@pytest.fixture(scope="module")
def serial_universe() -> dict[str, pl.DataFrame]:
    return _universe()


@pytest.fixture(scope="module")
def serial_models(serial_universe) -> list[FittedModel]:
    """The expensive serial pooled fit over the full library — computed ONCE, reused everywhere."""
    return fit_pooled(frames=serial_universe, max_workers=1, **_fit_kwargs())


def test_fit_pooled_serial_shared_params(serial_models, serial_universe):
    """Serial fit returns one FittedModel per strategy with universe-shared params."""
    models = serial_models
    assert models, "pooled fit produced no models on seeded multi-symbol data"

    # Exactly ONE param-set per strategy — pooling collapses the per-symbol sweep into a single
    # shared parameterisation, so strategy names must be unique across the returned list.
    names = [m.strategy_name for m in models]
    assert len(names) == len(set(names)), (
        "a strategy appears more than once — params were not pooled to one set per strategy"
    )

    # The shared fit is identified by the content hash of the WHOLE universe (not per-symbol).
    expected_hash = fit_data_hash(serial_universe)
    for m in models:
        assert m.data_hash == expected_hash
        assert m.scope == "pooled"
        assert m.as_of == _AS_OF
        assert isinstance(m.params, dict)


def test_fit_pooled_store_skips_refit(tmp_path, serial_models, serial_universe):
    """A second call with a populated store skips the refit via content-addressed has_fit."""
    frames = serial_universe
    store = FitStore(tmp_path / "fits.duckdb")

    # Seed the store with the already-computed serial batch (equivalent to a first store-backed
    # fit_pooled call, which would persist exactly these rows) so we don't pay the sweep twice.
    first = serial_models
    assert first, "serial pooled fit produced no models"
    store.save(first)
    assert store.has_fit(data_hash=fit_data_hash(frames), as_of=_AS_OF)

    # Re-fit with identical inputs => identical data_hash => has_fit True => stored batch returned
    # WITHOUT recomputing. Use a later as_of to prove the returned batch is the STORED one (carrying
    # the first as_of), not a freshly computed batch stamped with the new as_of.
    second_kwargs = dict(_fit_kwargs())
    second_kwargs["as_of"] = datetime.datetime(2022, 6, 1)
    second = fit_pooled(frames=frames, store=store, max_workers=1, **second_kwargs)

    assert second, "stored batch was empty"
    assert {m.strategy_name for m in second} == {m.strategy_name for m in first}
    # Stored batch carries the ORIGINAL as_of — proof the refit was skipped, not re-stamped.
    assert all(m.as_of == _AS_OF for m in second)
    assert all(m.data_hash == fit_data_hash(frames) for m in second)
    # Params survive the JSON round-trip through the store unchanged.
    first_params = {m.strategy_name: m.params for m in first}
    for m in second:
        assert m.params == first_params[m.strategy_name]


def test_fit_pooled_one_param_set_per_strategy(serial_models):
    """The pooled fit yields ONE param set per strategy regardless of universe size."""
    one_symbol = {"BTC/USDT": _seeded_ohlcv("BTC/USDT", seed=7)}
    models_one = fit_pooled(frames=one_symbol, max_workers=1, **_fit_kwargs())
    models_many = serial_models  # two-symbol universe, already fitted once

    # Same set of strategies fitted whether the universe is 1 or 2 symbols, and each strategy maps
    # to exactly one model in BOTH cases (count == unique-name count).
    assert {m.strategy_name for m in models_one} == {m.strategy_name for m in models_many}
    for models in (models_one, models_many):
        names = [m.strategy_name for m in models]
        assert len(names) == len(set(names))


def test_chunk_partitions_tasks_evenly_and_completely():
    """`_chunk` splits the task list into <= n near-equal contiguous chunks, losing nothing.

    This underpins the scale-hardened fan-out: one future per chunk (O(max_workers) futures), with
    the heavy frames shipped once per worker via the initializer rather than once per task.
    """
    tasks = [(f"s{i}", {"p": i}) for i in range(10)]

    # Even-ish split into 3: sizes [4, 3, 3], contiguous, complete, no empties.
    chunks = _chunk(tasks, 3)
    assert [len(c) for c in chunks] == [4, 3, 3]
    assert [t for c in chunks for t in c] == tasks  # order-preserving, lossless
    assert all(c for c in chunks)  # no empty chunk

    # More chunks requested than tasks -> one task per chunk, never an empty chunk.
    singles = _chunk(tasks[:2], 5)
    assert [len(c) for c in singles] == [1, 1]

    # Degenerate worker counts clamp to a single chunk holding everything.
    assert _chunk(tasks, 0) == [tasks]
    assert _chunk(tasks, 1) == [tasks]
    assert _chunk([], 4) == [[]]


def test_fit_pooled_parallel_matches_serial(serial_models, serial_universe):
    """max_workers=2 (process pool) yields the same strategies/params/hash/weights as serial.

    The (strategy, param-set) evaluations are independent and the reduce is order-independent
    (best-by-score per strategy on deterministic data), so the process-pool path must match the
    serial path exactly. Worker functions are module-level and picklable, so multiprocessing is
    reliable here.
    """
    parallel = fit_pooled(frames=serial_universe, max_workers=2, **_fit_kwargs())

    serial_by_name = {m.strategy_name: m for m in serial_models}
    parallel_by_name = {m.strategy_name: m for m in parallel}

    assert serial_by_name.keys() == parallel_by_name.keys()
    for name, sm in serial_by_name.items():
        pm = parallel_by_name[name]
        assert pm.params == sm.params, f"{name}: param-set diverged between serial and parallel"
        assert pm.data_hash == sm.data_hash
        # Weights must agree exactly, including NaN-ness: on this short, low-variance seeded data
        # the vol-target combine can emit NaN weights (degenerate covariance), so a plain
        # `approx` would spuriously fail on `nan != nan`. Both paths feed the SAME deterministic
        # combiner the SAME pooled series, so the NaN pattern itself must be identical.
        if np.isnan(sm.weight):
            assert np.isnan(pm.weight), f"{name}: serial weight NaN but parallel weight {pm.weight}"
        else:
            assert pm.weight == pytest.approx(sm.weight)
