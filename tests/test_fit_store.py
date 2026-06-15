"""Unit tests for signal_engine/research/fit_store.py.

Covers the content-addressed hash (`fit_data_hash`) determinism/sensitivity and the
DuckDB-backed `FitStore` round-trip (save/latest/has_fit). Deterministic, no network.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from signal_engine.research.fit_store import (
    FitStore,
    FittedModel,
    fit_data_hash,
)


def _frame(closes: list[float], *, start_day: int = 1) -> pl.DataFrame:
    """Tiny OHLC-ish frame with a ``timestamp`` and ``close`` column."""
    return pl.DataFrame(
        {
            "timestamp": [
                datetime.datetime(2024, 1, start_day + i) for i in range(len(closes))
            ],
            "close": closes,
        }
    )


def test_fit_data_hash_is_deterministic() -> None:
    frames = {"AAA": _frame([1.0, 2.0, 3.0]), "BBB": _frame([10.0, 11.0])}
    assert fit_data_hash(frames) == fit_data_hash(frames)


def test_fit_data_hash_is_symbol_order_independent() -> None:
    a = _frame([1.0, 2.0, 3.0])
    b = _frame([10.0, 11.0])
    assert fit_data_hash({"AAA": a, "BBB": b}) == fit_data_hash({"BBB": b, "AAA": a})


def test_fit_data_hash_changes_when_last_bar_changes() -> None:
    base = {"AAA": _frame([1.0, 2.0, 3.0])}
    changed = {"AAA": _frame([1.0, 2.0, 4.0])}  # only last close differs
    assert fit_data_hash(base) != fit_data_hash(changed)


def test_fit_data_hash_changes_when_last_timestamp_changes() -> None:
    base = {"AAA": _frame([1.0, 2.0, 3.0], start_day=1)}
    shifted = {"AAA": _frame([1.0, 2.0, 3.0], start_day=2)}
    assert fit_data_hash(base) != fit_data_hash(shifted)


def test_fit_data_hash_empty_frame() -> None:
    empty = {"AAA": pl.DataFrame({"timestamp": [], "close": []})}
    # Deterministic and does not raise on empty frames.
    assert fit_data_hash(empty) == fit_data_hash(empty)


def _model(
    *,
    strategy_name: str = "mom",
    params: dict | None = None,
    weight: float = 0.5,
    scope: str = "us-equities",
    as_of: datetime.datetime,
    data_hash: str = "h0",
) -> FittedModel:
    return FittedModel(
        strategy_name=strategy_name,
        params={"lookback": 20, "k": 3} if params is None else params,
        weight=weight,
        scope=scope,
        as_of=as_of,
        data_hash=data_hash,
    )


def test_save_then_latest_round_trips(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    as_of = datetime.datetime(2024, 3, 1, 12, 0, 0)
    model = _model(as_of=as_of, params={"lookback": 20, "alpha": 0.1}, weight=0.75)
    store.save([model])

    got = store.latest(scope="us-equities")
    assert len(got) == 1
    out = got[0]
    assert out.strategy_name == "mom"
    assert out.params == {"lookback": 20, "alpha": 0.1}
    assert isinstance(out.params, dict)
    assert out.weight == pytest.approx(0.75)
    assert out.scope == "us-equities"
    assert out.as_of == as_of
    assert out.data_hash == "h0"


def test_latest_returns_only_most_recent_batch(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    old = datetime.datetime(2024, 1, 1)
    new = datetime.datetime(2024, 2, 1)
    store.save([_model(strategy_name="old", as_of=old, data_hash="old")])
    store.save(
        [
            _model(strategy_name="new_a", as_of=new, data_hash="new"),
            _model(strategy_name="new_b", as_of=new, data_hash="new"),
        ]
    )

    got = store.latest(scope="us-equities")
    names = sorted(m.strategy_name for m in got)
    assert names == ["new_a", "new_b"]
    assert all(m.as_of == new for m in got)


def test_latest_with_as_of_filter_returns_right_batch(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    t1 = datetime.datetime(2024, 1, 1)
    t2 = datetime.datetime(2024, 2, 1)
    t3 = datetime.datetime(2024, 3, 1)
    store.save([_model(strategy_name="b1", as_of=t1, data_hash="b1")])
    store.save([_model(strategy_name="b2", as_of=t2, data_hash="b2")])
    store.save([_model(strategy_name="b3", as_of=t3, data_hash="b3")])

    # as_of between t2 and t3 -> should pick the t2 batch.
    got = store.latest(scope="us-equities", as_of=datetime.datetime(2024, 2, 15))
    assert [m.strategy_name for m in got] == ["b2"]
    assert got[0].as_of == t2


def test_latest_empty_for_unknown_scope(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    store.save([_model(as_of=datetime.datetime(2024, 1, 1))])
    assert store.latest(scope="does-not-exist") == []


def test_latest_as_of_before_any_batch_is_empty(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    store.save([_model(as_of=datetime.datetime(2024, 5, 1))])
    assert store.latest(scope="us-equities", as_of=datetime.datetime(2024, 1, 1)) == []


def test_has_fit_true_after_save_false_before(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    ts = datetime.datetime(2024, 1, 1)
    assert store.has_fit(data_hash="abc123", as_of=ts) is False
    store.save([_model(as_of=ts, data_hash="abc123")])
    assert store.has_fit(data_hash="abc123", as_of=ts) is True
    assert store.has_fit(data_hash="other", as_of=ts) is False


def test_save_empty_is_noop(tmp_path) -> None:
    store = FitStore(tmp_path / "fits.duckdb")
    store.save([])
    assert store.latest(scope="us-equities") == []
