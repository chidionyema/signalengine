"""C9 acceptance — basket orchestration (spec Part 9 + Part 15).

Proofs (mapped in docs/VERIFICATION_MATRIX.md):
  T-C9-1SIG    one Signal per instrument in the universe.
  T-C9-GROSS   combined gross leverage stays at or below caps.leverage.
  T-C9-LOOK    a past decision is unchanged when future data is appended to the store.
  T-C9-EXP     all emitted signals are status=experimental with size=0.0.
  T-C9-BND     the import boundary is still green.
"""

from __future__ import annotations

import ast
import datetime

import numpy as np
import polars as pl
import pytest

from signal_engine.config import get_settings
from signal_engine.portfolio.risk import correlation_combine
from signal_engine.strategies import registry


def _seeded_ohlcv(n: int = 500) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.02, n)))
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
            "as_of": [t + datetime.timedelta(days=1) for t in ts],
        }
    )


def _populate_store(symbol: str, df: pl.DataFrame, asset_class: str = "crypto") -> None:
    from signal_engine.data.store import write_ohlcv
    write_ohlcv(df, symbol, asset_class)


@pytest.fixture(autouse=True)
def _library_loaded():
    registry.load_library()


@pytest.fixture
def restore_settings():
    s = get_settings()
    saved_instruments = list(s.universe.instruments)
    saved_equities = list(s.universe.equities)
    yield
    s.universe.instruments = saved_instruments
    s.universe.equities = saved_equities


@pytest.mark.slow
def test_c9_one_signal_per_instrument(restore_settings, monkeypatch):
    """T-C9-1SIG: at least one Signal per instrument in the universe."""
    s = get_settings()
    s.universe.instruments = ["BTC/USDT", "ETH/USDT"]
    s.universe.equities = []
    df = _seeded_ohlcv(500)
    _populate_store("BTC/USDT", df)
    _populate_store("ETH/USDT", df)
    monkeypatch.setattr(
        "signal_engine.scheduler.run_basket._ingest", lambda *a, **k: None
    )

    from signal_engine.scheduler import run_basket
    signals = run_basket.run_basket()
    assert len(signals) == 2
    assert {x.instrument for x in signals} == {"BTC/USDT", "ETH/USDT"}


def test_c9_combined_gross_within_caps():
    """T-C9-GROSS: correlation_combine caps gross leverage at max_leverage."""
    a = np.random.default_rng(0).normal(0, 0.01, 200)
    b = list(a)  # identical returns → dedup combines to one bet's worth
    res = correlation_combine(
        {"a": a, "b": b, "c": np.random.default_rng(1).normal(0, 0.01, 200)},
        target_vol=0.10, max_leverage=2.0,
    )
    assert res.gross <= 2.0 + 1e-9


@pytest.mark.slow
def test_c9_no_lookahead(monkeypatch, restore_settings):
    """T-C9-LOOK: a past decision is unchanged when future data is appended to the store."""
    s = get_settings()
    s.universe.instruments = ["BTC/USDT"]
    s.universe.equities = []
    df = _seeded_ohlcv(500)
    _populate_store("BTC/USDT", df)

    from signal_engine.costs.cost_model import CostModel
    from signal_engine.scheduler.run_basket import _evaluate_strategies
    cost = CostModel(s.costs)
    as_of = df["timestamp_utc"].max()

    res_before = _evaluate_strategies(
        "BTC/USDT", "crypto", as_of, cost,
        s.validation.train_bars, s.validation.test_bars, s.validation.step_bars,
    )
    assert res_before, "no strategy produced a result on seeded data"
    raw_before = {n: sr["raw_weight"] for n, sr in res_before.items()}

    future = pl.DataFrame(
        {
            "symbol": ["BTC/USDT"] * 5,
            "timestamp_utc": [as_of + datetime.timedelta(days=i + 1) for i in range(5)],
            "open": [999.0] * 5,
            "high": [1000.0] * 5,
            "low": [998.0] * 5,
            "close": [999.5] * 5,
            "volume": [1_000_000.0] * 5,
            "source": ["synthetic"] * 5,
            "as_of": [as_of + datetime.timedelta(days=i + 2) for i in range(5)],
        }
    )
    # write_ohlcv overwrites the partition, so to simulate *appending* future bars
    # we re-write the union. read_ohlcv(as_of=...) must still exclude the future rows.
    _populate_store("BTC/USDT", pl.concat([df, future]))

    res_after = _evaluate_strategies(
        "BTC/USDT", "crypto", as_of, cost,
        s.validation.train_bars, s.validation.test_bars, s.validation.step_bars,
    )
    raw_after = {n: sr["raw_weight"] for n, sr in res_after.items()}

    for n in raw_before:
        assert n in raw_after, f"strategy {n} disappeared between runs"
        assert raw_before[n] == raw_after[n], (
            f"strategy {n} raw_weight changed when future data was appended"
        )


@pytest.mark.slow
def test_c9_experimental_sizing(restore_settings, monkeypatch):
    """T-C9-EXP: every emitted signal is status=experimental with size=0.0."""
    s = get_settings()
    s.universe.instruments = ["BTC/USDT"]
    s.universe.equities = []
    _populate_store("BTC/USDT", _seeded_ohlcv(500))
    monkeypatch.setattr(
        "signal_engine.scheduler.run_basket._ingest", lambda *a, **k: None
    )

    from signal_engine.scheduler import run_basket
    signals = run_basket.run_basket()
    assert signals, "no signals emitted"
    for sig in signals:
        assert sig.status == "experimental"
        assert sig.size == 0.0


def test_c9_bnd_intact():
    """T-C9-BND: the import boundary is still green after C9 lands."""
    pkg = get_settings().repo_root / "signal_engine"
    forbidden = (
        "openai", "anthropic", "google.generativeai", "google.genai", "genai",
        "mistralai", "cohere", "ollama", "langchain", "litellm",
        "signal_engine.agents",
    )
    offenders: list[str] = []
    subs = ["features", "strategies", "costs", "validation", "portfolio", "signals", "scheduler"]
    for sub in subs:
        d = pkg / sub
        if not d.exists():
            continue
        for path in d.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(forbidden):
                            offenders.append(
                                f"{path.relative_to(pkg.parent)} imports {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    if node.module.startswith(forbidden):
                        offenders.append(
                            f"{path.relative_to(pkg.parent)} imports {node.module}"
                        )
    assert not offenders, "BND violated:\n" + "\n".join(offenders)
