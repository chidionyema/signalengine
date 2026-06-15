"""C10 acceptance — LLM feature cache (spec Part 7 + Part 15).

Proofs:
  T-C10-BND        the reader in features/llm_cache.py imports no forbidden client.
  T-C10-NOLOOK     appending future cache rows does not change a past as_of value.
  T-C10-DETERM     same inputs → same output.
  T-C10-EMPTY      the reader returns df unchanged when the cache is empty.
  T-C10-OFFLINE    the test never reads ANTHROPIC_API_KEY or imports the SDK.
"""

from __future__ import annotations

import ast
import datetime
from pathlib import Path

import duckdb
import polars as pl
import pytest

from signal_engine.config import get_settings
from signal_engine.features.llm_cache import calculate_llm_sentiment


def _seeded_ohlcv(n: int = 50) -> pl.DataFrame:
    base = datetime.datetime(2021, 1, 1)
    ts = [base + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "symbol": ["BTC/USDT"] * n,
            "timestamp_utc": ts,
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [101.0 + i * 0.1 for i in range(n)],
            "low": [99.0 + i * 0.1 for i in range(n)],
            "close": [100.5 + i * 0.1 for i in range(n)],
            "volume": [1000.0] * n,
            "source": ["test"] * n,
            "as_of": [t + datetime.timedelta(days=1) for t in ts],
        }
    )


def _write_cache(cache_path: Path, rows: list[dict[str, object]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(cache_path)) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_features (
                symbol VARCHAR,
                timestamp_utc TIMESTAMP,
                feature_name VARCHAR,
                as_of TIMESTAMP,
                model VARCHAR,
                value DOUBLE,
                confidence DOUBLE,
                data_hash VARCHAR,
                ts TIMESTAMP
            )
            """
        )
        for r in rows:
            con.execute(
                "INSERT INTO llm_features VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    r["symbol"], r["timestamp_utc"], r["feature_name"], r["as_of"],
                    r["model"], r["value"], r["confidence"], r.get("data_hash"), r["ts"],
                ],
            )


@pytest.fixture
def temp_cache_path(tmp_path):
    s = get_settings()
    original = s.llm.cache_path
    s.llm.cache_path = str(tmp_path / "llm.duckdb")
    yield tmp_path / "llm.duckdb"
    s.llm.cache_path = original


def test_c10_bnd():
    """T-C10-BND: features/llm_cache.py imports no forbidden client."""
    p = get_settings().repo_root / "signal_engine" / "features" / "llm_cache.py"
    tree = ast.parse(p.read_text())
    forbidden = (
        "openai", "anthropic", "google.generativeai", "google.genai", "genai",
        "mistralai", "cohere", "ollama", "langchain", "litellm",
        "signal_engine.agents",
    )
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(forbidden):
                    offenders.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.startswith(forbidden):
                offenders.append(f"from {node.module} import ...")
    assert not offenders, "BND violated by features/llm_cache.py:\n" + "\n".join(offenders)


def test_c10_no_lookahead(temp_cache_path):
    """T-C10-NOLOOK: appending future cache rows does not change a past as_of value."""
    df = _seeded_ohlcv(50)
    as_of = df["timestamp_utc"][25]
    past_ts = df["timestamp_utc"][10]

    _write_cache(temp_cache_path, [{
        "symbol": "BTC/USDT", "timestamp_utc": past_ts,
        "feature_name": "llm_sentiment", "as_of": past_ts,
        "model": "test-model", "value": 0.7, "confidence": 0.9,
        "ts": datetime.datetime.now(datetime.UTC),
    }])

    got_first = calculate_llm_sentiment(df, as_of=as_of)

    future_ts = df["timestamp_utc"][40]
    _write_cache(temp_cache_path, [{
        "symbol": "BTC/USDT", "timestamp_utc": future_ts,
        "feature_name": "llm_sentiment", "as_of": future_ts,
        "model": "test-model", "value": -0.5, "confidence": 0.8,
        "ts": datetime.datetime.now(datetime.UTC),
    }])

    got_second = calculate_llm_sentiment(df, as_of=as_of)
    val_first = got_first.filter(pl.col("timestamp_utc") == past_ts)["llm_sentiment"][0]
    val_second = got_second.filter(pl.col("timestamp_utc") == past_ts)["llm_sentiment"][0]
    assert val_first == 0.7
    assert val_second == 0.7


def test_c10_deterministic(temp_cache_path):
    """T-C10-DETERM: same inputs → same output."""
    df = _seeded_ohlcv(20)
    _write_cache(temp_cache_path, [{
        "symbol": "BTC/USDT", "timestamp_utc": df["timestamp_utc"][5],
        "feature_name": "llm_sentiment", "as_of": df["timestamp_utc"][5],
        "model": "test-model", "value": 0.3, "confidence": 0.7,
        "ts": datetime.datetime.now(datetime.UTC),
    }])
    as_of = df["timestamp_utc"].max()
    out1 = calculate_llm_sentiment(df, as_of=as_of)
    out2 = calculate_llm_sentiment(df, as_of=as_of)
    assert out1.equals(out2)


def test_c10_empty_cache(temp_cache_path):
    """T-C10-EMPTY: reader returns df unchanged when the cache is empty."""
    df = _seeded_ohlcv(10)
    as_of = df["timestamp_utc"].max()
    out = calculate_llm_sentiment(df, as_of=as_of)
    assert "llm_sentiment" not in out.columns
    assert out.equals(df)


def test_c10_offline_no_live_call(temp_cache_path, monkeypatch):
    """T-C10-OFFLINE: the reader does not read ANTHROPIC_API_KEY or import the SDK."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    df = _seeded_ohlcv(5)
    as_of = df["timestamp_utc"].max()
    out = calculate_llm_sentiment(df, as_of=as_of)
    assert "llm_sentiment" not in out.columns
    assert out.equals(df)
