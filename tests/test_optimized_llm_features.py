"""Tests for Optimized LLM features (Tier 1, 2 & 3)."""

import datetime
import json
from unittest.mock import MagicMock, patch

import pytest

from signal_engine.agents.llm_features import (
    _cached_symbols,
    _ensure_schema,
    _write_cache_batch,
    compute_features_batch,
)
from signal_engine.config import get_settings


@pytest.fixture
def temp_cache_path(tmp_path):
    cache_file = tmp_path / "test_llm_opt.duckdb"
    return cache_file


@pytest.fixture
def mock_settings(monkeypatch, temp_cache_path):
    s = get_settings()
    monkeypatch.setattr(s.llm, "cache", True)
    monkeypatch.setattr(s.llm, "model", "claude-3-5-haiku-20241022")
    # Set cache_path to absolute temp path so repo_root / cache_path = cache_path
    monkeypatch.setattr(s.llm, "cache_path", str(temp_cache_path))
    monkeypatch.setattr(s.llm, "staleness_hours", 6)
    return s


def test_ensure_schema(temp_cache_path):
    _ensure_schema(temp_cache_path)
    assert temp_cache_path.exists()


def test_staleness_ttl(temp_cache_path, mock_settings, monkeypatch):
    as_of = datetime.datetime(2021, 1, 1, 12, 0, 0, tzinfo=datetime.UTC)
    past_ts = as_of - datetime.timedelta(hours=2)
    feature_name = "llm_sentiment"
    model = "test-model"
    
    # 1. Write a row that is fresh (within 6h)
    _write_cache_batch(temp_cache_path, [
        ("BTC/USDT", past_ts, feature_name, past_ts, model, 0.5, 0.8, "hash1")
    ])
    
    # 2. Check cache with staleness_hours=6
    hits = _cached_symbols(
        temp_cache_path, ["BTC/USDT"], as_of, feature_name, model, staleness_hours=6
    )
    assert "BTC/USDT" in hits
    assert hits["BTC/USDT"] == (0.5, 0.8)

    # 3. Check cache with staleness_hours=1 (should MISS)
    hits_stale = _cached_symbols(
        temp_cache_path, ["BTC/USDT"], as_of, feature_name, model, staleness_hours=1
    )
    assert "BTC/USDT" not in hits_stale


def test_content_addressed_cache(temp_cache_path, mock_settings, monkeypatch):
    as_of = datetime.datetime(2021, 1, 1, 12, 0, 0, tzinfo=datetime.UTC)
    feature_name = "llm_sentiment"
    model = "test-model"
    
    # 1. Write with hash1
    _write_cache_batch(temp_cache_path, [
        ("BTC/USDT", as_of, feature_name, as_of, model, 0.7, 0.9, "hash1")
    ])
    
    # 2. Lookup with hash1 (HIT)
    hits = _cached_symbols(
        temp_cache_path, ["BTC/USDT"], as_of, feature_name, model, data_hash="hash1"
    )
    assert "BTC/USDT" in hits

    # 3. Lookup with hash2 (MISS)
    hits_miss = _cached_symbols(
        temp_cache_path, ["BTC/USDT"], as_of, feature_name, model, data_hash="hash2"
    )
    assert "BTC/USDT" not in hits_miss


def test_correlation_skip_and_inheritance(temp_cache_path, mock_settings, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    
    as_of = datetime.datetime(2021, 1, 1, tzinfo=datetime.UTC)
    
    # Mock price data for correlation skip
    import polars as pl
    mock_df = pl.DataFrame({
        "symbol": ["BTC/USDT"] * 20,
        "timestamp_utc": [as_of - datetime.timedelta(days=i) for i in range(20)],
        "close": [100.0 + i for i in range(20)],
        "as_of": [as_of - datetime.timedelta(days=i-1) for i in range(20)],
    })
    
    with patch("signal_engine.data.store.read_ohlcv", return_value=mock_df):
        with patch("anthropic.Anthropic") as mock_anthropic:
            mock_client = mock_anthropic.return_value
            mock_response = MagicMock()
            mock_response.content = [
                MagicMock(text=json.dumps({"BTC/USDT": {"sentiment": 0.9, "confidence": 0.95}}))
            ]
            mock_response.usage.input_tokens = 10
            mock_response.usage.output_tokens = 20
            mock_client.messages.create.return_value = mock_response
            
            # BTC/USDT and ETH/USDT are both mocked to return the same mock_df, 
            # so they will be highly correlated (1.0).
            symbols = ["BTC/USDT", "ETH/USDT"]
            result = compute_features_batch(symbols, as_of=as_of)
            
            assert len(result) == 2
            assert result["BTC/USDT"]["value"] == 0.9
            assert result["ETH/USDT"]["value"] == 0.9
            
            # Verify LLM was called ONLY once for the representative
            assert mock_client.messages.create.call_count == 1


def test_prompt_compression_and_max_tokens(temp_cache_path, mock_settings, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    
    as_of = datetime.datetime(2021, 1, 1, tzinfo=datetime.UTC)
    
    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = mock_anthropic.return_value
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="{}")]
        mock_response.usage.input_tokens = 0
        mock_response.usage.output_tokens = 0
        mock_client.messages.create.return_value = mock_response
        
        compute_features_batch(["BTC/USDT"], as_of=as_of)
        
        call_args = mock_client.messages.create.call_args
        system_msg = call_args.kwargs["system"]
        prompt = call_args.kwargs["messages"][0]["content"]
        max_tokens = call_args.kwargs["max_tokens"]
        
        assert "Return JSON for:" in prompt
        assert "You are a market analyst" in system_msg
        assert max_tokens == 44


def test_retry_logic(temp_cache_path, mock_settings, monkeypatch):
    import anthropic
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key")
    
    as_of = datetime.datetime(2021, 1, 1, tzinfo=datetime.UTC)
    
    with patch("anthropic.Anthropic") as mock_anthropic:
        mock_client = mock_anthropic.return_value
        
        mock_response = MagicMock()
        mock_response.content = [
            MagicMock(text=json.dumps({"BTC/USDT": {"sentiment": 0.5, "confidence": 0.5}}))
        ]
        mock_response.usage.input_tokens = 10
        mock_response.usage.output_tokens = 10
        
        mock_client.messages.create.side_effect = [
            anthropic.RateLimitError(message="Rate limit reached", response=MagicMock(), body=None),
            mock_response
        ]
        
        with patch("time.sleep"):
            result = compute_features_batch(["BTC/USDT"], as_of=as_of)
            
        assert result["BTC/USDT"]["value"] == 0.5
        assert mock_client.messages.create.call_count == 2
