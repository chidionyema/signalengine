import datetime

import polars as pl

from signal_engine.data.store import read_ohlcv, write_ohlcv


def test_ghost_signal_determinism():
    """
    Empirical proof of the No-Lookahead invariant (GEMINI.md Rule 2).
    
    If we write a 'future' bar to the store, read_ohlcv(as_of=past) 
    MUST NOT see it. This ensures that strategies can never accidentally 
    peek into the future even if the data store contains future data 
    (e.g., due to an ingest bug or manual edit).
    """
    symbol = "GHOST/USDT"
    asset_class = "crypto"
    
    # 1. Create a combined DataFrame with past and future bars
    past_ts = datetime.datetime(2021, 1, 1)
    future_ts = datetime.datetime(2021, 1, 2)
    
    df = pl.DataFrame({
        "symbol": [symbol, symbol],
        "timestamp_utc": [past_ts, future_ts],
        "open": [100.0, 200.0],
        "high": [110.0, 210.0],
        "low": [90.0, 190.0],
        "close": [105.0, 205.0],
        "volume": [1000.0, 1000.0],
        "source": ["test", "test"],
        "as_of": [past_ts, future_ts],
    })
    
    # Write both bars at once (since write_ohlcv currently overwrites)
    write_ohlcv(df, symbol, asset_class)
    
    # 2. Read as_of the past. MUST NOT see the future.
    df_read = read_ohlcv(symbol, as_of=past_ts)
    
    assert len(df_read) == 1, f"Should only see 1 bar (the past one), found {len(df_read)}"
    assert df_read["timestamp_utc"][0] == past_ts
    
    # 3. Verify that without as_of, we see both
    df_full = read_ohlcv(symbol)
    assert len(df_full) == 2, f"Full read should see both bars, found {len(df_full)}"
    
    print("\n[OK] No-Lookahead invariant proved: future 'Ghost Signal' was ignored.")
