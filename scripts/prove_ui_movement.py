import datetime
import polars as pl
import duckdb
import ccxt
from pathlib import Path

_DATA_STORE = Path("data_store")

def live_prices():
    out = {}
    timeframe = "1h"
    for display, fname in [("BTC/USDT", "BTC-USDT"), ("ETH/USDT", "ETH-USDT"), ("SOL/USDT", "SOL-USDT")]:
        p = _DATA_STORE / "ohlcv" / "asset_class=crypto" / f"symbol={fname}" / f"timeframe={timeframe}" / "data.parquet"
        if p.exists():
            df = pl.read_parquet(str(p))
            if len(df):
                out[display] = float(df.row(len(df) - 1, named=True)["close"])
    return out

def prove_live_updates():
    print(f"[{datetime.datetime.now()}] --- PROOF START ---")
    
    # 1. Check Baseline (Hourly File)
    baseline = live_prices()
    print(f"File Baseline Prices (1h close): {baseline}")
    
    # 2. Check Real-Time (Exchange Fetch)
    ex = ccxt.binance({"enableRateLimit": True})
    live = {}
    print("Fetching live tickers from Binance...")
    for disp in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
        try:
            ticker = ex.fetch_ticker(disp)
            live[disp] = ticker.get("last")
        except Exception as e:
            print(f"Error fetching {disp}: {e}")
    
    print(f"Live Exchange Prices: {live}")
    
    # 3. Calculate Delta
    for sym in baseline:
        if sym in live:
            delta = live[sym] - baseline[sym]
            print(f"Delta for {sym}: {delta:+.4f} ({'MOVING' if delta != 0 else 'STATIC'})")

    # 4. Check obs.duckdb Heartbeats
    db = _DATA_STORE / "obs.duckdb"
    with duckdb.connect(str(db), read_only=True) as con:
        hb = con.execute("SELECT MAX(ts) FROM heartbeats").fetchone()[0]
        print(f"Latest Daemon Heartbeat: {hb}")

    print(f"[{datetime.datetime.now()}] --- PROOF END ---")

if __name__ == "__main__":
    prove_live_updates()
