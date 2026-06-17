import re
from pathlib import Path

app_path = Path("dashboard/app.py")
content = app_path.read_text()

# Fix BTC path long line
content = re.sub(
    r'btc = _DATA_STORE / "ohlcv" / "asset_class=crypto" / "symbol=BTC-USDT" / f"timeframe=\{timeframe\}" / "data\.parquet"',
    r'ohlcv_root = _DATA_STORE / "ohlcv" / "asset_class=crypto"\n    btc = ohlcv_root / "symbol=BTC-USDT" / f"timeframe={timeframe}" / "data.parquet"',
    content
)

# Fix loop P path long line
content = re.sub(
    r'p = _DATA_STORE / "ohlcv" / "asset_class=crypto" / f"symbol=\{fname\}" / f"timeframe=\{timeframe\}" / "data\.parquet"',
    r'ohlcv_root = _DATA_STORE / "ohlcv" / "asset_class=crypto"\n        p = ohlcv_root / f"symbol={fname}" / f"timeframe={timeframe}" / "data.parquet"',
    content
)

# Fix help text long line
content = re.sub(
    r'\{"step": 0\.01, "help": "Fractional drawdown \(e\.g\. 0\.1=10%\) that halts all trading\."\},',
    r'{\n                    "step": 0.01,\n                    "help": "Fractional drawdown (e.g. 0.1=10%) that halts all trading.",\n                },',
    content
)

app_path.write_text(content)
