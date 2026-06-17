import re
from pathlib import Path

app_path = Path("api/app.py")
content = app_path.read_text()

# We will inject the SSE endpoint
sse_imports = """
import asyncio
import json
from fastapi.responses import JSONResponse, StreamingResponse
from signal_engine.execution.paper import PaperVenue
from signal_engine.costs.cost_model import CostModel
"""

content = content.replace(
    "from fastapi.responses import JSONResponse",
    sse_imports
)

sse_endpoint = """
# ---------------------------------------------------------------------------
# Real-Time SSE Stream (Zero-Latency UI updates)
# ---------------------------------------------------------------------------
async def ui_event_generator():
    import duckdb
    import ccxt
    
    store = _store()
    settings = get_settings()
    venue_state_path = store / "venue_state.json"
    ex = ccxt.binance({"enableRateLimit": True})
    
    # We poll in the background without blocking the UI thread
    while True:
        try:
            # 1. Fetch live prices
            live_prices = {}
            for sym in ["BTC/USDT", "ETH/USDT", "SOL/USDT"]:
                try:
                    live_prices[sym] = ex.fetch_ticker(sym).get("last", 0.0)
                except Exception:
                    pass

            # 2. Read Venue State for positions
            cash = 10000.0
            positions = {}
            if venue_state_path.exists():
                try:
                    data = json.loads(venue_state_path.read_text())
                    cash = float(data.get("cash", 10000.0))
                    positions = data.get("_qty", {})
                except Exception:
                    pass
            
            # 3. Calculate Real-Time Equity
            equity = cash
            for sym, qty in positions.items():
                price = live_prices.get(sym, 0.0)
                equity += qty * price
                
            # 4. Construct payload
            payload = {
                "equity": equity,
                "session_pnl": equity - 10000.0,
                "btc_price": live_prices.get("BTC/USDT", 0.0),
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat()
            }
            
            yield f"data: {json.dumps(payload)}\\n\\n"
            
        except Exception as e:
            log.error(f"SSE Error: {e}")
            
        await asyncio.sleep(2.0) # Tick every 2 seconds

@app.get("/stream", tags=["ui"])
async def stream():
    \"\"\"Server-Sent Events endpoint for real-time dashboard updates.\"\"\"
    return StreamingResponse(ui_event_generator(), media_type="text/event-stream")

"""

# Insert right before the Health endpoint
content = content.replace(
    "# ---------------------------------------------------------------------------\n# Health endpoint",
    sse_endpoint + "\n# ---------------------------------------------------------------------------\n# Health endpoint"
)

app_path.write_text(content)
