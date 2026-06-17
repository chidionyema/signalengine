"""
Signal Engine — Alpha API (Phase 5, spec Part 15).

A minimal JSON API exposing live signals for external consumers (other bots, dashboards,
third-party systems). Every signal carries its full provenance chain so consumers can
audit exactly what data and parameters generated it.

Endpoints:
  GET /signals/active        — all non-experimental strategies with their current signals
  GET /signals/{strategy}    — detail for one strategy
  GET /signals/{strategy}/track-record   — the strategy's full track record
  GET /health               — system health check (mirrors obs/health.py)
  GET /                       — API self-description

Security note: this API exposes strategy parameters and performance data.
In production, protect it with HTTP basic auth, mutual TLS, or a VPN.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse

from signal_engine.config import get_settings
from signal_engine.obs.health import health_check
from signal_engine.obs.leaderboard import Leaderboard
from signal_engine.research.fit_store import FitStore

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

log = logging.getLogger(__name__)

app = FastAPI(
    title="Signal Engine — Alpha API",
    description=(
        "Automated signal distribution API. Every signal carries its full provenance "
        "chain: the hash of the training data, the out-of-sample track record, "
        "and the validation evidence that earned it the right to be published."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

_DATA_STORE: Path | None = None


def _store() -> Path:
    global _DATA_STORE
    if _DATA_STORE is None:
        _DATA_STORE = get_settings().store_path
    return _DATA_STORE


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _dt_to_str(dt: Any) -> str | None:
    if dt is None:
        return None
    if hasattr(dt, "isoformat"):
        return dt.isoformat()
    return str(dt)


def _format_signal_response(
    strategy_name: str,
    instrument: str,
    direction: int,
    confidence: float,
    status: str,
    provenance: dict[str, Any],
    track_record: dict[str, Any],
) -> dict[str, Any]:
    return {
        "strategy": strategy_name,
        "instrument": instrument,
        "direction": direction,  # 1 = long, -1 = short, 0 = flat
        "size": 0.0 if status == "experimental" else provenance.get("size", 0.0),
        "confidence": confidence,
        "status": status,
        "horizon": provenance.get("horizon", "1d"),
        "thesis": provenance.get("thesis", ""),
        "generated_at": provenance.get("generated_at", ""),
        "provenance": {
            "data_hash": provenance.get("data_hash", ""),
            "scope": provenance.get("scope", ""),
            "as_of": provenance.get("as_of", ""),
            "fitted_params": provenance.get("params", {}),
            "combine_weight": provenance.get("weight", 0.0),
        },
        "track_record": track_record,
        "_links": {
            "self": f"/signals/{strategy_name}",
            "track_record": f"/signals/{strategy_name}/track-record",
            "health": "/health",
        },
    }



# ---------------------------------------------------------------------------
# Real-Time SSE Stream (Zero-Latency UI updates)
# ---------------------------------------------------------------------------
async def ui_event_generator():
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
            
            yield f"data: {json.dumps(payload)}\n\n"
            
        except Exception as e:
            log.error(f"SSE Error: {e}")
            
        await asyncio.sleep(2.0) # Tick every 2 seconds

@app.get("/stream", tags=["ui"])
async def stream():
    """Server-Sent Events endpoint for real-time dashboard updates."""
    return StreamingResponse(ui_event_generator(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

@app.get("/health", tags=["system"])
def health() -> JSONResponse:
    """
    System health check mirroring obs/health.py.

    Returns:
        healthy          bool
        issues           list[str]
        duckdb_integrity dict[str, bool]
        last_heartbeat   str | null
        checked_at       str
    """
    report = health_check(_store())
    return JSONResponse(
        content=report,
        status_code=200 if report["healthy"] else 503,
    )


# ---------------------------------------------------------------------------
# Root / self-description
# ---------------------------------------------------------------------------

@app.get("/", tags=["api"], include_in_schema=False)
def root() -> dict[str, Any]:
    return {
        "name": "Signal Engine — Alpha API",
        "version": "0.1.0",
        "endpoints": [
            {"path": "/signals/active", "method": "GET", "description": "All active signals"},
            {
                "path": "/signals/{strategy}",
                "method": "GET",
                "description": "One strategy's signal"},
            {
                "path": "/signals/{strategy}/track-record",
                "method": "GET",
                "description": "One strategy's full track record",
            },
            {"path": "/health", "method": "GET", "description": "System health check"},
        ],
    }


# ---------------------------------------------------------------------------
# Signals endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/signals/active",
    tags=["signals"],
    summary="All active (non-experimental) signals",
    description=(
        "Returns every strategy that has advanced past the experimental stage. "
        "Experimental strategies (those without a promotion gate pass) are excluded. "
        "Each signal includes its provenance string (data hash) and track record "
        "(OOS Sharpe, MaxDD, Hit Rate, trade count)."
    ),
)
def active_signals(
    instrument: str | None = Query(
        None, description="Filter signals by instrument, e.g. 'BTC/USDT'"
    ),
    min_confidence: float = Query(
        0.0, ge=0.0, le=1.0, description="Minimum confidence threshold"
    ),
    max_results: int = Query(
        50, ge=1, le=200, description="Maximum number of signals to return"
    ),
) -> dict[str, Any]:
    """
    Returns all strategies with their current signals, provenance, and track records.

    Experimental strategies (no promotion gate pass) are excluded.
    Results are sorted by OOS Sharpe descending.
    """
    store = _store()
    obs_db = store / "obs.duckdb"
    fits_db = store / "fits.duckdb"

    if not fits_db.exists():
        raise HTTPException(status_code=503, detail="fits.duckdb not found")

    lb = Leaderboard(obs_db)
    rankings = lb.get_rankings()

    # Load strategy states from FitStore
    fit_store = FitStore(fits_db)
    states = fit_store.get_all_strategy_states()

    # Load fitted models for provenance
    # (strategy_name -> FittedModel with params/weight/data_hash)
    scope = "pooled"
    try:
        fitted_models = {
            m.strategy_name: m for m in fit_store.latest(scope=scope)
        }
    except Exception:
        fitted_models = {}

    results: list[dict[str, Any]] = []

    for row in rankings.iter_rows(named=True):
        strat = str(row.get("Strategy", ""))
        instr = str(row.get("Instrument", ""))
        conf = float(row.get("Sharpe", 0.0))  # use Sharpe as confidence proxy
        state = states.get(strat, {})
        lifecycle = state.get("lifecycle_state", "candidate")

        # Exclude experimental / candidate strategies
        if lifecycle in ("candidate", "", None):
            continue

        # Instrument filter
        if instrument and instr != instrument:
            continue

        # Confidence filter
        if conf < min_confidence:
            continue

        # Provenance from the fitted model
        fitted = fitted_models.get(strat)
        provenance = {
            "data_hash": fitted.data_hash if fitted else "",
            "scope": scope,
            "as_of": _dt_to_str(fitted.as_of) if fitted else "",
            "params": fitted.params if fitted else {},
            "weight": float(fitted.weight) if fitted else 0.0,
            "horizon": "1d",
            "thesis": "",
            "generated_at": _dt_to_str(datetime.datetime.now(datetime.UTC)),
        }

        # Determine direction from the return / weight
        ret = float(row.get("Return", 0))
        direction = 1 if ret > 0 else (-1 if ret < 0 else 0)

        track_record = {
            "oos_sharpe_deflated": float(row.get("Sharpe", 0.0)),
            "hit_rate": float(row.get("Hit Rate", 0.0)),
            "max_dd": float(row.get("MaxDD", 0.0)),
            "total_return": float(row.get("Return", 0.0)),
            "n_bars": int(row.get("Days Active", 0)),
        }

        results.append(
            _format_signal_response(
                strategy_name=strat,
                instrument=instr,
                direction=direction,
                confidence=conf,
                status=lifecycle,
                provenance=provenance,
                track_record=track_record,
            )
        )

        if len(results) >= max_results:
            break

    return {
        "signals": results,
        "count": len(results),
        "filters": {
            "instrument": instrument,
            "min_confidence": min_confidence,
            "max_results": max_results,
        },
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }


@app.get(
    "/signals/{strategy}",
    tags=["signals"],
    summary="One strategy's current signal",
)
def strategy_signal(strategy: str) -> dict[str, Any]:
    """Return the signal and provenance for one named strategy."""
    store = _store()
    obs_db = store / "obs.duckdb"
    fits_db = store / "fits.duckdb"

    lb = Leaderboard(obs_db)
    rankings = lb.get_rankings()

    # Find the strategy in rankings
    strat_rows = rankings.filter(
        rankings["Strategy"] == strategy
    )
    if strat_rows.is_empty():
        raise HTTPException(status_code=404, detail=f"Strategy '{strategy}' not found")

    row = strat_rows.row(0, named=True)

    # Load strategy state
    fit_store = FitStore(fits_db)
    state = fit_store.get_strategy_state(strategy)
    lifecycle = (state or {}).get("lifecycle_state", "unknown")

    # Load fitted model for provenance
    try:
        fitted_models = {m.strategy_name: m for m in fit_store.latest(scope="pooled")}
        fitted = fitted_models.get(strategy)
    except Exception:
        fitted = None

    ret = float(row.get("Return", 0))
    direction = 1 if ret > 0 else (-1 if ret < 0 else 0)
    conf = float(row.get("Sharpe", 0.0))

    provenance = {
        "data_hash": fitted.data_hash if fitted else "",
        "scope": "pooled",
        "as_of": _dt_to_str(fitted.as_of) if fitted else "",
        "params": fitted.params if fitted else {},
        "weight": float(fitted.weight) if fitted else 0.0,
        "horizon": "1d",
        "generated_at": _dt_to_str(datetime.datetime.now(datetime.UTC)),
    }

    track_record = {
        "oos_sharpe_deflated": float(row.get("Sharpe", 0.0)),
        "hit_rate": float(row.get("Hit Rate", 0.0)),
        "max_dd": float(row.get("MaxDD", 0.0)),
        "total_return": float(row.get("Return", 0.0)),
        "n_bars": int(row.get("Days Active", 0)),
    }

    return _format_signal_response(
        strategy_name=strategy,
        instrument=str(row.get("Instrument", "")),
        direction=direction,
        confidence=conf,
        status=lifecycle,
        provenance=provenance,
        track_record=track_record,
    )


@app.get(
    "/signals/{strategy}/track-record",
    tags=["signals"],
    summary="One strategy's full track record",
)
def strategy_track_record(strategy: str) -> dict[str, Any]:
    """Return the full provenance-carrying track record for one strategy."""
    store = _store()
    obs_db = store / "obs.duckdb"
    fits_db = store / "fits.duckdb"

    lb = Leaderboard(obs_db)
    rankings = lb.get_rankings()
    strat_rows = rankings.filter(rankings["Strategy"] == strategy)

    if strat_rows.is_empty():
        raise HTTPException(status_code=404, detail=f"Strategy '{strategy}' not found")

    row = strat_rows.row(0, named=True)

    fit_store = FitStore(fits_db)
    state = fit_store.get_strategy_state(strategy)
    fitted_models = {m.strategy_name: m for m in fit_store.latest(scope="pooled")}
    fitted = fitted_models.get(strategy)

    promotion_decision = (state or {}).get("promotion_decision", {})
    return {
        "strategy": strategy,
        "instrument": str(row.get("Instrument", "")),
        "lifecycle_state": (state or {}).get("lifecycle_state", "unknown"),
        "ramp_state": (state or {}).get("ramp_state", None),
        "data_hash": fitted.data_hash if fitted else "",
        "fitted_params": fitted.params if fitted else {},
        "combine_weight": float(fitted.weight) if fitted else 0.0,
        "scope": "pooled",
        "as_of": _dt_to_str(fitted.as_of) if fitted else "",
        "oos_sharpe_deflated": float(row.get("Sharpe", 0.0)),
        "hit_rate": float(row.get("Hit Rate", 0.0)),
        "max_dd": float(row.get("MaxDD", 0.0)),
        "total_return": float(row.get("Return", 0.0)),
        "days_active": int(row.get("Days Active", 0)),
        "promotion_criteria": promotion_decision.get("reasons", {}) if promotion_decision else {},
        "promotion_details": promotion_decision.get("details", {}) if promotion_decision else {},
        "promotion_run_at": promotion_decision.get("run_at", "") if promotion_decision else "",
        "updated_at": _dt_to_str((state or {}).get("updated_at")),
    }
