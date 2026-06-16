"""
Signal Engine — Command Center
================================
A comprehensive dashboard serving Portfolio Managers, Execution Traders, and Quant Developers.
"""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import polars as pl
import streamlit as st
from pydantic import ValidationError

from signal_engine.config import (
    clear_override,
    get_settings,
    reload_settings,
    write_override,
)
from signal_engine.control import read_control, write_command
from signal_engine.data.store import migrate_ohlcv_partitions

st.set_page_config(
    page_title="Signal Engine — Command Center",
    page_icon="🎛",
    layout="wide",
)

_CACHE_TTL = int(os.environ.get("STREAMLIT_CACHE_TTL", "5"))
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_STORE = _REPO_ROOT / "data_store"

# ─────────────────────────────────────────────────────────────────────────────
# Position tracker
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrackedPosition:
    symbol: str
    net_units: float = 0.0
    avg_price: float = 0.0
    mark_price: float = 0.0  # daemon's last bar-close mark (for the headline scoreboard)
    realized_pnl: float = 0.0

    def direction(self) -> str:
        if self.net_units > 1e-9:
            return "LONG"
        if self.net_units < -1e-9:
            return "SHORT"
        return "FLAT"

    def notional_value(self, current_price: float | None = None) -> float:
        if current_price is None:
            return abs(self.net_units) * self.avg_price
        return abs(self.net_units) * current_price

    def unreal_pnl(self, current_price: float) -> float:
        if self.direction() == "FLAT":
            return 0.0
        return self.net_units * (current_price - self.avg_price)


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders (Graceful Degradation)
# ─────────────────────────────────────────────────────────────────────────────

def _age(ts: datetime.datetime | None) -> str:
    if ts is None:
        return "?"
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=datetime.UTC)
    m = (datetime.datetime.now(datetime.UTC) - ts).total_seconds() / 60
    if m < 1:
        return "just now"
    if m < 60:
        return f"{m:.0f}m ago"
    return f"{m / 60:.1f}h ago"


def _run_id_time(run_id: str | None) -> datetime.datetime | None:
    """Parse the real bar/trade time from a daemon run_id.

    Forward runs are named ``forward_YYYYMMDDHHMMSS`` — that embedded time is the
    bar being processed and is the economically meaningful trade time. The row's
    ``ts`` column is only the write time and is bursty (a batch of bars flushed in
    the same instant), so it is NOT a usable trade time. Returns None for legacy
    run_ids (UUIDs, ``live_demo``) so callers can fall back to ``ts``.
    """
    if not run_id or not str(run_id).startswith("forward_"):
        return None
    stamp = str(run_id).split("_", 1)[1]
    try:
        return datetime.datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(
            tzinfo=datetime.UTC
        )
    except ValueError:
        return None


def last_trade_times() -> dict[str, datetime.datetime]:
    """Most recent trade (bar) time per symbol, derived from run_id.

    Used to stamp each open position with "when it last traded". Scans recent
    fills and keeps the latest run_id-derived time seen per symbol.
    """
    import duckdb

    out: dict[str, datetime.datetime] = {}
    db = _DATA_STORE / "oms.duckdb"
    if not db.exists():
        return out
    try:
        with duckdb.connect(str(db), read_only=True) as con:
            rows = con.execute(
                """
                SELECT symbol, run_id, ts
                FROM oms_ledger
                WHERE status = 'filled'
                ORDER BY ts DESC
                LIMIT 2000
                """
            ).fetchall()
    except Exception:
        return out
    for sym, run_id, ts in rows:
        t = _run_id_time(run_id)
        if t is None and ts is not None:
            t = ts if ts.tzinfo else ts.replace(tzinfo=datetime.UTC)
        if t is None:
            continue
        cur = out.get(str(sym))
        if cur is None or t > cur:
            out[str(sym)] = t
    return out


def system_status() -> dict:
    import duckdb

    daemon_ok = False
    last_seen = None
    db = _DATA_STORE / "obs.duckdb"
    if db.exists():
        try:
            with duckdb.connect(str(db), read_only=True) as con:
                row = con.execute(
                    "SELECT MAX(ts) FROM heartbeats WHERE job = 'forward_daemon'"
                ).fetchone()
                if row and row[0]:
                    last_seen = row[0]
                    if last_seen.tzinfo is None:
                        last_seen = last_seen.replace(tzinfo=datetime.UTC)
                    daemon_ok = (
                        datetime.datetime.now(datetime.UTC) - last_seen
                    ).total_seconds() < 300
        except Exception:
            pass

    # Feed freshness MUST be judged relative to the bar timeframe. With hourly
    # CLOSED bars timestamped by open time, the newest bar is always 60-120 min
    # old by design (the forming bar is withheld until it closes) — that is NOT
    # staleness. A genuinely stalled feed is one that has missed a whole bar.
    try:
        from signal_engine.config import get_settings
        timeframe = get_settings().live_feed.timeframe
    except Exception:
        timeframe = "1h"
    interval_min = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}.get(
        timeframe, 60
    )

    feed_ok = False
    feed_age = None
    next_bar_min = None
    btc = _DATA_STORE / "ohlcv" / "asset_class=crypto" / "symbol=BTC-USDT" / "data.parquet"
    if btc.exists():
        try:
            df = pl.read_parquet(str(btc))
            if len(df):
                ts = df.row(len(df) - 1, named=True)["timestamp_utc"]
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=datetime.UTC)
                now = datetime.datetime.now(datetime.UTC)
                feed_age = (now - ts).total_seconds() / 60
                # Healthy until we've missed a full bar: forming bar (1 interval)
                # + the just-closed bar (1 interval) + a 15-min ingest grace.
                feed_ok = feed_age < (interval_min * 2 + 15)
                # The next NEW closed bar lands at open(newest) + 2 intervals.
                next_close = ts + datetime.timedelta(minutes=interval_min * 2)
                next_bar_min = max(0.0, (next_close - now).total_seconds() / 60)
        except Exception:
            pass

    return {
        "daemon_ok": daemon_ok,
        "last_seen": last_seen,
        "feed_ok": feed_ok,
        "feed_age": feed_age,
        "timeframe": timeframe,
        "next_bar_min": next_bar_min,
    }


def live_prices() -> dict[str, float]:
    out: dict[str, float] = {}
    for display, fname in [
        ("BTC/USDT", "BTC-USDT"),
        ("ETH/USDT", "ETH-USDT"),
        ("SOL/USDT", "SOL-USDT"),
    ]:
        p = _DATA_STORE / "ohlcv" / "asset_class=crypto" / f"symbol={fname}" / "data.parquet"
        if not p.exists():
            continue
        try:
            df = pl.read_parquet(str(p))
            if len(df):
                out[display] = float(df.row(len(df) - 1, named=True)["close"])
        except Exception:
            pass
    return out


@st.cache_data(ttl=2, show_spinner=False)
def live_spot_prices() -> dict[str, float]:
    """Live spot prices for marking open positions in real time.

    Deliberately DECOUPLED from the hourly OHLCV feed the strategy trades on:
    the strategy decides on closed hourly bars (no repaint), but the dashboard
    marks open positions against the current spot tick so unrealized P&L moves
    every few seconds instead of being frozen between hourly rebalances.

    Falls back to the last hourly close per-symbol on any ticker error, so the
    dashboard degrades gracefully if Binance is unreachable. Cached for 5s to
    avoid hammering the exchange on every Streamlit rerun.
    """
    out = live_prices()  # hourly-close baseline / fallback
    try:
        import ccxt  # type: ignore[import-not-found]

        ex = ccxt.binance({"enableRateLimit": True})
        for disp in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
            try:
                last = ex.fetch_ticker(disp).get("last")
                if last:
                    out[disp] = float(last)
            except Exception:
                pass
    except Exception:
        pass
    return out


def compute_positions() -> dict[str, TrackedPosition]:
    """Authoritative open book, read from the daemon's persisted PaperVenue state.

    The daemon (run_forward.py:604) saves the live venue to ``venue_state.json``
    every cycle, with REAL units (`_qty`) and volume-weighted entry prices
    (`_avg_entry`). We read that directly — it is the single source of truth.

    We deliberately do NOT reconstruct the book from `oms_ledger`: those rows are
    per-cycle DELTA orders in dollars (diff_to_order(target, current)), spread
    across many run_ids and mixed sessions, so netting them cannot recover the
    true holdings. The JSON snapshot is exact.
    """
    import json

    positions: dict[str, TrackedPosition] = {}
    state_path = _DATA_STORE / "venue_state.json"
    if not state_path.exists():
        return positions

    try:
        state = json.loads(state_path.read_text())
    except Exception:
        return positions

    qty: dict = state.get("_qty", {}) or {}
    avg_entry: dict = state.get("_avg_entry", {}) or {}
    marks: dict = state.get("_marks", {}) or {}

    for sym, units in qty.items():
        try:
            u = float(units)
        except (TypeError, ValueError):
            continue
        if abs(u) < 1e-12:
            continue
        avg = float(avg_entry.get(sym, 0.0) or 0.0)
        positions[str(sym)] = TrackedPosition(
            symbol=str(sym),
            net_units=u,
            avg_price=avg,
            # Headline scoreboard marks at the daemon's bar-close price so Equity,
            # Deployed Capital and Cash always cross-foot (cash − gross = equity).
            # Live-spot marking is confined to the Open P&L tile / Current Book.
            mark_price=float(marks.get(sym, avg) or avg),
        )

    return positions


def venue_cash() -> float | None:
    """Authoritative cash balance from the persisted PaperVenue state.

    For short positions cash exceeds equity (short sale proceeds), so deriving
    cash as equity − gross_exposure is wrong — read the real figure instead.
    """
    import json

    state_path = _DATA_STORE / "venue_state.json"
    if not state_path.exists():
        return None
    try:
        return float(json.loads(state_path.read_text()).get("cash"))
    except Exception:
        return None


def recent_fills(limit: int = 200) -> pd.DataFrame:
    """Historic trade ledger across ALL runs (most recent first).

    Previously this filtered to a single latest run_id, so it showed only one
    rebalance cycle (a handful of orders). It now returns the full recent trade
    history, with the real bar time parsed from run_id (the ts column is just a
    bursty write time — see `_run_id_time`).
    """
    import duckdb

    db = _DATA_STORE / "oms.duckdb"
    if not db.exists():
        return pd.DataFrame()

    try:
        with duckdb.connect(str(db), read_only=True) as con:
            df = con.execute(
                """
                SELECT ts, run_id, symbol, side, notional, fill_price, status
                FROM oms_ledger
                ORDER BY ts DESC
                LIMIT ?
                """,
                [limit],
            ).df()
    except Exception:
        return pd.DataFrame()

    if df.empty:
        return df

    def _when(row) -> str:
        t = _run_id_time(row["run_id"])
        if t is None:
            ts = row["ts"]
            return pd.to_datetime(ts).strftime("%b %d %H:%M") if ts is not None else "—"
        return t.strftime("%b %d %H:%M")

    out = pd.DataFrame()
    out["Trade Time"] = df.apply(_when, axis=1)
    out["Symbol"] = df["symbol"]
    out["Side"] = df["side"]
    out["Notional"] = df["notional"].apply(lambda x: f"${x:,.2f}" if x == x else "—")
    out["Fill Price"] = df["fill_price"].apply(
        lambda x: f"${x:,.2f}" if (x == x and x is not None) else "—"
    )
    out["Status"] = df["status"]
    return out


def load_account_summary() -> dict:
    """Live daemon account state — equity, session baseline, freshness.

    The live daemon logs portfolio equity to obs.duckdb `metrics` on every
    cycle with tags exactly '{"strategy": "portfolio"}' (see daemon.py:213).
    Older walk-forward BACKTESTS log equity under different tags such as
    '{"strategy": "basket", "instrument": "basket"}'. We must read ONLY the
    portfolio rows — otherwise the dashboard latches onto a days-old backtest
    and shows a frozen, wrong equity (this was the "-28.17%" bug).

    The daemon's run_id rotates every minute (daemon_YYYYMMDD_HHMM), so it is
    useless as a session anchor. Instead we treat a >20-minute gap in the
    equity series as a daemon restart and anchor "initial" to the start of the
    most recent session, giving an honest since-start return.
    """
    import duckdb

    db = _DATA_STORE / "obs.duckdb"
    res = {
        "equity": 10000.0,
        "initial": 10000.0,
        "return_pct": 0.0,
        "run_id": "—",
        "as_of": None,
        "session_start": None,
    }
    if not db.exists():
        return res

    try:
        with duckdb.connect(str(db), read_only=True) as con:
            rows = con.execute(
                """
                SELECT ts, value, run_id
                FROM metrics
                WHERE name = 'equity' AND tags = '{"strategy": "portfolio"}'
                ORDER BY ts ASC
                """
            ).fetchall()
    except Exception:
        return res

    if not rows:
        return res

    # Latest point = current live equity.
    last_ts, last_val, last_run = rows[-1]
    res["equity"] = float(last_val)
    res["run_id"] = str(last_run)
    res["as_of"] = last_ts

    # Anchor "initial" to the start of the current session (last >20min gap).
    session_ts, session_val = rows[0][0], rows[0][1]
    prev_ts = None
    for ts, val, _ in rows:
        if prev_ts is not None and (ts - prev_ts).total_seconds() > 1200:
            session_ts, session_val = ts, val
        prev_ts = ts

    res["initial"] = float(session_val)
    res["session_start"] = session_ts
    if res["initial"] > 0:
        res["return_pct"] = ((res["equity"] / res["initial"]) - 1.0) * 100.0
    return res

def load_worldview() -> pd.DataFrame:
    import duckdb

    db = _DATA_STORE / "llm_features.duckdb"
    if not db.exists():
        return pd.DataFrame()

    try:
        with duckdb.connect(str(db), read_only=True) as con:
            df = con.execute(
                """
                SELECT symbol, as_of, macro_regime, theme, sentiment, confidence, narrative_shift
                FROM worldview_state
                ORDER BY as_of DESC
                LIMIT 20
                """
            ).df()
        return df
    except Exception:
        return pd.DataFrame()

def load_narrative_shifts() -> pd.DataFrame:
    import duckdb

    db = _DATA_STORE / "llm_features.duckdb"
    if not db.exists():
        return pd.DataFrame()

    try:
        with duckdb.connect(str(db), read_only=True) as con:
            df = con.execute(
                "SELECT ts, symbol, theme, reason FROM narrative_audit ORDER BY ts DESC LIMIT 10"
            ).df()
        return df
    except Exception:
        return pd.DataFrame()

def load_tracking_ratio() -> float | None:
    import duckdb

    db = _DATA_STORE / "shadow_tracking.duckdb"
    if not db.exists():
        return None

    try:
        with duckdb.connect(str(db), read_only=True) as con:
            row = con.execute("SELECT tracking_ratio FROM shadow_tracking ORDER BY ts DESC LIMIT 1").fetchone()
            if row:
                return float(row[0])
    except Exception:
        pass
    return None

def load_leaderboard() -> pd.DataFrame:
    from signal_engine.obs.leaderboard import Leaderboard

    db = _DATA_STORE / "obs.duckdb"
    if not db.exists():
        return pd.DataFrame()
    
    try:
        lb = Leaderboard(db)
        return lb.get_rankings().to_pandas()
    except Exception:
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# Application UI
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎛  Signal Engine — Command Center")

# ── Live refresh control ────────────────────────────────────────────────────
# The dashboard's refresh cadence is DELIBERATELY decoupled from the trading
# cadence. The strategy decides on closed hourly bars (no repaint, no lookahead),
# but the terminal re-marks the whole book against live spot every few seconds so
# equity, exposure and P&L all move continuously — like a real trading screen.
with st.sidebar:
    st.header("📡 Live Feed")
    live_on = st.toggle(
        "Auto-refresh", value=True,
        help="Re-mark the book against live spot on a timer. Independent of the "
             "hourly trading cadence — purely a display refresh.",
    )
    refresh_s = st.slider(
        "Refresh every (seconds)", min_value=2, max_value=60, value=5, step=1,
        disabled=not live_on,
        help="How often the screen re-marks to live spot. Trading still happens "
             "only on closed bars.",
    )
    st.caption(
        "Display refresh ≠ trade cadence. Trades fire on **closed bars**; this "
        "slider only controls how fast the screen re-prices open positions."
    )

if live_on:
    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(interval=refresh_s * 1000, key="live_refresh")
    except Exception:
        # Fallback: full-page reload via a 0-height HTML timer if the helper is
        # unavailable in this environment. Still decoupled from trade cadence.
        import streamlit.components.v1 as _components

        _components.html(
            f"<script>setTimeout(function(){{window.parent.location.reload();}},"
            f"{refresh_s * 1000});</script>",
            height=0,
        )

# Load Global State.
# `p` marks positions against LIVE SPOT (refreshes ~5s) so unrealized P&L moves
# in real time, even though the strategy only trades on hourly closed bars.
s = system_status()
p = live_spot_prices()
positions = compute_positions()
last_traded = last_trade_times()
tr = load_tracking_ratio()

# Honest, timeframe-aware header. An hourly feed's newest CLOSED bar is always
# 60-120 min old by design, so we report the cadence and next-bar ETA rather
# than treating normal bar latency as "stale".
_tf = s.get("timeframe", "1h")
_feed_age = s.get("feed_age")
_next = s.get("next_bar_min")
if _feed_age is None:
    st.caption("v2.0 · no market data found")
elif s.get("feed_ok"):
    _nxt = f" · next bar in ~{_next:.0f}m" if _next is not None else ""
    st.caption(
        f"v2.0 · {_tf} feed · last closed bar {_feed_age:.0f}m ago{_nxt} — healthy. "
        f"Prices update once per {_tf} bar (closed-bar-only, no repainting)."
    )
else:
    st.caption(f"v2.0 · ⚠️ {_tf} feed · last bar {_feed_age:.0f}m ago")

# Only warn when a WHOLE bar has been missed — a real stall, not normal latency.
if not s.get("feed_ok") and _feed_age is not None:
    st.warning(
        f"⚠️ The {_tf} feed's newest bar is {_feed_age:.0f} minutes old — older than "
        f"two full {_tf} bars, so the ingest appears to have missed a bar. The daemon "
        "keeps trading on the last closed bar until fresh data arrives."
    )

# ── Header / KPI Strip ──────────────────────────────────────────────────────
sc1, sc2, sc3, sc4, sc5 = st.columns(5)

with sc1:
    if s.get("daemon_ok"):
        st.success("🟢 Daemon")
    else:
        st.error("🔴 Daemon " + _age(s.get("last_seen")))

with sc2:
    if s.get("feed_ok"):
        nxt = s.get("next_bar_min")
        label = f"📡 {s.get('timeframe', '1h')} feed"
        if nxt is not None:
            label += f" · next ~{nxt:.0f}m"
        st.success(label)
    else:
        age_str = f"{s['feed_age']:.0f}m behind" if s.get("feed_age") is not None else "no data"
        st.warning("📡 Feed " + age_str)

with sc3:
    # A tracking ratio of 0 (or None) means shadow tracking has no usable data
    # yet — show "—" rather than a misleading degenerate 0.00 / -1.00.
    if tr is not None and tr > 1e-6:
        tr_color = "normal" if 0.8 <= tr <= 1.2 else "inverse"
        st.metric("Tracking Ratio", f"{tr:.2f}", delta=f"{tr - 1.0:+.2f}", delta_color=tr_color)
    else:
        st.metric("Tracking Ratio", "—", help="No shadow-tracking data yet.")

with sc4:
    btc_price = p.get("BTC/USDT")
    if btc_price:
        st.metric("BTC (live)", f"${btc_price:,.0f}", help="Live spot ticker — refreshes on the dashboard cadence, independent of the hourly trade bar.")

with sc5:
    n_active = sum(1 for pos in positions.values() if pos.direction() != "FLAT")
    st.metric("Active Positions", n_active)

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎛️ Cockpit (PM)", 
    "🧠 Worldview (AI)", 
    "📈 Strategy Attribution", 
    "⚙️ Execution Health", 
    "⚙️ Control & Config"
])

# =====================================================================
# TAB 1: COCKPIT (10x UX Redesign)
# =====================================================================
with tab1:
    acct = load_account_summary()
    initial_cash = acct.get("initial", 10000.0)
    current_run = acct.get("run_id", "—")
    as_of = acct.get("as_of")
    session_start = acct.get("session_start")

    # ── Live mark basis ──────────────────────────────────────────────────────
    # Value the WHOLE book against current spot (`p` = live_spot_prices, ~2s cache)
    # so equity, deployed capital and exposure all move every refresh — decoupled
    # from the hourly trade cadence. Cash is fixed by the venue; equity = cash +
    # Σ(units × live mark), so the scoreboard still cross-foots exactly. Falls back
    # to the daemon's bar-close mark per symbol when a live tick is missing.
    def _mark(pos: TrackedPosition) -> float:
        return p.get(pos.symbol) or pos.mark_price or pos.avg_price

    _cash = venue_cash()
    _live_book_value = sum(pos.net_units * _mark(pos) for pos in positions.values())
    if _cash is not None:
        total_equity = _cash + _live_book_value
    else:
        total_equity = acct["equity"]
    ret_pct = ((total_equity - initial_cash) / initial_cash * 100.0) if initial_cash else 0.0

    # 1. The Narrative Headline
    st.markdown("### 🎙️ Executive Summary")

    # Provenance line — equity is the live venue cash + the open book marked to
    # current spot (re-priced every refresh), so it moves continuously. The
    # daemon's last closed-bar tick is shown separately for trade-cadence context.
    prov = "📌 Equity **marked to live spot** (re-prices every refresh)"
    if as_of:
        prov += f" · last bar tick {_age(as_of)}"
    if session_start is not None:
        prov += f" · session since **{session_start.strftime('%b %d %H:%M')}** at ${initial_cash:,.0f}"
    prov += f" · run `{current_run}`"
    st.caption(prov)
    
    # Calculate Exposure — marked at the SAME live-spot basis as Equity and Cash,
    # so the headline scoreboard cross-foots exactly (cash + Σ units×mark = equity)
    # AND moves in real time. `_mark` falls back to the daemon's bar-close mark when
    # a live tick is missing.
    active_pos = {
        sym: pos for sym, pos in positions.items()
        if pos.direction() != "FLAT"
    }
    gross_exposure = sum(abs(pos.net_units) * _mark(pos) for pos in active_pos.values())
    exposure_pct = (gross_exposure / total_equity) * 100 if total_equity > 0 else 0.0

    # Net (signed) exposure on the same live basis.
    net_exposure = sum(pos.net_units * _mark(pos) for pos in active_pos.values())
    # Stance must agree with the Deployed Capital number shown below: if any
    # meaningful exposure exists it is NOT "in cash". Reserve the cash label for
    # a genuinely flat book (< 0.5% of equity deployed).
    if gross_exposure < total_equity * 0.005:
        stance, stance_color = "FLAT / IN CASH", "⚪"
    elif net_exposure > total_equity * 0.005:
        stance, stance_color = "NET LONG", "🟢"
    elif net_exposure < -total_equity * 0.005:
        stance, stance_color = "NET SHORT", "🔴"
    else:
        stance, stance_color = "MARKET NEUTRAL", "🟡"

    # Get Macro Regime
    wv_df = load_worldview()
    macro_regime = wv_df.iloc[0]["macro_regime"] if not wv_df.empty else None
    
    regime_str = (
        f" The AI Worldview reads the macro regime as **{macro_regime}**."
        if macro_regime else " (No AI worldview generated yet.)"
    )
    if stance == "FLAT / IN CASH":
        st.info(
            f"**{stance_color} The system is currently {stance}** — holding no meaningful "
            f"market exposure." + regime_str
        )
    else:
        st.info(
            f"**{stance_color} The system is currently {stance}** with **{exposure_pct:.1f}%** of equity "
            f"deployed across **{len(active_pos)}** position(s)." + regime_str
        )
    
    st.markdown("---")

    # 2. The Scoreboard (BANs - Big Ass Numbers)
    st.markdown("### 🏦 Account Scoreboard")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Total Portfolio Equity", 
            value=f"${total_equity:,.2f}", 
            delta=f"{ret_pct:+.2f}% vs ${initial_cash:,.0f} start",
            delta_color="normal" if ret_pct >= 0 else "inverse"
        )
    with c2:
        st.metric(
            label="Deployed Capital (Risk)", 
            value=f"${gross_exposure:,.2f}", 
            delta=f"{exposure_pct:.1f}% Exposure",
            delta_color="off"
        )
    with c3:
        # Real cash from the venue (short-sale proceeds make cash > equity, so
        # equity − gross_exposure would understate it). Fall back to the derived
        # value only if the venue state is unreadable.
        _cash = venue_cash()
        available_cash = _cash if _cash is not None else (total_equity - gross_exposure)
        st.metric(
            label="Available Cash",
            value=f"${available_cash:,.2f}",
            help=(
                "Cash balance from the daemon's live venue state. With short "
                "positions this exceeds equity because short-sale proceeds sit in "
                "cash while the borrowed exposure shows as Deployed Capital."
            ),
        )
    with c4:
        session_pnl = total_equity - initial_cash
        st.metric(
            label="Session P&L ($)",
            value=f"${session_pnl:,.2f}",
            delta=f"{ret_pct:+.2f}% since start",
            delta_color="normal" if session_pnl >= 0 else "inverse",
            help=(
                "Real P&L this session = current equity − starting cash. "
                "The strategy rebalances to the current price every cycle, so it "
                "realizes P&L into equity continuously — there is no meaningful "
                "'open unrealized' gap (it would always read ~$0)."
            ),
        )

    st.markdown("---")

    # 3. Current Book (positions snapshot)
    st.markdown("### 🎯 Current Book")

    if not active_pos:
        st.success("✅ Flat — no open positions. All capital is in cash.")
    else:
        # Positions are filled at the hourly closed bar (avg_price), but marked
        # against LIVE SPOT (`p` = live_spot_prices, refreshes ~5s). So per-row
        # "Open P&L" is the genuine drift SINCE the last rebalance and moves in
        # real time — decoupling real-time position status from the hourly
        # trading cadence. It resets toward ~$0 at each hourly rebalance.
        pos_data = []
        total_open_pnl = 0.0
        total_cost = 0.0
        for sym, pos in sorted(active_pos.items()):
            cur = p.get(sym, 0.0) or pos.avg_price
            notional = pos.notional_value(cur)
            entry = pos.avg_price
            open_pnl = pos.unreal_pnl(cur)
            cost = abs(pos.net_units) * entry
            open_ret = (open_pnl / cost * 100) if cost else 0.0
            total_open_pnl += open_pnl
            total_cost += cost
            _lt = last_traded.get(sym)
            pos_data.append({
                "Symbol": sym,
                "Side": pos.direction(),
                "Last Trade": _lt.strftime("%b %d %H:%M") if _lt else "—",
                "Notional ($)": notional,
                "Weight": (notional / total_equity) * 100 if total_equity else 0.0,
                "Entry": entry,
                "Live Price": cur,
                "Open P&L ($)": open_pnl,
                "Open P&L (%)": open_ret,
            })

        # Live mark-to-spot summary — moves every refresh, even between trades.
        open_ret_total = (total_open_pnl / total_cost * 100) if total_cost else 0.0
        st.metric(
            label="📈 Open P&L (mark-to-spot)",
            value=f"${total_open_pnl:,.2f}",
            delta=f"{open_ret_total:+.2f}% since last rebalance",
            delta_color="normal" if total_open_pnl >= 0 else "inverse",
            help=(
                "Unrealized P&L of the open book marked against LIVE spot prices "
                "(refreshes ~every 5s). This is drift since the last hourly "
                "rebalance — it moves in real time and resets toward $0 each cycle. "
                "Cumulative realized P&L is in the Session P&L tile above."
            ),
        )

        pos_df = pd.DataFrame(pos_data)
        st.dataframe(
            pos_df,
            column_config={
                "Symbol": st.column_config.TextColumn("Asset"),
                "Side": st.column_config.TextColumn("Side"),
                "Last Trade": st.column_config.TextColumn(
                    "Last Trade",
                    help="Bar time of the most recent fill in this symbol (UTC)",
                ),
                "Notional ($)": st.column_config.NumberColumn("Notional Size", format="$%.2f"),
                "Weight": st.column_config.ProgressColumn(
                    "Portfolio Weight",
                    help="Share of total equity deployed in this asset",
                    format="%.1f%%", min_value=0, max_value=100,
                ),
                "Entry": st.column_config.NumberColumn(
                    "Entry (last fill)", format="$%.2f",
                    help="Fill price at the last hourly rebalance",
                ),
                "Live Price": st.column_config.NumberColumn(
                    "Live Spot", format="$%.2f",
                    help="Live spot ticker, refreshes ~5s",
                ),
                "Open P&L ($)": st.column_config.NumberColumn("Open P&L $", format="$%.2f"),
                "Open P&L (%)": st.column_config.NumberColumn("Open P&L %", format="%+.2f%%"),
            },
            width="stretch",
            hide_index=True,
        )

        st.caption(
            "Open positions marked against **live spot** (≈5s refresh). The strategy "
            "still trades on **hourly closed bars** — so 'Open P&L' is the real-time "
            "drift since the last rebalance and resets toward $0 each cycle. "
            "Cumulative realized P&L is in the Session P&L tile above."
        )

# =====================================================================
# TAB 2: WORLDVIEW
# =====================================================================
with tab2:
    st.subheader("🧠 Cognitive AI Layer")
    st.caption("Insights from Claude 3.5 / Gemini 1.5")
    
    wv_df = load_worldview()
    audit_df = load_narrative_shifts()
    
    col_regime, col_audit = st.columns([1, 1])
    
    with col_regime:
        st.markdown("#### Latest Context")
        if wv_df.empty:
            st.info("No worldview context generated yet.")
        else:
            latest = wv_df.iloc[0]
            st.metric("Global Macro Regime", latest["macro_regime"])
            
            st.dataframe(
                wv_df[["symbol", "theme", "sentiment", "confidence"]].head(10),
                width="stretch",
                hide_index=True
            )
            
    with col_audit:
        st.markdown("#### 🚨 Narrative Shifts (Audit)")
        if audit_df.empty:
            st.info("No structural breaks detected.")
        else:
            for _, row in audit_df.iterrows():
                st.info(f"**{row['symbol']} ➔ {row['theme']}**\n\n{row['reason']}")


# =====================================================================
# TAB 3: STRATEGY ATTRIBUTION
# =====================================================================
with tab3:
    st.subheader("📈 Incubator Leaderboard")
    lb_df = load_leaderboard()
    
    if lb_df.empty:
        st.info("No leaderboard data found. Run paper trading to populate metrics.")
    else:
        st.dataframe(lb_df, width="stretch", hide_index=True)


# =====================================================================
# TAB 4: EXECUTION HEALTH
# =====================================================================
with tab4:
    st.subheader("📋 Trade History")
    st.caption(
        "Most recent fills across all rebalance cycles (newest first). "
        "'Trade Time' is the bar time parsed from the run_id — the actual decision "
        "time — not the bursty write timestamp."
    )
    fills_df = recent_fills()

    if fills_df.empty:
        st.info("No fills logged.")
    else:
        # Style the rows
        def color_side(val):
            color = '#1f77b4' if val == 'buy' else '#d62728'
            return f'color: {color}'

        st.dataframe(
            fills_df.style.map(color_side, subset=['Side']),
            width="stretch",
            hide_index=True,
            height=500
        )


    # ===================================================================
    # TAB 5: CONTROL & CONFIG
    # ===================================================================
    with tab5:
        # Persistent banner state
        if "restart_banner" not in st.session_state:
            st.session_state.restart_banner = False
        if "config_success" not in st.session_state:
            st.session_state.config_success = ""
        if "config_error" not in st.session_state:
            st.session_state.config_error = ""

        # Helper: render apply-scope badge
        BADGE = {"live": "🟢", "next_cycle": "🟡", "restart": "🟠", "migrate": "🔴"}

        def _badge(scope: str) -> str:
            return BADGE.get(scope, "🟢")

        # Engine Control Panel
        st.subheader("🖥️ Engine Control")
        ctrl = read_control()
        state = ctrl["state"]
        ack = ctrl["ack"]
        running = state.get("running", False)
        paused = state.get("paused", False)
        status_label = "⏸ Paused" if paused else ("▶ Running" if running else "⏹ Stopped")

        col_status, col_pause, col_restart, col_reset = st.columns(4)
        with col_status:
            st.metric("Daemon", status_label)
        with col_pause:
            if paused:
                if st.button("▶ Resume", type="primary", use_container_width=True):
                    write_command("resume")
                    st.rerun()
            else:
                if st.button("⏸ Pause", use_container_width=True):
                    write_command("pause")
                    st.rerun()
        with col_restart:
            if st.button("🔄 Restart", use_container_width=True):
                write_command("restart")
                st.rerun()
        with col_reset:
            confirm_reset = st.text_input(
                "Type RESET to confirm",
                placeholder="",
                key="reset_confirm_input",
            )
            if st.button(
                "💸 Reset to $10k",
                use_container_width=True,
                disabled=confirm_reset != "RESET",
            ):
                write_command("reset")
                st.session_state.reset_confirm_input = ""
                st.rerun()

        # Last ack display
        if ack.get("id"):
            ack_status = ack.get("status", "")
            ack_color = "green" if ack_status == "applied" else "red"
            st.markdown(
                f"**Last command:** `{ack.get('action', '')}` — "
                f":{ack_color}[{ack_status}]"
                + (f" — _{ack.get('error', '')}_" if ack.get("error") else ""),
            )

        st.divider()

        # Load config snapshots for comparison display
        overrides_path = _REPO_ROOT / "config.overrides.yaml"
        snap = get_settings()
        st.session_state._cfg_snap = snap
        if overrides_path.exists():
            bak = overrides_path.with_suffix(".yaml.bak")
            overrides_path.rename(bak)
            try:
                reload_settings()
                st.session_state._cfg_base = get_settings()
            finally:
                bak.rename(overrides_path)
                reload_settings()
        else:
            st.session_state._cfg_base = snap

        def _current(key: str) -> str:
            """Effective value from current settings."""
            parts = key.split(".")
            val = st.session_state._cfg_snap
            for p in parts:
                if hasattr(val, p):
                    val = getattr(val, p, None)
                elif isinstance(val, dict):
                    val = val.get(p)
                else:
                    return "—"
                if val is None:
                    return "—"
            return str(val) if val is not None else "—"

        def _base(key: str) -> str:
            """Base config value (no overrides applied)."""
            parts = key.split(".")
            val = st.session_state._cfg_base
            for p in parts:
                if hasattr(val, p):
                    val = getattr(val, p, None)
                elif isinstance(val, dict):
                    val = val.get(p)
                else:
                    return "—"
                if val is None:
                    return "—"
            return str(val) if val is not None else "—"

        scopes_needing_restart: set = set()
        TIMEFRAME_SCOPES = ("migrate",)

        def _form_edit(
            group_key: str,
            label: str,
            scope: str,
            fields: list,
        ) -> set:
            needs: set = set()
            with st.expander(f"{_badge(scope)} {label}", expanded=True):
                with st.form(group_key, border=True):
                    values: dict = {}
                    for dot_key, field_label, field_type, extra in fields:
                        current_val = _current(dot_key)
                        try:
                            cv = float(current_val) if current_val not in ("—", "True", "False") else None
                        except (ValueError, TypeError):
                            cv = None
                        if field_type is bool:
                            values[dot_key] = st.checkbox(
                                field_label, value=current_val == "True"
                            )
                        elif field_type is int:
                            values[dot_key] = st.number_input(
                                field_label,
                                value=int(cv) if cv is not None else 0,
                                step=extra.get("step", 1),
                                format="%d",
                            )
                        elif field_type is float:
                            values[dot_key] = st.number_input(
                                field_label,
                                value=float(cv) if cv is not None else 0.0,
                                step=extra.get("step", 0.01),
                            )
                        elif field_type is str and extra.get("options"):
                            opts = extra["options"]
                            idx = opts.index(current_val) if current_val in opts else 0
                            values[dot_key] = st.selectbox(
                                field_label, opts, index=idx
                            )
                        else:
                            values[dot_key] = st.text_input(
                                field_label, value=current_val
                            )

                    submitted = st.form_submit_button(
                        f"Apply {label}", use_container_width=True
                    )
                    reset_default = st.form_submit_button(
                        "↩ Reset to default", use_container_width=True
                    )

                    if submitted:
                        nested: dict = {}
                        for dot_key, val in values.items():
                            parts = dot_key.split(".")
                            node = nested
                            for p in parts[:-1]:
                                node = node.setdefault(p, {})
                            node[parts[-1]] = val
                        try:
                            reload_settings()
                            write_override(nested)
                            st.session_state.config_success = f"{label} updated."
                            st.session_state.config_error = ""
                            if scope in TIMEFRAME_SCOPES:
                                needs.add("migrate")
                            elif scope == "restart":
                                needs.add("restart")
                        except ValidationError as e:
                            errs = "; ".join(
                                ".".join(str(x) for x in ee["loc"])
                                + ": " + ee["msg"]
                                for ee in e.errors()
                            )
                            st.session_state.config_error = (
                                str(e.error_count())
                                + " validation error(s): "
                                + errs
                            )
                            st.session_state.config_success = ""

                    if reset_default:
                        try:
                            keys_to_clear = [f[0] for f in fields]
                            reload_settings()
                            clear_override(keys_to_clear)
                            st.session_state.config_success = f"{label} reset."
                            st.session_state.config_error = ""
                        except Exception as e:
                            st.session_state.config_error = str(e)

            return needs

        # ── Display ─────────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "display", "🟢 Display", "live",
            [("display.refreshCadence", "Refresh cadence (seconds)", int, {"step": 1})],
        )

        # ── Live Feed ──────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "live_feed", "🔴 Live Feed", "migrate",
            [
                ("live_feed.enabled", "Enabled", bool, {}),
                (
                    "live_feed.timeframe", "Timeframe", str,
                    {"options": ["1m", "5m", "15m", "1h", "4h", "1d"]},
                ),
                ("live_feed.lookback_bars", "Lookback bars", int, {"step": 1}),
                (
                    "live_feed.max_history_bars", "Max history bars", int,
                    {"step": 100},
                ),
            ],
        )

        # ── Risk ───────────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "risk", "🟡 Risk", "next_cycle",
            [
                ("risk.caps.leverage", "Max leverage", float, {"step": 0.1}),
                ("risk.caps.per_instrument", "Per-instrument cap", float, {"step": 0.01}),
                (
                    "risk.caps.portfolio_dd_killswitch",
                    "Portfolio DD killswitch", float, {"step": 0.01},
                ),
                ("risk.caps.max_positions", "Max positions", int, {"step": 1}),
                ("risk.caps.stop_loss_pct", "Stop loss %", float, {"step": 0.001}),
                ("risk.vol_target", "Vol target", float, {"step": 0.001}),
            ],
        )

        # ── Execution ─────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "execution", "🟠 Execution", "restart",
            [
                (
                    "execution.mode", "Mode", str,
                    {"options": ["internal_sim", "testnet", "live"]},
                ),
                (
                    "execution.order_timeout_sec", "Order timeout (sec)", int,
                    {"step": 1},
                ),
                ("execution.retry_max", "Max retries", int, {"step": 1}),
            ],
        )

        # ── LLM ─────────────────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "llm", "🟡 LLM / Worldview", "next_cycle",
            [
                (
                    "llm.model", "Model", str,
                    {
                        "options": [
                            "gpt-4o-mini", "gpt-4o", "claude-sonnet",
                            "claude-haiku", "gemini-2.0-flash",
                        ]
                    },
                ),
                ("llm.staleness_hours", "Staleness hours", int, {"step": 1}),
                (
                    "llm.spend_budget.daily_cap_usd", "Daily spend cap (USD)",
                    float, {"step": 1.0},
                ),
            ],
        )

        # ── Universe ────────────────────────────────────────────────────────────
        with st.expander("🟠 Universe", expanded=True):
            with st.form("universe", border=True):
                univ_syms = "\n".join(
                    st.session_state._cfg_snap.universe.instruments
                )
                univ_syms = st.text_area(
                    "Instruments (one per line)",
                    value=univ_syms,
                    height=120,
                    help="⚠️ Restart required.",
                )
                submitted = st.form_submit_button(
                    "Apply Universe", use_container_width=True
                )
                if submitted:
                    syms = [s.strip() for s in univ_syms.split("\n") if s.strip()]
                    try:
                        write_override({"universe": {"instruments": syms}})
                        scopes_needing_restart.add("restart")
                        st.session_state.config_success = "Universe updated."
                        st.session_state.config_error = ""
                    except ValidationError as e:
                        st.session_state.config_error = str(e)
                        st.session_state.config_success = ""

        # ── Validation ─────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "validation", "🟠 Validation", "restart",
            [
                ("validation.train_bars", "Train bars", int, {"step": 10}),
                ("validation.test_bars", "Test bars", int, {"step": 5}),
                ("validation.step_bars", "Step bars", int, {"step": 5}),
                ("validation.embargo_bars", "Embargo bars", int, {"step": 5}),
            ],
        )

        # ── Daemon ───────────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "daemon", "🟡 Daemon", "next_cycle",
            [
                (
                    "daemon.tick_interval_sec", "Tick interval (seconds)", int,
                    {"step": 1},
                ),
            ],
        )

        # ── Promotion ───────────────────────────────────────────────────────────
        scopes_needing_restart |= _form_edit(
            "promotion", "🟡 Promotion", "next_cycle",
            [
                ("promotion.min_live_days", "Min live days", int, {"step": 1}),
                (
                    "promotion.min_rolling_sharpe", "Min rolling Sharpe", float,
                    {"step": 0.1},
                ),
                ("promotion.max_drawdown", "Max drawdown", float, {"step": 0.01}),
                ("promotion.drift_limit", "Drift limit", float, {"step": 0.01}),
            ],
        )

        # ── Store Migration ────────────────────────────────────────────────────
        with st.expander("🔴 Store Migration", expanded=False):
            st.caption(
                "Move pre-timeframe-partitioned OHLCV data to the new "
                ".../timeframe={tf}/ layout. Idempotent — safe to run twice."
            )
            if st.button("Migrate OHLCV Store", use_container_width=True):
                try:
                    n = migrate_ohlcv_partitions(get_settings().store_path)
                    st.session_state.config_success = f"Migrated {n} file(s)."
                    st.session_state.config_error = ""
                except Exception as e:
                    st.session_state.config_error = str(e)

        # ── Status messages ─────────────────────────────────────────────────────
        if st.session_state.config_success:
            st.success(st.session_state.config_success)
        if st.session_state.config_error:
            st.error(st.session_state.config_error)

        # ── Restart banner ────────────────────────────────────────────────────
        # Show banner when: (a) a 🟠/🔴 config change was just submitted but
        # the daemon hasn't acknowledged the restart yet, OR (b) a restart banner
        # is latched AND the daemon hasn't yet confirmed restart was applied.
        cmd_id = ctrl["command"]["id"]
        needs_restart_ack = bool(scopes_needing_restart)
        daemon_ackd_restart = (
            ack.get("id") == state.get("last_applied_id", "")
            and ack.get("action") == "restart"
        )
        if needs_restart_ack and not daemon_ackd_restart:
            st.session_state.restart_banner = True
            st.warning(
                "⚠️ One or more 🟠/🔴 settings changed — a **daemon restart** "
                "is required. Use the **Restart** button above."
            )
        elif daemon_ackd_restart:
            st.session_state.restart_banner = False
