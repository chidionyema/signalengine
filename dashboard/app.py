"""
Signal Engine Incubator Dashboard — Phase 2.

Streamlit app providing a real-time visual cockpit for tracking strategy performance.
Built with native Polars/DuckDB support; requires zero HTML/JS.

Components:
  • Leaderboard:  ranked table of all active strategies (Sharpe / Return / MaxDD / Status).
  • Equity Panel: multi-line Plotly chart of cumulative equity vs BTC Buy-and-Hold benchmark.
  • LLM Burn Monitor: progress bar of month-to-date spend vs daily_cap_usd.
  • Strategy Drill-down: click a strategy to see parameters, equity series, and trade log.
  • Health Status:  system heartbeat + DuckDB integrity indicators.

Data refresh: @st.cache_data with a 5-minute TTL (configurable via STREAMLIT_CACHE_TTL env).

Launch:
    streamlit run dashboard/app.py
    # Or via docker-compose:
    #   docker compose up web-ui
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Signal Engine — Incubator",
    page_icon="📊",
    layout="wide",
    menu_items={
        "About": "## Signal Engine Incubator\nAutomated strategy evaluation pipeline "
        "(spec Parts 13A–17). Every number reported is out-of-sample.",
    },
)

_CACHE_TTL_SECONDS: int = int(os.environ.get("STREAMLIT_CACHE_TTL", "300"))

# Resolve the signal_engine data store relative to this file's grandparent.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_STORE = _REPO_ROOT / "data_store"
_OBS_DB = _DATA_STORE / "obs.duckdb"
_LLM_CACHE_DB = _DATA_STORE / "llm_features.duckdb"
_FITS_DB = _DATA_STORE / "fits.duckdb"
_OMS_DB = _DATA_STORE / "oms.duckdb"


# ---------------------------------------------------------------------------
# Cached data loaders (polled every _CACHE_TTL_SECONDS)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_rankings() -> pd.DataFrame:
    """Load strategy rankings from obs.duckdb via the Leaderboard."""
    try:
        from signal_engine.obs.leaderboard import Leaderboard

        lb = Leaderboard(_OBS_DB)
        df = lb.get_rankings()
        return df.to_pandas() if not df.is_empty() else pd.DataFrame()
    except Exception as exc:
        st.warning(f"Could not load rankings: {exc}")
        return pd.DataFrame()


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_equity_curves() -> pd.DataFrame:
    """Load equity curves from obs.duckdb."""
    try:
        from signal_engine.obs.leaderboard import Leaderboard

        lb = Leaderboard(_OBS_DB)
        df = lb.get_equity_curves()
        return df.to_pandas() if not df.is_empty() else pd.DataFrame()
    except Exception as exc:
        st.warning(f"Could not load equity curves: {exc}")
        return pd.DataFrame()


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_llm_spend() -> tuple[float, float]:
    """Return (spent_today_usd, daily_cap_usd) from the LLM spend sidecar."""
    try:
        from signal_engine.config import get_settings
        from signal_engine.features.llm_cache import spend_today, utc_day

        cap = get_settings().llm.spend_budget.daily_cap_usd
        spent = spend_today(utc_day(), cache_path=_LLM_CACHE_DB)
        return float(spent), float(cap)
    except Exception:
        return 0.0, 2.0  # defaults from config.yaml


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_strategy_detail(strategy_name: str) -> dict:
    """Load full detail for one strategy (metrics + equity series + trades)."""
    try:
        from signal_engine.obs.leaderboard import Leaderboard

        lb = Leaderboard(_OBS_DB)
        return lb.get_strategy_detail(strategy_name)
    except Exception as exc:
        st.warning(f"Could not load strategy detail: {exc}")
        return {}


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_trades(strategy_name: str | None = None, limit: int = 50) -> pd.DataFrame:
    """Load the most recent trade log from oms.duckdb."""
    try:
        from signal_engine.obs.leaderboard import Leaderboard

        lb = Leaderboard(_OBS_DB)
        df = lb.get_trades(strategy_name=strategy_name, limit=limit)
        return df.to_pandas() if not df.is_empty() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=_CACHE_TTL_SECONDS)
def load_health() -> dict:
    """Run the health check against obs.duckdb."""
    try:
        from signal_engine.obs.health import health_check

        return health_check(_DATA_STORE)
    except Exception as exc:
        return {"healthy": False, "issues": [str(exc)]}


# ---------------------------------------------------------------------------
# Helper: format numbers
# ---------------------------------------------------------------------------

def _pct(v: float) -> str:
    return f"{v * 100:+.2f}%"


def _sharpe_color(v: float) -> str:
    if v >= 1.5:
        return "🟢"
    if v >= 1.0:
        return "🟡"
    if v >= 0.5:
        return "🟠"
    return "🔴"


# ---------------------------------------------------------------------------
# Sidebar: controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("⚙️ Controls")
    st.caption(f"Data refreshes every {_CACHE_TTL_SECONDS // 60} min")

    if st.button("🔄 Force Refresh"):
        # Clear Streamlit's cache to trigger an immediate reload.
        st.cache_data.clear()
        st.rerun()

    st.divider()

    st.subheader("🎯 Universe")
    st.caption(f"Data store: `{_DATA_STORE}`")
    try:
        n_parquet = len(list(_DATA_STORE.glob("ohlcv/**/*.parquet")))
    except Exception:
        n_parquet = 0
    st.caption(f"OHLCV files: `{n_parquet}`")

    st.divider()

    st.subheader("🔗 Links")
    st.page_link("https://github.com/your-org/signal-engine", label="GitHub")
    st.markdown("[📄 Spec (PDF)](docs/signal-engine-spec.pdf)")


# ---------------------------------------------------------------------------
# Header: system health
# ---------------------------------------------------------------------------

health = load_health()
if health.get("healthy"):
    st.success("🟢 System Healthy")
else:
    issues = health.get("issues", [])
    st.error(f"🔴 Health Issues ({len(issues)}): " + ", ".join(issues))

# ---------------------------------------------------------------------------
# Section 1: Leaderboard
# ---------------------------------------------------------------------------

st.header("📋 Strategy Leaderboard")

rankings = load_rankings()
if rankings.empty:
    st.info("No strategy data yet. Run `run_paper` or `run_m1` first to populate obs.duckdb.")
else:
    # Colour-code status
    status_emoji = {
        "experimental": "🔬",
        "paper_forward": "📄",
        "live_signal": "🚀",
        "live": "🚀",
        "backtest_validated": "✅",
    }
    rankings["Status"] = rankings["Status"].map(
        lambda s: status_emoji.get(s, "❓")
    )

    # Sort controls
    col1, col2 = st.columns([3, 1])
    with col1:
        sort_col = st.selectbox(
            "Sort by", ["Sharpe", "Return", "MaxDD", "Hit Rate"], index=0
        )
        asc = st.checkbox("Ascending", value=False)
    with col2:
        strategy_filter = st.text_input("Filter strategy", "")

    if strategy_filter:
        rankings = rankings[
            rankings["Strategy"].str.contains(strategy_filter, case=False, na=False)
        ]

    rankings = rankings.sort_values(sort_col, ascending=asc)

    # Highlight Sharpe cells
    def _sharpe_style(v: float) -> str:
        if v >= 1.5:
            return "background-color: #003300; color: #00ff00"
        if v >= 1.0:
            return "background-color: #003300; color: #aaff00"
        if v >= 0.5:
            return "background-color: #332200; color: #ffaa00"
        return "background-color: #330000; color: #ff4444"

    # Format numeric columns for display
    display_df = rankings.copy()
    display_df["Return"] = display_df["Return"].apply(lambda x: _pct(x))
    display_df["Sharpe"] = display_df["Sharpe"].apply(lambda x: f"{x:.3f} {_sharpe_color(x)}")
    display_df["MaxDD"] = display_df["MaxDD"].apply(lambda x: _pct(x))
    display_df["Hit Rate"] = display_df["Hit Rate"].apply(lambda x: _pct(x))

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Showing {len(display_df)} strategies · "
        f"Sorted by {sort_col} {'↓' if not asc else '↑'}"
    )

# ---------------------------------------------------------------------------
# Section 2: Equity Panel
# ---------------------------------------------------------------------------

st.header("📈 Equity Curves")

curves = load_equity_curves()

if curves.empty:
    st.info("No equity curve data yet.")
else:
    # Ensure ts is datetime for plotting
    if not pd.api.types.is_datetime64_any_dtype(curves["ts"]):
        curves["ts"] = pd.to_datetime(curves["ts"], errors="coerce")

    # Normalise each strategy-instrument series to start at 1.0 for comparison.
    strategy_cols = [c for c in curves.columns if c != "ts"]
    norm_df = curves.copy()
    for col in strategy_cols:
        first = norm_df[col].iloc[0]
        if pd.notna(first) and first != 0:
            norm_df[col] = norm_df[col] / first
        else:
            norm_df[col] = 1.0  # fallback

    # Try to add the BTC buy-and-hold benchmark.
    benchmark_col = None
    try:
        import duckdb

        with duckdb.connect(str(_OBS_DB), read_only=True) as con:
            bench_rows = con.execute(
                """
                SELECT DISTINCT timestamp_utc, close
                FROM read_parquet(?)
                WHERE symbol = 'BTC/USDT'
                ORDER BY timestamp_utc
                """,
                [str(next(_DATA_STORE.glob("ohlcv/**/BTC-USDT/*.parquet"), ""))],
            ).fetchall()
        if bench_rows:
            bench_ts, bench_close = zip(*bench_rows, strict=True)
            bench_series = pd.Series(bench_close, name="BTC/USDT Buy-and-Hold") / bench_close[0]
            bench_df = pd.DataFrame({"ts": bench_ts, "BTC/USDT Buy-and-Hold": bench_series})
            bench_df["ts"] = pd.to_datetime(bench_df["ts"], errors="coerce")
            bench_df = bench_df.dropna(subset=["ts"])
            if not bench_df.empty:
                norm_df = norm_df.merge(bench_df, on="ts", how="left")
                benchmark_col = "BTC/USDT Buy-and-Hold"
    except Exception:
        pass  # benchmark is optional

    plot_cols = [c for c in norm_df.columns if c != "ts"]
    fig = px.line(
        norm_df,
        x="ts",
        y=plot_cols,
        title="Normalised Equity (starts at 1.0)",
        labels={"value": "Normalised Value", "ts": "Date", "variable": "Strategy"},
    )
    fig.update_layout(
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        height=450,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.1)")

    st.plotly_chart(fig, use_container_width=True)

    if benchmark_col:
        st.caption("📌 BTC/USDT Buy-and-Hold benchmark included for reference.")
    st.caption(f"Showing {len(plot_cols)} series")

    # Show raw equity table if few series
    if len(strategy_cols) <= 5:
        st.subheader("Raw Equity Values")
        st.dataframe(curves.set_index("ts"), use_container_width=True)

# ---------------------------------------------------------------------------
# Section 3: LLM Burn Monitor
# ---------------------------------------------------------------------------

st.header("🔥 LLM Spend Monitor")

spent, cap = load_llm_spend()
pct = min(spent / cap, 1.0) if cap > 0 else 0.0

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Spent Today", f"${spent:.4f}")
with col2:
    st.metric("Daily Cap", f"${cap:.2f}")
with col3:
    st.metric("Remaining", f"${max(0, cap - spent):.4f}")

if spent >= cap:
    st.error(
        f"⚠️ LLM budget exhausted: ${spent:.4f} / ${cap:.2f} used today. "
        "New LLM calls are suspended until tomorrow UTC."
    )
elif spent >= 0.8 * cap:
    st.warning(
        f"⚠️ LLM budget at {pct * 100:.1f}% "
        f"(${spent:.4f} / ${cap:.2f})."
    )
else:
    st.success(f"✅ LLM budget healthy: {pct * 100:.1f}% used.")

st.progress(pct, text=f"${spent:.4f} / ${cap:.2f} ({pct * 100:.1f}% used)")

# Spend history sparkline (from llm_spend sidecar)
try:
    import duckdb

    with duckdb.connect(str(_LLM_CACHE_DB), read_only=True) as con:
        spend_history = con.execute(
            """
            SELECT day, SUM(usd) AS daily_usd
            FROM llm_spend
            GROUP BY day
            ORDER BY day DESC
            LIMIT 14
            """,
        ).pl()
    if not spend_history.is_empty():
        st.subheader("14-Day Spend History")
        hist_df = spend_history.sort("day").to_pandas()
        fig2 = px.bar(
            hist_df,
            x="day",
            y="daily_usd",
            title="Daily LLM Spend (14-day window)",
            labels={"day": "Date (UTC)", "daily_usd": "USD"},
        )
        fig2.add_hline(
            y=float(cap),
            line_dash="dash",
            annotation_text=f"Daily cap ${cap:.2f}",
            line_color="red",
        )
        st.plotly_chart(fig2, use_container_width=True)
except Exception:
    pass

# ---------------------------------------------------------------------------
# Section 4: Strategy Drill-down
# --------------------------------------------------------------------------

st.header("🔍 Strategy Drill-down")

if not rankings.empty:
    strategy_options = rankings["Strategy"].unique().tolist()
    selected = st.selectbox(
        "Select strategy to inspect",
        options=strategy_options,
        index=0,
    )

    if selected:
        detail = load_strategy_detail(selected)

        if detail:
            metrics = detail.get("metrics", {})
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("Return", _pct(metrics.get("Return", 0)))
            with m_col2:
                v = metrics.get("Sharpe", 0)
                st.metric("Sharpe", f"{v:.3f} {_sharpe_color(v)}")
            with m_col3:
                st.metric("Max DD", _pct(metrics.get("MaxDD", 0)))
            with m_col4:
                st.metric("Hit Rate", _pct(metrics.get("Hit Rate", 0)))

            st.caption(f"Strategy: `{selected}`  ·  Instruments: {detail.get('instruments', [])}")
            st.caption(f"Latest run: `{detail.get('latest_run_id', 'n/a')}`")

            # Equity curve for this strategy
            curves_d = detail.get("curves", {})
            if curves_d:
                st.subheader("Equity Series")
                # FIX: curves["ts"] contains actual timestamps; using equity values as ts
                # (which was the bug) produced meaningless x-axis labels.
                ts_series = curves_d.get("ts")
                if ts_series is not None:
                    equity_df = pd.DataFrame({"ts": ts_series.to_list()})
                else:
                    equity_df = pd.DataFrame()
                for name, series in curves_d.items():
                    if name == "ts":
                        continue
                    equity_df[name] = series.to_list()
                if not equity_df.empty and "ts" in equity_df.columns:
                    # Normalise to 1.0
                    for col in [c for c in equity_df.columns if c != "ts"]:
                        first = equity_df[col].iloc[0]
                        if first and first != 0:
                            equity_df[col] = equity_df[col] / first
                    fig3 = px.line(
                        equity_df,
                        x="ts",
                        y=[c for c in equity_df.columns if c != "ts"],
                        title=f"Normalised Equity — {selected}",
                    )
                    fig3.update_layout(template="plotly_dark", height=350)
                    st.plotly_chart(fig3, use_container_width=True)

            # Trade log
            st.subheader("Recent Trade Log")
            trades = load_trades(strategy_name=selected, limit=30)
            if not trades.empty:
                st.dataframe(
                    trades.sort_values("ts", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No trade log entries found in oms.duckdb.")
        else:
            st.warning(f"No detail available for strategy `{selected}`.")
else:
    st.info("Run at least one strategy to enable drill-down.")

# ---------------------------------------------------------------------------
# Section 5: DuckDB file sizes (sanity check)
# ---------------------------------------------------------------------------

st.divider()
with st.expander("🗄️ DuckDB File Sizes (sanity check)"):
    cols_db = st.columns(4)
    dbs = {
        "obs.duckdb": _OBS_DB,
        "fits.duckdb": _FITS_DB,
        "llm_features.duckdb": _LLM_CACHE_DB,
        "oms.duckdb": _OMS_DB,
    }
    for i, (name, path) in enumerate(dbs.items()):
        with cols_db[i]:
            size_mb = path.stat().st_size / 1e6 if path.exists() else 0.0
            st.metric(name, f"{size_mb:.2f} MB")

st.divider()
st.caption(
    f"Signal Engine Incubator · "
    f"Built with Streamlit · Data refreshed every {_CACHE_TTL_SECONDS // 60} min · "
    f"UTC now: {datetime.datetime.now(datetime.UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}"
)
