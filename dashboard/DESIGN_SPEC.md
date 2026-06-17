# Signal Engine — Dashboard 100x Redesign Spec

## Objective

Transform the current Streamlit dashboard from an "80s spreadsheet terminal" into a
modern, dark-themed trading command center that rivals Bloomberg Terminal, TradingView,
and Binance Pro in visual quality — while staying entirely within Streamlit.

## Design System

### Theme: Dark Trading Terminal

| Token | Value |
|-------|-------|
| `--bg-primary` | `#0d1117` (GitHub dark bg) |
| `--bg-secondary` | `#161b22` (card bg) |
| `--bg-tertiary` | `#21262d` (hover/active) |
| `--border` | `#30363d` |
| `--text-primary` | `#e6edf3` |
| `--text-secondary` | `#8b949e` |
| `--text-muted` | `#484f58` |
| `--accent-green` | `#3fb950` (profit/long) |
| `--accent-red` | `#f85149` (loss/short) |
| `--accent-blue` | `#58a6ff` (info/links) |
| `--accent-yellow` | `#d2991d` (warnings) |
| `--accent-purple` | `#a371f7` (AI/worldview) |
| `--font-mono` | `'JetBrains Mono', 'Fira Code', 'Consolas', monospace` |
| `--font-sans` | `'Inter', -apple-system, system-ui, sans-serif` |
| `--radius` | `8px` |
| `--shadow` | `0 2px 8px rgba(0,0,0,0.3)` |

### Typography
- Headings: Inter, 600 weight
- Body: Inter, 400 weight
- Numbers/monetary: JetBrains Mono, tabular-nums
- Metric values: Large, bold, monospace

### Spacing
- Section gaps: 24px
- Card padding: 16px
- Grid gutters: 12px

## Required Sections (Tab Redesign)

### Tab 1: "🎯 Dashboard" (was "Cockpit PM") — THE hero tab
- **Equity Curve Chart** (Plotly) — full-width, dark themed, with session watermark
- **KPI Strip** — 5 metric cards: Equity, Daily P&L, Exposure %, Win Rate, Sharpe
- **Position Cards** — each open position as a visual card with:
  - Asset icon + symbol
  - Side (LONG green / SHORT red badge)
  - Entry price, current live price, P&L $ and %
  - Mini sparkline (Plotly) of recent price action
  - Position size bar (visual % of portfolio)
- **System Status Bar** — daemon status, feed freshness, next bar ETA, tracking ratio

### Tab 2: "🧠 Worldview" (AI insights)
- **Macro Regime Gauge** — large visual indicator of current regime (Risk-On/Off, etc.)
- **Sentiment Heatmap** — grid of symbols × themes with color intensity
- **Narrative Shift Timeline** — Plotly timeline of structural breaks with annotations
- **Confidence Distribution** — Plotly bar chart of confidence across symbols

### Tab 3: "📊 Strategies" (was "Strategy Attribution")
- **Leaderboard Table** — styled, sortable, with visual Sharpe/MaxDD indicators
- **Strategy Return Heatmap** — strategies × time buckets (Plotly heatmap)
- **Correlation Matrix** — Plotly heatmap of strategy return correlations
- **Drawdown Chart** — Plotly area chart of worst drawdown periods
- **Promotion Pipeline** — visual funnel showing candidate → live → production

### Tab 4: "📋 Trade Log" (was "Execution Health")
- **Trade History Table** — with buy/sell color coding, compact rows
- **Volume Timeline** — Plotly bar chart of daily notional traded
- **Fill Quality** — scatter plot of slippage (limit vs fill price)
- **Cost Analysis** — bar chart of fees/execution costs over time

### Tab 5: "⚙️ Control" (was "Control & Config")
- Keep the existing config forms but with better visual grouping
- Daemon control buttons (Start/Pause/Reset) more prominent
- Status indicator more visible

## Technical Requirements

1. **Custom CSS injection** via `st.markdown('<style>...')` at startup
2. **All Charts in Plotly** — dark themed, responsive, with professional color scales
3. **Card-based layout** — every logical unit is in a styled card container
4. **Keep all existing data loaders** — backward compatible, same DuckDB/Parquet reads
5. **Maintain fragment auto-refresh** — same refresh mechanism
6. **No new Python dependencies** — Plotly and Streamlit only (already in pyproject.toml)
7. **Run: `uv run streamlit run dashboard/app.py`** must work without errors
8. **Type annotations preserved**, ruff + mypy clean

## What NOT to change
- Data loaders (`live_prices`, `compute_positions`, `system_status`, `load_account_summary`, etc.) — keep their signatures
- Config form logic in Tab 5 — improve styling, don't break functionality
- The FastAPI app (`api/app.py`) — not in scope

## Visual Inspiration
- **Bloomberg Terminal**: Dark bg, amber/green accents, dense data, monospace numbers
- **TradingView**: Clean charts, dark theme, card-based layout, smooth animations
- **Binance Pro**: Real-time tickers, green/red P&L, compact position cards
- **Dune Analytics**: Clean data tables, professional color palette, clear hierarchy
