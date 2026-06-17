# Decision Transparency — Spec

## Problem
The dashboard shows portfolio outcomes (equity curve, P&L, positions) but not WHY decisions were made. Users can't see:
- Which strategies contributed to each position and how much (weight waterfall)
- What the current macro regime is and how it's affecting sizing
- What raw feature values drove the signals (z-score, ATR, MACD histogram, etc.)
- Recent narrative shifts that may explain position changes

## Solution
Add a "Signal Intelligence" dashboard tab that computes and displays:
1. **Strategy weight waterfall** — per-symbol, per-strategy target weights computed from current data
2. **Regime context card** — current RISK_ON/OFF/NEUTRAL, theme, confidence, narrative shift status
3. **Feature dashboard** — raw feature values for each strategy at current prices
4. **Narrative shift alerts** — recent shifts from the narrative_audit table

And a new module `signal_engine/features/decision_trace.py` that provides:
- `compute_strategy_waterfall(symbol, as_of) -> dict[str, dict]` — runs all strategies, returns per-strategy weight + regime-adjusted weight + feature values
- `compute_feature_dashboard(symbol, as_of) -> dict[str, dict]` — returns current feature values
- `get_regime_context(symbol) -> dict` — returns worldview state for display

## Files
- NEW: `signal_engine/features/decision_trace.py` — computation functions
- NEW: `tests/test_decision_trace.py` — tests
- MODIFY: `dashboard/app.py` — new "Signal Intelligence" tab

## Acceptance Criteria
1. `compute_strategy_waterfall()` returns valid weights in [-1, 1] for every registered strategy
2. `compute_feature_dashboard()` returns z-score, ATR, MACD, RSI values for current bar
3. `get_regime_context()` returns worldview state or graceful defaults
4. Dashboard shows all four components without errors
5. Ruff clean, mypy clean
