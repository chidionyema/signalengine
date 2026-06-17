# ML Meta-Labeling Gating Model — Spec

## Problem
All 12 strategies emit raw weights based on deterministic rules (z-score thresholds,
ATR breakouts, MA crossovers). There's no mechanism to gate or filter signals based
on whether the market conditions are favorable for that strategy type. This means
trend-following strategies fire into mean-reverting markets, and vice versa.

## Solution: Meta-Labeling
Train a binary classifier (XGBoost) on each strategy's trade outcomes to predict
whether a signal will be profitable. Use it as a gate: only take the signal if the
model predicts success with confidence above a threshold.

### Architecture
1. **`signal_engine/features/ml_gating.py`** — New module with:
   - `MetaLabeler` class that trains/loads a per-strategy XGBoost model
   - `train_meta_labeler(strategy_name, features_df, labels)` — train on historical trades
   - `predict_gate(strategy_name, features_dict) -> (bool, float)` — predict whether to take signal
   - Features: z-score, ATR, vol_ratio, momentum, RSI, MACD histogram (all point-in-time)
   - Labels: 1 if next-bar return aligns with signal direction, 0 otherwise

2. **Walk-forward integration**: Within each walk-forward window:
   - Train set: collect trade outcomes, train meta-labeler
   - Test set: gate signals through the trained model
   - This is the standard meta-labeling approach (Lopez de Prado, 2018)

3. **Strategy gating**: Each strategy's `target_position()` optionally consults the
   meta-labeler before emitting a weight. If gate says "pass" → weight stays; if
   "block" → weight = 0.

### Files
- NEW: `signal_engine/features/ml_gating.py`
- NEW: `tests/test_ml_gating.py`
- MODIFY: `signal_engine/strategies/base.py` — add optional `gating_model` parameter (if allowed)

### Acceptance Criteria
1. `MetaLabeler` trains without errors on synthetic trade data
2. `predict_gate()` returns (bool, float) for valid features
3. Gate accuracy on held-out data > 0.5 (better than random)
4. Gating a strategy reduces max drawdown on test data (or at minimum doesn't worsen it)
5. Ruff clean, mypy clean
6. No network/LLM imports (pure ML, no R4 violation)
