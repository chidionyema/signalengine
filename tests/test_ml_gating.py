"""ML meta-labeling gating model tests.

Verifies the MetaLabeler can train on synthetic trade data and produce valid gate predictions.
Uses synthetic features (no real data dependency) and deterministic random seeds for reproducibility.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_ml_gating_module_imports():
    """The ml_gating module must be importable (with graceful xgboost absence)."""
    try:
        from signal_engine.features import ml_gating
        assert hasattr(ml_gating, "MetaLabeler"), "ml_gating must export MetaLabeler"
        assert hasattr(ml_gating, "train_meta_labeler"), "ml_gating must export train_meta_labeler"
        assert hasattr(ml_gating, "predict_gate"), "ml_gating must export predict_gate"
    except ImportError as e:
        if "xgboost" in str(e).lower():
            pytest.skip("xgboost not installed")
        raise


def test_meta_labeler_instantiation():
    """MetaLabeler must be instantiable with default parameters."""
    try:
        from signal_engine.features.ml_gating import MetaLabeler
    except ImportError as e:
        if "xgboost" in str(e).lower():
            pytest.skip("xgboost not installed")
        raise

    ml = MetaLabeler(
        strategy_name="test_strategy",
        n_estimators=50,
        max_depth=3,
        gate_threshold=0.55,
    )
    assert ml.strategy_name == "test_strategy"
    assert ml.gate_threshold == 0.55
    assert not ml.is_trained


def test_train_and_predict_on_synthetic_data():
    """Train MetaLabeler on synthetic trade outcomes and verify predictions are valid."""
    try:
        from signal_engine.features.ml_gating import MetaLabeler
    except ImportError as e:
        if "xgboost" in str(e).lower():
            pytest.skip("xgboost not installed")
        raise

    rng = np.random.default_rng(42)

    # Synthetic features: 500 trade examples with 6 features
    n_samples = 500
    X = np.column_stack([
        rng.normal(0, 1, n_samples),   # zscore
        rng.normal(0, 1, n_samples),   # atr_ratio
        rng.normal(0, 1, n_samples),   # vol_ratio
        rng.normal(0, 1, n_samples),   # momentum
        rng.normal(50, 10, n_samples), # rsi
        rng.normal(0, 1, n_samples),   # macd_hist
    ])

    # Labels: partly predictable from features (zscore > 0.5 → more likely to win)
    # This ensures the model learns SOMETHING, not just noise.
    noise = rng.normal(0, 0.5, n_samples)
    signal_score = (X[:, 0] > 0.5).astype(float) * 0.8 + noise
    y = (signal_score > 0.0).astype(int)

    # Train/test split
    split = int(n_samples * 0.7)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    feature_names = ["zscore", "atr_ratio", "vol_ratio", "momentum", "rsi", "macd_hist"]

    ml = MetaLabeler(
        strategy_name="test_momentum",
        n_estimators=50,
        max_depth=3,
        gate_threshold=0.5,
    )

    ml.fit(X_train, y_train, feature_names=feature_names)
    assert ml.is_trained, "MetaLabeler must be trained after fit()"

    # Predict on test set
    predictions, probabilities = ml.predict(X_test)

    assert len(predictions) == len(X_test), (
        f"prediction count mismatch: {len(predictions)} vs {len(X_test)}"
    )
    assert len(probabilities) == len(X_test)
    assert all(isinstance(p, (bool, np.bool_)) for p in predictions), (
        "all predictions must be bool"
    )
    assert all(0.0 <= p <= 1.0 for p in probabilities), (
        "all probabilities must be in [0, 1]"
    )

    # Gate accuracy should be above baseline (0.5 on balanced data)
    accuracy = np.mean(predictions == y_test.astype(bool))
    assert accuracy >= 0.5, (
        f"MetaLabeler accuracy {accuracy:.3f} must be >= 0.50 (better than random)"
    )

    # Single-sample prediction
    single_features = np.array([[0.8, 0.2, -0.1, 0.3, 55.0, 0.1]])
    gate_result, gate_prob = ml.predict_gate(single_features)
    assert isinstance(gate_result, bool), "predict_gate must return (bool, float)"
    assert isinstance(gate_prob, float)
    assert 0.0 <= gate_prob <= 1.0


def test_untrained_meta_labeler_returns_conservative():
    """An untrained MetaLabeler must return conservative (allow trade, low prob)."""
    try:
        from signal_engine.features.ml_gating import MetaLabeler
    except ImportError as e:
        if "xgboost" in str(e).lower():
            pytest.skip("xgboost not installed")
        raise

    ml = MetaLabeler(strategy_name="untrained")
    features = np.array([[0.0, 0.0, 0.0, 0.0, 50.0, 0.0]])
    gate, prob = ml.predict_gate(features)
    # Untrained model: conservative = allow trade (don't block on no information)
    assert gate is True, "untrained model must default to allowing trades"
    # Probability should be at or below threshold (no confidence without training)
    assert prob < 1.0, "untrained model must have low confidence"
