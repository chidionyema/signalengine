"""ML meta-labeling gating model — XGBoost binary classifier for strategy signal gating.

Trains a per-strategy model on historical trade outcomes to predict whether a signal
will be profitable. Uses only point-in-time features (no lookahead). Gates signals by
requiring model confidence above a threshold before allowing a trade.

Design (Lopez de Prado, 2018 — Advances in Financial ML, Ch. 3):
  - Meta-labeling: train a secondary model on primary model's trade outcomes
  - Labels: 1 = trade was profitable (return aligns with signal direction), 0 otherwise
  - Features: z-score, ATR ratio, vol ratio, momentum, RSI, MACD histogram
  - Output: (gate: bool, probability: float) — True = allow trade

Usage:
  from signal_engine.features.ml_gating import MetaLabeler
  ml = MetaLabeler(strategy_name="ts_momentum")
  ml.fit(X_train, y_train, feature_names=[...])
  allow, prob = ml.predict_gate(current_features)

No network/LLM imports — pure ML, deterministic with fixed random seed.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Default feature names used across all strategies
DEFAULT_FEATURE_NAMES = [
    "zscore",
    "atr_ratio",
    "vol_ratio",
    "momentum",
    "rsi",
    "macd_hist",
]


class MetaLabeler:
    """XGBoost binary classifier that gates strategy signals.

    Attributes:
        strategy_name: Which strategy this model gates.
        n_estimators: Number of boosting rounds.
        max_depth: Maximum tree depth.
        gate_threshold: Probability above which a trade is allowed.
        is_trained: Whether fit() has been called successfully.
    """

    def __init__(
        self,
        strategy_name: str,
        n_estimators: int = 50,
        max_depth: int = 3,
        gate_threshold: float = 0.55,
    ) -> None:
        self.strategy_name = strategy_name
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.gate_threshold = gate_threshold
        self._model: Any = None
        self._feature_names: list[str] = DEFAULT_FEATURE_NAMES

    @property
    def is_trained(self) -> bool:
        """True if the model has been fit successfully."""
        return self._model is not None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> None:
        """Train the XGBoost classifier on historical trade outcomes.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Binary labels (1 = profitable trade, 0 = unprofitable).
            feature_names: Names for each column in X (for logging/debugging).
        """
        import xgboost as xgb

        if feature_names is not None:
            self._feature_names = feature_names

        if len(X) < 10:
            logger.warning(
                "MetaLabeler %s: too few samples (%d) to train; keeping untrained",
                self.strategy_name, len(X),
            )
            return

        if len(set(y)) < 2:
            logger.warning(
                "MetaLabeler %s: all labels identical, cannot train classifier",
                self.strategy_name,
            )
            return

        self._model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            use_label_encoder=False,
            verbosity=0,
        )
        self._model.fit(X, y)
        logger.info(
            "MetaLabeler %s trained on %d samples with %d features",
            self.strategy_name, len(X), X.shape[1],
        )

    def predict(self, X: np.ndarray) -> tuple[list[bool], list[float]]:
        """Predict gate decisions and probabilities for a batch of feature vectors.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            (predictions, probabilities) where predictions are gate decisions
            (True = allow trade) and probabilities are the model's confidence.
        """
        if not self.is_trained:
            # Conservative: allow all trades when untrained
            n = len(X)
            return [True] * n, [0.5] * n

        proba = self._model.predict_proba(X)[:, 1]  # probability of class 1 (profitable)
        predictions = [bool(p >= self.gate_threshold) for p in proba]
        return predictions, [float(p) for p in proba]

    def predict_gate(self, features: np.ndarray) -> tuple[bool, float]:
        """Predict gate decision for a single feature vector.

        Args:
            features: 1D or 2D array of shape (n_features,) or (1, n_features).

        Returns:
            (gate_decision, probability) — True means allow the trade.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        preds, probs = self.predict(features)
        return preds[0], probs[0]


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

def train_meta_labeler(
    strategy_name: str,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    n_estimators: int = 50,
    max_depth: int = 3,
    gate_threshold: float = 0.55,
) -> MetaLabeler:
    """Train a MetaLabeler for a strategy and return the trained model.

    Args:
        strategy_name: Name of the strategy being gated.
        features: Feature matrix (n_samples, n_features).
        labels: Binary labels (1 = profitable, 0 = not).
        feature_names: Optional column names.
        n_estimators: XGBoost boosting rounds.
        max_depth: Max tree depth.
        gate_threshold: Probability threshold for gate.

    Returns:
        Trained MetaLabeler instance.
    """
    ml = MetaLabeler(
        strategy_name=strategy_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
        gate_threshold=gate_threshold,
    )
    ml.fit(features, labels, feature_names=feature_names)
    return ml


def predict_gate(
    strategy_name: str,
    features_dict: dict[str, float],
    *,
    model: MetaLabeler | None = None,
) -> tuple[bool, float]:
    """Convenience: predict gate decision from a feature dict.

    If no trained model is provided, defaults to allowing the trade (conservative).

    Args:
        strategy_name: Strategy name (for logging).
        features_dict: {feature_name: value} mapping.
        model: Pre-trained MetaLabeler (if None, returns (True, 0.5)).

    Returns:
        (gate_decision, probability).
    """
    if model is None or not model.is_trained:
        return True, 0.5

    # Extract features in the order the model expects
    feature_names = model._feature_names
    values = [features_dict.get(name, 0.0) for name in feature_names]
    return model.predict_gate(np.array([values]))
