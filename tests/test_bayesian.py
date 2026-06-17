"""Bayesian prior store tests — online mean update, variance shrinkage, persistence.

Validates the Bayesian update math and DuckDB persistence. Uses synthetic data.

Proof IDs:
  T-BAYES-UPDATE   Bayesian update converges to true mean with increasing observations
  T-BAYES-SHRINK   Variance (uncertainty) decreases monotonically with more evidence
  T-BAYES-PERSIST  get_prior returns persisted values after update_prior
  T-BAYES-DEFAULT  Untrained prior returns (0.0, 1.0) — neutral with high uncertainty
  T-BAYES-EDGE     Single update with extreme value doesn't crash
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.slow
def test_bayesian_update_converges_to_mean():  # T-BAYES-UPDATE
    """After many updates, the prior mean converges to the true mean of observations."""
    from signal_engine.obs.bayesian import get_prior, update_prior

    strategy = "test_convergence"
    regime = "NEUTRAL"
    true_mean = 0.02  # 2% expected return

    rng = np.random.default_rng(42)
    n_updates = 200
    for _ in range(n_updates):
        obs = true_mean + rng.normal(0, 0.05)  # noisy observations around true mean
        update_prior(strategy, regime, obs)

    mu, var = get_prior(strategy, regime)

    # After 200 updates, mean should be close to true_mean (within 2 std err)
    std_err = 0.05 / np.sqrt(n_updates)  # ~0.0035
    assert abs(mu - true_mean) < 3 * std_err, (
        f"Prior mean {mu:.4f} not converged to true mean {true_mean:.4f} "
        f"after {n_updates} updates (3σ threshold: {3*std_err:.4f})"
    )

    # Variance should be LOW after many observations (high confidence)
    assert var < 0.01, (
        f"Prior variance {var:.4f} should be low after {n_updates} updates"
    )


def test_bayesian_variance_shrinks_monotonically():  # T-BAYES-SHRINK
    """Variance must decrease (or stay flat) with each new observation."""
    from signal_engine.obs.bayesian import get_prior, update_prior

    strategy = "test_shrinkage"
    regime = "RISK_ON"

    prev_var = 1.0  # default prior variance
    for i in range(1, 51):
        update_prior(strategy, regime, 0.01 * (i % 3 - 1))  # varied returns
        _, curr_var = get_prior(strategy, regime)
        assert curr_var <= prev_var + 1e-9, (
            f"Variance increased from {prev_var:.4f} to {curr_var:.4f} "
            f"at observation {i}. Should only decrease with more evidence."
        )
        prev_var = curr_var


def test_bayesian_get_prior_default():  # T-BAYES-DEFAULT
    """Untrained strategy/regime returns (0.0, 1.0) — neutral, high uncertainty."""
    from signal_engine.obs.bayesian import get_prior

    mu, var = get_prior("nonexistent_strategy_xyz", "NEUTRAL")

    assert mu == 0.0, f"Default prior mean should be 0.0, got {mu}"
    assert var == 1.0, f"Default prior variance should be 1.0, got {var}"
    assert isinstance(mu, float) and isinstance(var, float)


def test_bayesian_persists_across_reads():  # T-BAYES-PERSIST
    """After update_prior, get_prior returns the updated values."""
    from signal_engine.obs.bayesian import get_prior, update_prior

    strategy = "test_persist"
    regime = "RISK_OFF"

    update_prior(strategy, regime, 0.05)
    mu1, var1 = get_prior(strategy, regime)

    assert mu1 != 0.0, "Mean should have changed from default after update"
    assert var1 < 1.0, "Variance should have shrunk from default after update"

    # Second read returns same values
    mu2, var2 = get_prior(strategy, regime)
    assert mu1 == mu2, f"Mean changed between reads: {mu1} vs {mu2}"
    assert var1 == var2, f"Variance changed between reads: {var1} vs {var2}"


def test_bayesian_single_extreme_update():  # T-BAYES-EDGE
    """A single extreme observation must not crash or produce NaN."""
    from signal_engine.obs.bayesian import get_prior, update_prior

    strategy = "test_extreme"
    regime = "NEUTRAL"

    # Very large return (e.g., +500%)
    update_prior(strategy, regime, 5.0)
    mu, var = get_prior(strategy, regime)

    assert not np.isnan(mu), "Mean must not be NaN"
    assert not np.isnan(var), "Variance must not be NaN"
    assert np.isfinite(mu), "Mean must be finite"
    assert np.isfinite(var), "Variance must be finite"

    # Mean updates to the single observation (online mean of 1 value = the value)
    # Initial: mu=0, n=0. After 1 observation: mu = (0*0 + 5.0) / 1 = 5.0
    assert abs(mu - 5.0) < 0.01, f"Single observation mean should be ~5.0, got {mu}"
