import numpy as np

from signal_engine.portfolio.risk import correlation_combine
from signal_engine.validation.deflated_sharpe import deflated_sharpe_ratio


def test_hrp_collinearity_handling():
    """
    Verification Proof: HRP Cluster De-duplication.
    
    Scenario: We have 3 strategies. 
    A and B are 99% correlated (redundant).
    C is 0% correlated to A/B (independent).
    
    A standard 1/vol allocator would give A, B, and C equal weight (1/3 each), 
    leading to a 66% bet on the A/B cluster.
    
    HRP should recognize that A and B are the same 'bet' and allocate 
    approximately 25%/25%/50% (splitting one group's share between A and B).
    """
    # 1000 days of returns
    n_obs = 1000
    rng = np.random.default_rng(42)
    
    # C is independent noise
    c_rets = rng.normal(0, 1, n_obs)
    
    # A is base noise
    a_rets = rng.normal(0, 1, n_obs)
    # B is A + tiny noise (99% correlation)
    b_rets = a_rets + rng.normal(0, 0.01, n_obs)
    
    returns = {
        "strat_A": a_rets.tolist(),
        "strat_B": b_rets.tolist(),
        "strat_C": c_rets.tolist()
    }
    
    # Run HRP combine
    result = correlation_combine(returns, target_vol=0.1, max_leverage=1.0)
    w = result.weights
    
    print(f"\n[HRP PROOF] Weights: A={w['strat_A']:.2f}, B={w['strat_B']:.2f}, C={w['strat_C']:.2f}")
    
    # Verification: C should have significantly more weight than either A or B individually
    assert w['strat_C'] > w['strat_A']
    assert w['strat_C'] > w['strat_B']
    # The sum of A+B should be roughly equal to C
    assert abs((w['strat_A'] + w['strat_B']) - w['strat_C']) < 0.1
    print("[OK] HRP successfully identified the A/B cluster and de-duplicated risk.")

def test_dsr_trial_penalty_proof():
    """
    Verification Proof: DSR Multiple-Testing Penalty.
    
    Scenario: A strategy has a raw Sharpe of 2.0.
    - If we found it in 1 trial, DSR should be high (~1.0 probability).
    - If we found it after 1000 trials, DSR should be low (punished for data dredging).
    """
    raw_sharpe = 2.0
    variance_trials = 0.5
    skew = 0.0
    kurtosis = 3.0
    n_samples = 252 # 1 year
    
    # Case 1: 1 Trial
    dsr_1 = deflated_sharpe_ratio(raw_sharpe, 1, variance_trials, skew, kurtosis, n_samples)
    
    # Case 2: 1000 Trials
    dsr_1000 = deflated_sharpe_ratio(raw_sharpe, 1000, variance_trials, skew, kurtosis, n_samples)
    
    print(f"\n[DSR PROOF] Raw Sharpe: {raw_sharpe}")
    print(f"DSR (1 Trial):    {dsr_1:.4f}")
    print(f"DSR (1000 Trials): {dsr_1000:.4f}")
    
    assert dsr_1 > 0.99
    assert dsr_1000 < 0.50 # Should be decimated by trial count
    print("[OK] DSR correctly identified that a 2.0 Sharpe is meaningless after 1,000 trials.")
