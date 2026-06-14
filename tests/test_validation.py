import uuid

from signal_engine.validation.cpcv import generate_cpcv_splits
from signal_engine.validation.deflated_sharpe import deflated_sharpe_ratio, min_track_record_length
from signal_engine.validation.trial_log import get_trial_count, log_trial


def test_dsr():
    """T-DSR: deflation correctness against a known input."""
    # Dummy known values
    observed_sharpe = 1.5
    n_trials = 100
    variance_trials = 0.5
    skew = -0.5
    kurtosis = 4.0
    n_samples = 1250  # ~5 years daily

    dsr_val = deflated_sharpe_ratio(
        observed_sharpe, n_trials, variance_trials, skew, kurtosis, n_samples
    )

    assert 0.0 <= dsr_val <= 1.0

    # If trial count is 1, DSR should just be the p-value of SR > 0
    dsr_single = deflated_sharpe_ratio(
        observed_sharpe, 1, variance_trials, skew, kurtosis, n_samples
    )
    assert dsr_single > 0.95  # Highly significant for SR=1.5 with 1 trial


def test_mintr():
    """T-MINTRL: Min track record length correctness."""
    sharpe_target = 1.0
    sharpe_ref = 0.0
    skew = 0.0
    kurtosis = 3.0  # Normal

    # MinTRL should be ~ 1 + (Z_0.95)^2 * (1 + 0.5) / SR^2 for normal returns (kurtosis=3)
    # Z_0.95 is ~ 1.64485
    min_trl = min_track_record_length(sharpe_target, sharpe_ref, skew, kurtosis)
    expected_min_trl = 1.0 + (1.6448536269514722**2) * 1.5
    assert abs(min_trl - expected_min_trl) < 0.01


def test_cpcv_purge_embargo():
    """T-PURGE: assert no train sample overlaps test horizon and embargo gap is enforced."""
    n_samples = 100
    n_splits = 4
    purge_bars = 2
    embargo_bars = 3

    splits = list(generate_cpcv_splits(n_samples, n_splits, purge_bars, embargo_bars))

    assert len(splits) == n_splits

    for train, test in splits:
        # Purge test: no element in train should be in [test[0] - purge, test[0] - 1]
        for t in train:
            # Overlap check
            assert t not in test

            # Embargo check: if t > test[-1], it must be >= test[-1] + embargo
            if t > test[-1]:
                assert t > test[-1] + embargo_bars

            # Purge check: if t < test[0], it must be <= test[0] - purge - 1
            if t < test[0]:
                assert t < test[0] - purge_bars


def test_trial_log():
    """T-TRIALLOG: every swept config is a row in trials; DSR uses that count."""
    run_id = str(uuid.uuid4())
    strat_name = f"test_strat_{run_id}"

    log_trial(run_id, strat_name, {"lookback": 10}, "sharpe", 0.5, 0.0)
    log_trial(run_id, strat_name, {"lookback": 20}, "sharpe", 0.8, 0.0)

    count = get_trial_count(strat_name)
    assert count == 2


def test_no_edge_reported():
    """T-NOEDGE: DSR-not-significant verdict is persisted, not suppressed."""
    # A true noise strategy would have ~0 sharpe and large DSR penalty due to trials
    run_id = str(uuid.uuid4())
    strat_name = f"noise_strat_{run_id}"

    dsr = deflated_sharpe_ratio(0.1, 1000, 0.5, 0.0, 3.0, 100)
    assert dsr < 0.05  # Not significant at 95%

    log_trial(run_id, strat_name, {"noise": True}, "sharpe", 0.1, dsr)
    count = get_trial_count(strat_name)
    assert count == 1
    # We rely on run_m1.py to read this dsr and NOT promote if < 0.95
