import numpy as np


def generate_cpcv_splits(n_samples: int, n_splits: int, purge_bars: int, embargo_bars: int):
    """
    Generates Purged and Embargoed Cross-Validation (CPCV) splits.
    Yields (train_indices, test_indices) tuples.
    """
    # Simplified CPCV for M1, just basic K-Fold with purging and embargo
    # In a full CPCV we'd generate combinatorial paths.
    # For now we implement PurgedKFold logic as the foundation.

    indices = np.arange(n_samples)
    split_size = n_samples // n_splits

    for i in range(n_splits):
        test_start = i * split_size
        test_end = (i + 1) * split_size if i < n_splits - 1 else n_samples

        test_indices = indices[test_start:test_end]

        # Purge: remove training data that overlaps with test
        # We need to remove `purge_bars` before test_start
        train_left_end = max(0, test_start - purge_bars)
        train_left = indices[:train_left_end]

        # Embargo: drop `embargo_bars` after test_end
        train_right_start = min(n_samples, test_end + embargo_bars)
        train_right = indices[train_right_start:]

        train_indices = np.concatenate([train_left, train_right])

        yield train_indices, test_indices
