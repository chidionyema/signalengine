from typing import Any

import numpy as np
import polars as pl

from signal_engine.costs.cost_model import CostModel
from signal_engine.strategies.base import Strategy
from signal_engine.validation.walkforward import prepare_returns, simulate_segment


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


_CPCV_CACHE: dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def cpcv_oos_returns(
    strategy: Strategy,
    data: pl.DataFrame,
    cost_model: CostModel,
    params: dict[str, Any],
    n_splits: int,
    purge_bars: int,
    embargo_bars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the strategy through purged & embargoed CV folds and stitch the OOS results.

    Optimized (Tier 4): Memoizes results based on (strategy, params, data_hash).
    """
    from signal_engine.research.fit_store import fit_data_hash

    # Simple in-memory cache for repeated evaluations
    symbol = data["symbol"][0] if not data.is_empty() else "unknown"
    h = fit_data_hash({symbol: data})
    key = (
        strategy.meta.name,
        frozenset(params.items()),
        h,
        n_splits,
        purge_bars,
        embargo_bars,
    )
    if key in _CPCV_CACHE:
        return _CPCV_CACHE[key]

    df = prepare_returns(data)
    n = len(df)

    all_rets: list[float] = []
    all_costs: list[float] = []
    all_market: list[float] = []

    for _train_idx, test_idx in generate_cpcv_splits(n, n_splits, purge_bars, embargo_bars):
        if len(test_idx) == 0:
            continue
        start, end = int(test_idx[0]), int(test_idx[-1]) + 1
        rets, costs, mkt = simulate_segment(df, strategy, cost_model, params, start, end)
        all_rets.extend(rets)
        all_costs.extend(costs)
        all_market.extend(mkt)

    result = (np.array(all_rets), np.array(all_costs), np.array(all_market))
    _CPCV_CACHE[key] = result
    return result
