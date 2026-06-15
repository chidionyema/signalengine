"""Pooled, parallel, content-addressed hyperparameter fitter (the scale lever).

`scheduler/run_basket.py` fits each strategy's hyperparameters *per asset*: it sweeps the param
grid independently for every symbol and keeps the best-per-symbol params. That does not scale and
overfits — N symbols x M params x K strategies walk-forwards, each picking different params, so the
"shared" edge is never identified.

This module fits each strategy's hyperparameters **once across the whole universe**. For every
(strategy, param-set) it runs walk-forward on each symbol, then scores the param-set by the
*cross-sectional mean OOS Sharpe* over symbols. The param-set with the best pooled score becomes
that strategy's single shared parameterisation. The strategies are then combined with the existing
correlation-aware combiner on their pooled OOS return series, yielding one weight per strategy.

Pooled-scoring choice: the score is the cross-sectional MEAN of per-symbol OOS Sharpe (symbols too
short to produce any OOS bar are skipped, not scored as 0 — a missing observation must not drag the
mean). This rewards params that generalise across the universe rather than params that happen to
fit one asset's history; it is the whole point of pooling.

Parallelism: (strategy, param-set) evaluations are independent and are fanned out over a
`ProcessPoolExecutor`. Worker functions are module-level and picklable; only the strategy NAME,
the param dict, the per-symbol frames and scalar config cross the process boundary. Each worker
re-imports the strategy library and re-instantiates the strategy from the registry — strategy
instances and closures are never pickled. A serial fallback (max_workers in {0, 1}) runs the same
worker inline so tests can avoid multiprocessing flakiness.

Determinism boundary (spec Part 7): plain code. Strategies come from the registry (deterministic),
walk-forward and the combine are deterministic, the cost model is deterministic. Net-of-cost only.
"""

from __future__ import annotations

import datetime
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import TYPE_CHECKING, Any

from signal_engine.portfolio.risk import correlation_combine
from signal_engine.research.fit_store import FittedModel, fit_data_hash
from signal_engine.scheduler.run_basket import _sweep_params
from signal_engine.strategies import registry
from signal_engine.validation.walkforward import walk_forward

if TYPE_CHECKING:
    import polars as pl

    from signal_engine.costs.cost_model import CostModel
    from signal_engine.research.fit_store import FitStore


def _evaluate_param_set(
    *,
    strategy_name: str,
    params: dict[str, Any],
    frames: dict[str, pl.DataFrame],
    cost_model: CostModel,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    store_path: Path | None = None,
    data_hash: str | None = None,
) -> tuple[str, dict[str, Any], float, dict[str, list[float]]]:
    """Score one (strategy, param-set) POOLED across the universe.

    Optimized (Tier 4): Checks FitStore for cached results before evaluating.
    Includes retry logic for DuckDB connection to handle multi-process contention.
    """
    import time

    import duckdb

    from signal_engine.research.fit_store import FitStore

    cached = None
    if store_path and data_hash:
        # Retry loop for DuckDB lock contention (Phase 4 hardening)
        for _ in range(5):
            try:
                store = FitStore(store_path)
                cached = store.get_wf_result(strategy_name, params, data_hash)
                break
            except (duckdb.IOException, duckdb.ConnectionException):
                time.sleep(0.1)

    if cached:
        return strategy_name, params, cached[0], cached[1]

    # In a fresh worker process the registry is empty until the library is imported.
    registry.load_library()
    strategy = registry.get(strategy_name)

    sharpes: list[float] = []
    oos_returns_by_symbol: dict[str, list[float]] = {}
    for symbol in sorted(frames):
        df = frames[symbol]
        wf = walk_forward(
            strategy=strategy,
            data=df,
            cost_model=cost_model,
            params=params,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
        )
        if len(wf.oos_returns) == 0:
            continue  # symbol too short — a missing observation, not a zero score
        sharpes.append(float(wf.oos_metrics.get("sharpe", 0.0)))
        oos_returns_by_symbol[symbol] = wf.oos_returns

    pooled_score = float(sum(sharpes) / len(sharpes)) if sharpes else -float("inf")

    if store_path and data_hash:
        for _ in range(5):
            try:
                store.save_wf_result(
                    strategy_name, params, data_hash, pooled_score, oos_returns_by_symbol
                )
                break
            except (duckdb.IOException, duckdb.ConnectionException):
                time.sleep(0.1)

    return strategy_name, params, pooled_score, oos_returns_by_symbol


# ---------------------------------------------------------------------------
# Parallel fan-out plumbing (scale hardening).
#
# The naive fan-out pickles the FULL `frames` dict into every one of the ~N_strategies x N_params
# tasks. On macOS ('spawn') that is both the dominant IPC cost and a frequent BrokenProcessPool
# trigger (a worker is killed mid-unpickle on large frames). Instead we ship the heavy, invariant
# context — frames + cost model + window sizes — exactly ONCE per worker via the pool `initializer`,
# stash it in a process-global, and submit only small (strategy_name, params) chunks. Each worker
# then processes a whole chunk locally, so the number of futures is O(max_workers), not O(tasks).
# ---------------------------------------------------------------------------
_WORKER_CTX: dict[str, Any] = {}


def _init_worker(
    frames: dict[str, pl.DataFrame],
    cost_model: CostModel,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    store_path: Path | None = None,
    data_hash: str | None = None,
) -> None:
    """Pool initializer: load the strategy library and cache the invariant fit context ONCE.

    Runs once per worker process at startup. `initargs` (frames + cost model + window sizes) are
    pickled a single time per worker, never per task, so large frames cross the process boundary
    O(max_workers) times instead of O(tasks) times.
    """
    registry.load_library()
    _WORKER_CTX["frames"] = frames
    _WORKER_CTX["cost_model"] = cost_model
    _WORKER_CTX["train_bars"] = train_bars
    _WORKER_CTX["test_bars"] = test_bars
    _WORKER_CTX["step_bars"] = step_bars
    _WORKER_CTX["store_path"] = store_path
    _WORKER_CTX["data_hash"] = data_hash


def _evaluate_chunk(
    chunk: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any], float, dict[str, list[float]]]]:
    """Evaluate a chunk of (strategy_name, params) tasks in a worker, using the cached context.

    Reads frames/cost-model/windows from ``_WORKER_CTX`` (populated by :func:`_init_worker`), so the
    only thing pickled per task is the tiny ``(name, params)`` pair and the small result tuples.
    """
    ctx = _WORKER_CTX
    return [
        _evaluate_param_set(
            strategy_name=name,
            params=params,
            frames=ctx["frames"],
            cost_model=ctx["cost_model"],
            train_bars=ctx["train_bars"],
            test_bars=ctx["test_bars"],
            step_bars=ctx["step_bars"],
            store_path=ctx.get("store_path"),
            data_hash=ctx.get("data_hash"),
        )
        for name, params in chunk
    ]


def _chunk(
    tasks: list[tuple[str, dict[str, Any]]], n_chunks: int
) -> list[list[tuple[str, dict[str, Any]]]]:
    """Split ``tasks`` into at most ``n_chunks`` contiguous, near-equal chunks (no empty chunks)."""
    n_chunks = max(1, min(n_chunks, len(tasks)))
    size, rem = divmod(len(tasks), n_chunks)
    chunks: list[list[tuple[str, dict[str, Any]]]] = []
    start = 0
    for i in range(n_chunks):
        end = start + size + (1 if i < rem else 0)
        chunks.append(tasks[start:end])
        start = end
    return chunks


def _pooled_series(oos_returns_by_symbol: dict[str, list[float]]) -> list[float]:
    """Concatenate per-symbol OOS return series (deterministic symbol order) into one pooled series.

    Concatenation (rather than cross-sectional averaging) keeps every OOS observation, giving the
    combiner the largest sample for vol/correlation estimation. Symbol order is sorted for
    determinism.
    """
    pooled: list[float] = []
    for symbol in sorted(oos_returns_by_symbol):
        pooled.extend(oos_returns_by_symbol[symbol])
    return pooled


def fit_pooled(
    *,
    frames: dict[str, pl.DataFrame],
    cost_model: CostModel,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    vol_target: float,
    max_leverage: float,
    as_of: datetime.datetime,
    scope: str = "pooled",
    store: FitStore | None = None,
    max_workers: int | None = None,
) -> list[FittedModel]:
    """Fit each strategy's shared hyperparameters ONCE across the whole universe.

    For every registered strategy, sweep its param grid; score each param-set by the
    cross-sectional mean OOS Sharpe over the universe; keep the best param-set as that strategy's
    shared parameterisation. Combine the strategies on their pooled OOS return series with the
    correlation-aware combiner, producing one weight per strategy. The result is a list of
    `FittedModel` (one per strategy that produced a fit), optionally persisted to `store`.

    Args:
        frames: symbol -> OHLCV frame (each with `timestamp_utc`, `close`, `symbol`, ...).
        cost_model: deterministic cost model used inside walk-forward.
        train_bars/test_bars/step_bars: walk-forward window sizing.
        vol_target: target annualised vol for the combined book.
        max_leverage: gross-leverage cap for the combine.
        as_of: stamped onto every emitted `FittedModel` (and the store batch).
        scope: fit scope key for the store (default "pooled").
        store: optional `FitStore`. If a fit with the inputs' content hash already exists, the
            stored batch is returned unchanged (content-addressed skip).
        max_workers: process-pool size for the (strategy, param) fan-out. 0 or 1 runs serially
            (no multiprocessing); None lets the executor pick a default.

    Returns the list of fitted models (empty if nothing produced an OOS series).
    """
    h = fit_data_hash(frames)
    if store is not None:
        # Content-addressed skip: identical inputs (same hash) reuse the stored batch regardless
        # of the current as_of, returning it BY HASH (not latest(scope), which ignores the hash
        # and could return a wrong newer batch — the latent lookahead).
        cached = store.get_by_hash(data_hash=h, scope=scope)
        if cached:
            return cached

    registry.load_library()

    # Build the full (strategy_name, params) task list across all strategies.
    tasks: list[tuple[str, dict[str, Any]]] = []
    for strat in registry.instantiate_all(family=None):
        for params in _sweep_params(strat.meta.param_ranges):
            tasks.append((strat.meta.name, params))

    if not tasks:
        return []

    def _run_serial() -> list[tuple[str, dict[str, Any], float, dict[str, list[float]]]]:
        # Identical computation, no process pool (tests + the fallback path use this).
        return [
            _evaluate_param_set(
                strategy_name=name,
                params=params,
                frames=frames,
                cost_model=cost_model,
                train_bars=train_bars,
                test_bars=test_bars,
                step_bars=step_bars,
                store_path=store._db if store else None,
                data_hash=h,
            )
            for name, params in tasks
        ]

    results: list[tuple[str, dict[str, Any], float, dict[str, list[float]]]]
    if max_workers in (0, 1):
        results = _run_serial()
    else:
        # Process-pool fan-out. macOS uses 'spawn'; on large frames a worker can be killed
        # (OOM / native-library state after spawn) -> BrokenProcessPool. A fit must never crash
        # the caller, so fall back to a serial run on any pool failure.
        #
        # Heavy invariant context (frames + cost model + windows) is shipped ONCE per worker via the
        # initializer, and tasks are chunked so there are O(max_workers) futures each carrying only
        # small (name, params) pairs — the two changes that make the pool robust at real scale.
        n_workers = max_workers if max_workers is not None else (os.cpu_count() or 1)
        chunks = _chunk(tasks, n_workers)
        try:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,  # type: ignore[arg-type]  # mypy can't verify init fn against initargs
                initargs=(
                    frames,
                    cost_model,
                    train_bars,
                    test_bars,
                    step_bars,
                    str(store._db) if store else None,
                    h,
                ),  # type: ignore[arg-type]
            ) as pool:
                futures = [pool.submit(_evaluate_chunk, chunk) for chunk in chunks]
                results = [r for f in futures for r in f.result()]
        except (BrokenProcessPool, OSError):
            results = _run_serial()

    # Reduce: per strategy keep the best-scoring param-set and its pooled OOS series.
    best_by_strategy: dict[str, tuple[float, dict[str, Any], dict[str, list[float]]]] = {}
    for strategy_name, params, score, oos_by_symbol in results:
        if not oos_by_symbol:
            continue  # no symbol produced an OOS bar for this param-set
        prev = best_by_strategy.get(strategy_name)
        if prev is None or score > prev[0]:
            best_by_strategy[strategy_name] = (score, params, oos_by_symbol)

    if not best_by_strategy:
        return []

    # Pooled OOS series per strategy; align to a common length for the combiner (which requires
    # equal-length series). Truncate each to the shortest pooled series across the kept strategies.
    pooled_series: dict[str, list[float]] = {
        name: _pooled_series(oos_by_symbol)
        for name, (_, _, oos_by_symbol) in best_by_strategy.items()
    }
    pooled_series = {name: s for name, s in pooled_series.items() if len(s) >= 2}

    weights: dict[str, float] = {}
    if len(pooled_series) >= 1:
        min_len = min(len(s) for s in pooled_series.values())
        if min_len >= 2:
            aligned = {name: s[:min_len] for name, s in pooled_series.items()}
            weights = correlation_combine(
                aligned,
                target_vol=vol_target,
                max_leverage=max_leverage,
                dup_threshold=0.95,
            ).weights

    models = [
        FittedModel(
            strategy_name=name,
            params=params,
            weight=float(weights.get(name, 0.0)),
            scope=scope,
            as_of=as_of,
            data_hash=h,
        )
        for name, (_, params, _) in sorted(best_by_strategy.items())
    ]

    if store is not None:
        store.save(models)

    return models
