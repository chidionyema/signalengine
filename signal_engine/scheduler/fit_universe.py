"""Offline batch fitter — the FIT half of the fit/infer split (scale rework).

Run periodically (e.g. nightly), NOT in the trading hot path. For each asset-class *scope* it pools
the scope's symbols and fits each strategy's shared hyperparameters ONCE
(``research.fitter.fit_pooled``), persisting the result to a content-addressed ``FitStore``. The
live ``run_paper`` loop then just LOADS the latest fit per scope (``FitStore.latest``) and runs
cheap inference — no walk-forward in the hot path.

Why this scales to hundreds of instruments across many asset classes:
  * Pooled per scope: N per-asset fits collapse to ~one fit per class × strategy, and shared
    hyperparameters are the multiple-testing defence (you are not selecting N independent param
    sets, so the deflation burden does not blow up with the universe size).
  * Parallel fan-out: the (strategy, param) grid is evaluated across processes.
  * Content-addressed: a scope whose data has not changed since its last fit is skipped for free
    (``FitStore.has_fit``), so re-running the batch only pays for what actually moved.

No-lookahead: each scope is fit on data with ``as_of <= as_of`` and the fit is stamped with that
``as_of``; the live loop only applies a fit at bars strictly after its ``as_of``.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, cast

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.data.store import read_ohlcv_many
from signal_engine.obs.logging import configure_logging, get_logger
from signal_engine.research.fit_store import FitStore, FittedModel

# fit_pooled is heavy (~6s import); deferred to first use inside fit_universe().
from signal_engine.scheduler.run_basket import _universe


def _scopes(universe: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Group universe symbols by asset-class scope (the pooled-fit grouping key)."""
    out: dict[str, list[str]] = {}
    for symbol, asset_class in universe:
        out.setdefault(asset_class, []).append(symbol)
    return out


def fit_universe(
    *,
    as_of: datetime.datetime | None = None,
    store_path: Path | None = None,
    max_workers: int | None = None,
) -> dict[str, list[FittedModel]]:
    """Fit every asset-class scope and persist the artifacts. Returns ``{scope: models}``.

    Args:
        as_of: point-in-time cutoff; only bars with ``as_of <= as_of`` are used and the fit is
            stamped with this timestamp. ``None`` uses each scope's latest available bar.
        store_path: FitStore location; defaults to ``<data.path>/fits.duckdb`` (what ``run_paper``
            reads).
        max_workers: process-pool size for the (strategy, param) fan-out. ``None`` lets the
            executor pick a default; 0 or 1 runs serially.
    """
    settings = get_settings()
    configure_logging()
    logger = get_logger("fit_universe")

    store_path = store_path or Path(settings.data.path) / "fits.duckdb"
    store = FitStore(store_path)
    cost_model = CostModel(settings.costs)

    train_bars = settings.validation.train_bars
    test_bars = settings.validation.test_bars
    step_bars = settings.validation.step_bars
    vol_target = settings.risk.vol_target
    max_leverage = settings.risk.caps.leverage

    scopes = _scopes(_universe())
    out: dict[str, list[FittedModel]] = {}

    for scope, symbols in scopes.items():
        raw = read_ohlcv_many(symbols, as_of=as_of)
        frames = {s: df.sort("timestamp_utc") for s, df in raw.items() if not df.is_empty()}
        frames = {s: f for s, f in frames.items() if f.height >= train_bars + test_bars}
        if not frames:
            logger.info("Scope has no fittable data; skipping", scope=scope)
            continue

        maxima = [cast(datetime.datetime, f["timestamp_utc"].max()) for f in frames.values()]
        stamp = as_of or max(maxima)
        from signal_engine.research.fitter import fit_pooled  # deferred: ~6s import
        models = fit_pooled(
            frames=frames,
            cost_model=cost_model,
            train_bars=train_bars,
            test_bars=test_bars,
            step_bars=step_bars,
            vol_target=vol_target,
            max_leverage=max_leverage,
            as_of=stamp,
            scope=scope,
            store=store,
            max_workers=max_workers,
        )
        out[scope] = models
        logger.info(
            "Fitted scope",
            scope=scope,
            n_symbols=len(frames),
            n_models=len(models),
            as_of=stamp.isoformat(),
        )

    return out


def main() -> None:
    result = fit_universe()
    print("\n--- FIT UNIVERSE SUMMARY ---")
    for scope, models in result.items():
        active = [m for m in models if m.weight != 0.0]
        print(f"{scope:<16s} {len(models)} strategies fit, {len(active)} with non-zero weight")
        for m in models:
            params: dict[str, Any] = m.params
            print(f"    {m.strategy_name:<24s} weight={m.weight:+.4f} params={params}")


if __name__ == "__main__":
    main()
