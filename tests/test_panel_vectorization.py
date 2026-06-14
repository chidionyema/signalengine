"""Cross-sectional (panel) inference must be bit-identical to the per-symbol path.

The scale rework computes a scope's per-bar signal in ONE pass over a stacked multi-symbol panel
(:func:`signal_engine.scheduler.run_paper._scope_weights`) instead of looping ``features`` /
``target_position`` per symbol. That is only a legitimate optimisation if it returns EXACTLY the
weights the old per-symbol loop produced. These tests pin that invariant:

  1. the feature primitives, given a stacked panel, produce the same per-symbol columns as computing
     each symbol separately (the load-bearing ``.over("symbol")`` property); and
  2. ``_scope_weights`` equals a faithful re-implementation of the per-symbol combine loop.
"""

from __future__ import annotations

import datetime
import math

import polars as pl

from signal_engine.features.numeric import (
    calculate_ma_crossover,
    calculate_macd,
    calculate_rsi,
    calculate_vol_ratio,
    calculate_zscore,
)
from signal_engine.research.fit_store import FittedModel
from signal_engine.scheduler.run_basket import _sweep_params
from signal_engine.scheduler.run_paper import _scope_weights
from signal_engine.strategies import registry


def _frame(symbol: str, closes: list[float], base: datetime.datetime) -> pl.DataFrame:
    n = len(closes)
    ts = [base + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "symbol": [symbol] * n,
            "timestamp_utc": ts,
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [1_000_000.0] * n,
            "source": ["synthetic"] * n,
            "as_of": [t + datetime.timedelta(days=1) for t in ts],
        }
    )


def _series(seed: int, n: int) -> list[float]:
    """Deterministic, non-trivial price path (distinct per seed)."""
    p = 100.0 + seed * 7.0
    out = []
    for i in range(n):
        step = math.sin((i + seed) * 0.35) * 0.02 + (0.003 if (i + seed) % 4 else -0.006)
        p *= 1.0 + step
        out.append(round(p, 4))
    return out


def _symbols(n_syms: int, n_bars: int) -> dict[str, pl.DataFrame]:
    base = datetime.datetime(2021, 1, 1)
    return {
        f"S{i}/USDT": _frame(f"S{i}/USDT", _series(i, n_bars), base)
        for i in range(n_syms)
    }


# ---------------------------------------------------------------------------
# 1. Feature-primitive panel equivalence: stacked panel == per-symbol compute.
# ---------------------------------------------------------------------------
def test_feature_primitives_panel_equals_per_symbol() -> None:
    frames = _symbols(4, 60)
    as_of = datetime.datetime(2021, 12, 31)  # well past every bar

    calcs = [
        ("zscore_20d", lambda d: calculate_zscore(d, 20, as_of)),
        ("ma_cross_10_30", lambda d: calculate_ma_crossover(d, 10, 30, as_of)),
        ("rsi_14d", lambda d: calculate_rsi(d, 14, as_of)),
        ("vol_ratio_10_30", lambda d: calculate_vol_ratio(d, 10, 30, as_of)),
        ("macd_hist_12_26_9", lambda d: calculate_macd(d, 12, 26, 9, as_of)),
    ]

    panel = pl.concat(list(frames.values()))
    for col, calc in calcs:
        # Per-symbol reference.
        per_symbol: dict[str, list[float | None]] = {}
        for sym, df in frames.items():
            out = calc(df).sort("timestamp_utc")
            per_symbol[sym] = out[col].to_list()
        # One panel pass.
        panel_out = calc(panel).sort(["symbol", "timestamp_utc"])
        for sym in frames:
            got = panel_out.filter(pl.col("symbol") == sym)[col].to_list()
            ref = per_symbol[sym]
            assert len(got) == len(ref), f"{col}/{sym} length mismatch"
            for a, b in zip(got, ref, strict=True):
                if a is None or b is None:
                    assert a is None and b is None, f"{col}/{sym} null mismatch"
                else:
                    assert abs(a - b) < 1e-12, f"{col}/{sym} value mismatch: {a} vs {b}"


# ---------------------------------------------------------------------------
# 2. _scope_weights == faithful per-symbol combine loop.
# ---------------------------------------------------------------------------
def _reference_per_symbol(
    *,
    scope_frames: dict[str, pl.DataFrame],
    ts: datetime.datetime,
    models: list[FittedModel],
    train_bars: int,
    test_bars: int,
    max_leverage: float,
) -> dict[str, float]:
    """Re-implementation of the OLD per-symbol combine loop (pre-vectorization)."""
    out: dict[str, float] = {}
    for symbol, df in scope_frames.items():
        df_prior = df.filter(pl.col("timestamp_utc") < ts)
        if df_prior.height < train_bars + test_bars:
            continue
        as_of = df_prior["timestamp_utc"].max()
        net = 0.0
        for model in models:
            if model.weight == 0.0:
                continue
            strat = registry.get(model.strategy_name)
            feats = strat.features(df_prior, as_of=as_of)
            target = strat.target_position(feats, model.params)
            raw = max(-1.0, min(1.0, float(target.get(symbol, 0.0))))
            net += model.weight * raw
        out[symbol] = max(-max_leverage, min(max_leverage, net))
    return out


def test_scope_weights_equals_per_symbol_loop() -> None:
    registry.load_library()
    frames = _symbols(5, 80)
    ts = datetime.datetime(2021, 3, 1)  # mid-history, so prior windows are non-trivial
    as_of = datetime.datetime(2020, 1, 1)  # placeholder; FittedModel.as_of is not used here

    models = [
        FittedModel(
            strategy_name="mean_reversion",
            params={"window": 20, "entry_z": 1.0},
            weight=0.6,
            scope="crypto",
            as_of=as_of,
            data_hash="h",
        ),
        FittedModel(
            strategy_name="ma_trend",
            params={"fast": 10, "slow": 30},
            weight=0.4,
            scope="crypto",
            as_of=as_of,
            data_hash="h",
        ),
    ]

    common = dict(
        scope_frames=frames,
        ts=ts,
        models=models,
        train_bars=10,
        test_bars=5,
        max_leverage=2.0,
    )
    panel = _scope_weights(**common)  # type: ignore[arg-type]
    ref = _reference_per_symbol(**common)  # type: ignore[arg-type]

    assert set(panel) == set(ref) and panel, "scope coverage / non-empty mismatch"
    for sym in ref:
        assert abs(panel[sym] - ref[sym]) < 1e-12, f"{sym}: {panel[sym]} vs {ref[sym]}"


def test_every_strategy_panel_equals_per_symbol() -> None:
    """EVERY registered strategy must give the same per-symbol weights on a stacked panel as when
    called per symbol. This is the regression guard for un-partitioned window ops inside a strategy
    (the ``atr_channel`` ``shift(1)`` bleed): any strategy that does ``shift``/``rolling``/``ewm``
    without ``.over("symbol")`` will fail here the moment it sees a multi-symbol frame.
    """
    registry.load_library()
    frames = _symbols(4, 80)
    ts = datetime.datetime(2021, 4, 1)
    panel = pl.concat([df.filter(pl.col("timestamp_utc") < ts) for df in frames.values()])
    as_of_panel = panel["timestamp_utc"].max()

    failures: list[str] = []
    for strat in registry.instantiate_all(family=None):
        params = _sweep_params(strat.meta.param_ranges)[0]
        tgt_panel = strat.target_position(strat.features(panel, as_of=as_of_panel), params)
        for sym, df in frames.items():
            prior = df.filter(pl.col("timestamp_utc") < ts)
            tgt_ps = strat.target_position(
                strat.features(prior, as_of=prior["timestamp_utc"].max()), params
            )
            a = float(tgt_panel.get(sym, 0.0))
            b = float(tgt_ps.get(sym, 0.0))
            if abs(a - b) > 1e-12:
                failures.append(f"{strat.meta.name}/{sym}: panel={a} per_symbol={b}")
    assert not failures, "panel != per-symbol for: " + "; ".join(failures)


def test_scope_weights_excludes_short_history_symbols() -> None:
    registry.load_library()
    base = datetime.datetime(2021, 1, 1)
    long_sym = _frame("LONG/USDT", _series(1, 40), base)
    short_sym = _frame("SHORT/USDT", _series(2, 6), base)  # too few bars to fit
    frames = {"LONG/USDT": long_sym, "SHORT/USDT": short_sym}

    models = [
        FittedModel(
            strategy_name="mean_reversion",
            params={"window": 20, "entry_z": 1.0},
            weight=1.0,
            scope="crypto",
            as_of=base,
            data_hash="h",
        )
    ]
    weights = _scope_weights(
        scope_frames=frames,
        ts=datetime.datetime(2021, 6, 1),
        models=models,
        train_bars=10,
        test_bars=5,
        max_leverage=2.0,
    )
    assert "LONG/USDT" in weights
    assert "SHORT/USDT" not in weights
