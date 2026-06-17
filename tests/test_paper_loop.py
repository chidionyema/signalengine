"""End-to-end tests for the paper-trading loop and PaperVenue mark-to-market (M7/C9/C10).

Covers:
  1. ``run_paper`` produces a persistent book over synthetic bars: the equity curve has one
     entry per replayed bar (plus the seed), the documented result keys are all present, and
     ``n_filled`` is non-negative.
  2. ``PaperVenue.mark_to_market`` reprices a held long: marking UP lifts equity, marking DOWN
     drops it, and ``drawdown()`` reflects the peak-to-trough move.
  3. The drawdown KILL-SWITCH fires inside ``run_paper`` when a held position is hit by a price
     crash that exceeds ``caps.portfolio_dd_killswitch`` — ``kill_switch_tripped`` is True with a
     drawdown reason.
  4. SHORT mark-to-market: a short gains as price falls and loses as price rises.

Deterministic, no network: a tiny synthetic OHLCV frame is written to the project's data store,
and strategy-driven sizing in ``run_paper`` is replaced by a forced weight where a held position
is required (the loop's plumbing, not the strategy search, is under test).
"""

from __future__ import annotations

import datetime
from typing import cast

import polars as pl
import pytest

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.execution.paper import PaperVenue
from signal_engine.scheduler import run_paper as run_paper_mod
from signal_engine.scheduler.run_paper import run_paper
from signal_engine.strategies import registry


def _ohlcv(symbol: str, closes: list[float], base: datetime.datetime) -> pl.DataFrame:
    """Build a minimal valid OHLCV frame from an explicit list of closes (one bar per day)."""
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


def _populate_store(symbol: str, df: pl.DataFrame, asset_class: str = "crypto") -> None:
    from signal_engine.data.store import write_ohlcv

    write_ohlcv(df, symbol, asset_class)


@pytest.fixture(autouse=True)
def _library_loaded() -> None:
    registry.load_library()


@pytest.fixture
def restore_settings():  # noqa: ANN201 - pytest fixture
    """Save/restore the mutable settings the loop reads so tests don't leak into each other."""
    s = get_settings()
    saved = (
        list(s.universe.instruments),
        list(s.universe.equities),
        s.validation.train_bars,
        s.validation.test_bars,
        s.validation.step_bars,
    )
    yield
    (
        s.universe.instruments,
        s.universe.equities,
        s.validation.train_bars,
        s.validation.test_bars,
        s.validation.step_bars,
    ) = (saved[0], saved[1], saved[2], saved[3], saved[4])


_RESULT_KEYS = {
    "final_equity",
    "total_return",
    "max_drawdown",
    "n_filled",
    "n_rejected",
    "n_bars",
    "kill_switch_tripped",
    "kill_switch_reason",
    "equity_curve",
}


def _shrink_validation(s) -> None:  # noqa: ANN001 - settings object
    """Use tiny walk-forward windows so the strategy search is fast on small synthetic data."""
    s.validation.train_bars = 5
    s.validation.test_bars = 3
    s.validation.step_bars = 3


# ---------------------------------------------------------------------------
# 1. run_paper produces a persistent book with the full documented result shape.
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_run_paper_persistent_book(restore_settings) -> None:
    s = get_settings()
    s.universe.instruments = ["BTC/USDT"]
    s.universe.equities = []
    _shrink_validation(s)

    base = datetime.datetime(2021, 1, 1)
    closes = [100.0 + i for i in range(30)]
    _populate_store("BTC/USDT", _ohlcv("BTC/USDT", closes, base))

    result = run_paper(initial_cash=10_000.0)

    # All documented keys present.
    assert _RESULT_KEYS.issubset(result.keys())

    # One bar per stored timestamp (single symbol => n_bars == len(closes)).
    assert result["n_bars"] == len(closes)

    # Equity curve is persistent: the seed entry plus one mark per replayed bar.
    curve = result["equity_curve"]
    assert isinstance(curve, list)
    assert len(curve) == result["n_bars"] + 1
    assert curve[0] == pytest.approx(10_000.0)

    # Fill/reject counts are sane and non-negative.
    assert result["n_filled"] >= 0
    assert result["n_rejected"] >= 0
    assert isinstance(result["kill_switch_tripped"], bool)


# ---------------------------------------------------------------------------
# 2. PaperVenue.mark_to_market repricing of a LONG and drawdown().
# ---------------------------------------------------------------------------
def test_paper_venue_long_mark_to_market() -> None:
    venue = PaperVenue(CostModel(get_settings().costs), initial_cash=10_000.0)

    # Open a long of 1,000 notional at price 100 (=> 10 units).
    venue.place_order("o1", "BTC/USDT", "buy", 1_000.0)
    venue.process_fills("BTC/USDT", price=100.0, volatility=1e-4)

    eq_after_fill = venue.account()["equity"]

    # Mark UP: 10 units * (110 - 100) = +100 of unrealised gain.
    venue.mark_to_market({"BTC/USDT": 110.0})
    eq_up = venue.account()["equity"]
    assert eq_up > eq_after_fill
    assert eq_up == pytest.approx(eq_after_fill + 100.0, abs=1e-6)
    # No drawdown when we are at a fresh high.
    assert venue.drawdown() == pytest.approx(0.0)

    peak = venue.peak_equity

    # Mark DOWN below the original fill: equity falls and drawdown reflects peak-to-trough.
    venue.mark_to_market({"BTC/USDT": 90.0})
    eq_down = venue.account()["equity"]
    assert eq_down < eq_up
    # 10 units * (90 - 100) = -100 vs the post-fill equity.
    assert eq_down == pytest.approx(eq_after_fill - 100.0, abs=1e-6)
    assert venue.drawdown() == pytest.approx((peak - eq_down) / peak, abs=1e-9)
    assert venue.drawdown() > 0.0


# ---------------------------------------------------------------------------
# 3. Drawdown kill-switch fires inside run_paper on a price crash.
# ---------------------------------------------------------------------------
def test_run_paper_drawdown_killswitch_trips(restore_settings, monkeypatch) -> None:
    s = get_settings()
    caps = s.risk.caps

    # The pre-trade gate caps any single symbol at ``per_instrument`` of equity, so one long can
    # only lose ~that fraction in a crash — not enough to breach portfolio_dd_killswitch. We build
    # gross exposure across enough symbols (each just under its per-instrument cap, so execution
    # cost on the first fill doesn't push the rest over the boundary) that a synchronous ~90%
    # crash drives portfolio drawdown past the killswitch threshold.
    per_symbol_weight = caps.per_instrument * 0.9
    crash_fraction = 0.9  # 100 -> 10
    # symbols needed for gross * crash_fraction to clear the killswitch, with headroom.
    n_symbols = int(caps.portfolio_dd_killswitch / (per_symbol_weight * crash_fraction)) + 2
    n_symbols = min(n_symbols, caps.max_positions)
    symbols = [f"SYN{i}/USDT" for i in range(n_symbols)]
    s.universe.instruments = symbols
    s.universe.equities = []
    _shrink_validation(s)

    base = datetime.datetime(2021, 1, 1)
    n_flat = 12
    closes = [100.0] * n_flat + [10.0] * 4  # synchronous 90% crash on every held long
    for sym in symbols:
        _populate_store(sym, _ohlcv(sym, closes, base))

    # Force the loop to take a long at the per-instrument cap on every symbol once enough prior
    # bars exist, so real positions are held when the crash hits. This isolates the kill-switch
    # plumbing from the strategy search.
    def _forced_weight(symbol, df_prior, *args, **kwargs):  # noqa: ANN001, ANN202
        if df_prior.height >= 10:
            return per_symbol_weight  # just under the per-instrument cap, so every symbol opens
        return 0.0

    monkeypatch.setattr(run_paper_mod, "_combined_weight", _forced_weight)

    result = run_paper(initial_cash=10_000.0)

    assert result["kill_switch_tripped"] is True
    assert result["kill_switch_reason"] is not None
    assert "drawdown" in result["kill_switch_reason"].lower()
    assert result["max_drawdown"] > caps.portfolio_dd_killswitch


# ---------------------------------------------------------------------------
# 4. SHORT position mark-to-market.
# ---------------------------------------------------------------------------
def test_paper_venue_short_mark_to_market() -> None:
    venue = PaperVenue(CostModel(get_settings().costs), initial_cash=10_000.0)

    # Open a short of 1,000 notional at price 100 (=> -10 units).
    venue.place_order("s1", "BTC/USDT", "sell", 1_000.0)
    venue.process_fills("BTC/USDT", price=100.0, volatility=1e-4)

    eq_after_fill = venue.account()["equity"]

    # Price DOWN: a short gains. -10 units * (90 - 100) = +100.
    venue.mark_to_market({"BTC/USDT": 90.0})
    eq_down = venue.account()["equity"]
    assert eq_down > eq_after_fill
    assert eq_down == pytest.approx(eq_after_fill + 100.0, abs=1e-6)

    # Price UP: a short loses. -10 units * (110 - 100) = -100 vs post-fill.
    venue.mark_to_market({"BTC/USDT": 110.0})
    eq_up = venue.account()["equity"]
    assert eq_up < eq_down
    assert eq_up == pytest.approx(eq_after_fill - 100.0, abs=1e-6)

    # Realise the loss by buying back the short and confirm realised P&L is negative.
    venue.place_order("s2", "BTC/USDT", "buy", 1_100.0)
    venue.process_fills("BTC/USDT", price=110.0, volatility=1e-4)
    assert venue.realised_pnl < 0.0


# ---------------------------------------------------------------------------
# 5. Pre-computed feature panels match bar-at-a-time computation (no-lookahead).
# ---------------------------------------------------------------------------
def test_precomputed_features_match_bar_at_a_time() -> None:
    """Prove the Phase 4 optimization is safe: pre-computed panel features filtered < ts
    produce the exact same feature values as computing features from scratch on < ts data.

    Since target_position is a pure deterministic function of the features DataFrame
    (aside from worldview DB reads which are an orthogonal concern), identical feature
    columns imply identical target weights — there is no need to pay the worldview DB
    cost for this proof.

    Proof ID: T-PRECOMPUTE-EQUIV
    """
    import numpy as np

    registry.load_library()

    # Build a multi-symbol panel with distinct price paths.
    rng = np.random.default_rng(99)
    n_bars = 40
    symbols = ["A/USDT", "B/USDT"]
    base = datetime.datetime(2022, 1, 1)
    rows = []
    for sym in symbols:
        price = 100.0
        for i in range(n_bars):
            price *= 1.0 + rng.normal(0, 0.02)
            rows.append({
                "symbol": sym,
                "timestamp_utc": base + datetime.timedelta(days=i),
                "open": price * 0.999,
                "high": price * 1.005,
                "low": price * 0.995,
                "close": price,
                "volume": 1000.0 + i,
                "source": "synthetic",
                "as_of": base + datetime.timedelta(days=i + 1),
            })
    panel = pl.DataFrame(rows).sort("timestamp_utc")
    as_of_max = cast(datetime.datetime, panel["timestamp_utc"].max())

    # Test strategies covering each primitive family (one per family is sufficient —
    # the pre-compute optimization is primitive-level, not strategy-level).
    sample_names = ["ts_momentum", "macd_trend", "rsi_reversal", "donchian_breakout"]
    for name in sample_names:
        strat = registry.get(name)

        # Path A: pre-computed features (Phase 4 optimization).
        feats_pre = strat.features(panel, as_of=as_of_max)

        # Identify feature columns (non-OHLCV columns added by the strategy).
        ohlcv_cols = {"symbol", "timestamp_utc", "open", "high", "low", "close",
                      "volume", "source", "as_of"}
        feature_cols = [c for c in feats_pre.columns if c not in ohlcv_cols]
        if not feature_cols:
            continue

        # Test every 5th bar from index 10 onward.
        timestamps = sorted(panel["timestamp_utc"].unique().to_list())
        min_idx = 10
        if len(timestamps) <= min_idx:
            continue

        for idx in range(min_idx, len(timestamps), 5):
            ts = timestamps[idx]

            # Path B: bar-at-a-time — filter data first, then compute features.
            data_prior = panel.filter(pl.col("timestamp_utc") < ts)
            if data_prior.is_empty():
                continue
            feats_bar = strat.features(
                data_prior, as_of=cast(datetime.datetime, data_prior["timestamp_utc"].max())
            )

            # Path A equivalent: pre-computed features filtered strictly < ts.
            feats_pre_filt = feats_pre.filter(pl.col("timestamp_utc") < ts)

            # Every feature column value must be bit-identical at every (symbol, timestamp).
            for col in feature_cols:
                pre_vals = feats_pre_filt.select(
                    ["symbol", "timestamp_utc", col]
                ).sort(["symbol", "timestamp_utc"])
                bar_vals = feats_bar.select(
                    ["symbol", "timestamp_utc", col]
                ).sort(["symbol", "timestamp_utc"])

                assert pre_vals.height == bar_vals.height, (
                    f"{name} col={col} @ bar {idx}: row count mismatch "
                    f"({pre_vals.height} vs {bar_vals.height})"
                )

                pre_arr = pre_vals[col].to_list()
                bar_arr = bar_vals[col].to_list()
                for i, (pv, bv) in enumerate(zip(pre_arr, bar_arr, strict=True)):
                    if pv is None and bv is None:
                        continue
                    if pv is None or bv is None:
                        raise AssertionError(
                            f"{name} col={col} @ bar {idx} row {i}: null mismatch {pv} vs {bv}"
                        )
                    assert float(pv) == pytest.approx(float(bv), abs=1e-12), (
                        f"{name} col={col} @ bar {idx} row {i}: "
                        f"{pv} != {bv}"
                    )
