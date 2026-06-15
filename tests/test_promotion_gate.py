"""Regression tests for the promotion gate — money rail (Phase 3, spec Part 6).

These tests assert the invariants that prevent real money from flowing to live capital
when the evidence doesn't support it. Each test corresponds to a bug that shipped before
a regression test was written.

Bugs caught by these tests:
  BUG-1  Drift gate fails open when no backtest evidence exists.
  BUG-2  CANDIDATE strategies bypass offline gate → promoted straight to live.
  BUG-3  Drawdown breach doesn't retire when it should.
"""

from __future__ import annotations

import datetime
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from signal_engine.learning.lifecycle import LifecycleState
from signal_engine.obs.leaderboard import _compute_oos_metrics
from signal_engine.research.fit_store import FitStore
from signal_engine.validation.promotion_gate import (
    PromotionConfig,
    _evaluate_strategy,
    _max_drawdown,
    _rolling_sharpe,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_fit_db(tmp_path: Path) -> Path:
    db = tmp_path / "fits.duckdb"
    FitStore(db)  # initialise schema
    return db


def _make_equity_series(
    start: float, n: int, drift: float = 0.001, vol: float = 0.02
) -> np.ndarray:
    """Deterministic equity series: start * exp(cumsum(drift + vol * N(0,1)))."""
    rng = np.random.default_rng(42)
    rets = drift + vol * rng.standard_normal(n)
    return start * np.exp(np.cumsum(rets))


def _equity_df(n: int, start: float = 1000.0) -> list[dict[str, Any]]:
    """Build a minimal equity list of length n for obs.duckdb."""
    equity = _make_equity_series(start, n)
    return [
        {"ts": datetime.datetime(2024, 1, 1) + datetime.timedelta(days=i), "equity": float(e)}
        for i, e in enumerate(equity)
    ]


# ---------------------------------------------------------------------------
# BUG-1: Drift gate must fail when no backtest evidence exists
# ---------------------------------------------------------------------------

def test_drift_gate_fails_safe_when_no_backtest_evidence(tmp_path: Path, tmp_fit_db: Path) -> None:
    """Regression: missing backtest evidence must NOT pass the drift gate.

    Previously: tracking_ratio defaulted to 1.0 when no backtest Sharpe existed,
    so abs(1-1) = 0 ≤ drift_limit always passed. A strategy with no backtest
    evidence could be promoted.
    """
    cfg = PromotionConfig(
        min_live_days=7,
        min_rolling_sharpe=0.0,
        max_drawdown=0.50,
        drift_limit=0.30,
        slippage_tolerance=0.10,
    )

    # Write a PAPER_FORWARD state so the strategy is eligible for promotion evaluation.
    FitStore(tmp_fit_db).set_strategy_state(
        strategy_name="test_strategy",
        lifecycle_state=LifecycleState.PAPER_FORWARD.value,
    )

    # Equity series with excellent live performance but NO backtest record in obs.duckdb.
    equity_rows = _equity_df(n=30)

    with tempfile.TemporaryDirectory() as obs_dir:
        obs_db = Path(obs_dir) / "obs.duckdb"
        import duckdb

        duckdb.connect(str(obs_db)).execute(
            "CREATE TABLE metrics (ts TIMESTAMP, name VARCHAR, value DOUBLE, tags JSON)"
        )
        for row in equity_rows:
            duckdb.connect(str(obs_db)).execute(
                "INSERT INTO metrics VALUES (?, 'equity', ?, json(?))",
                [
                    row["ts"],
                    row["equity"],
                    json.dumps({"strategy": "test_strategy", "instrument": "BTC/USDT"}),
                ],
            )

        transition = _evaluate_strategy("test_strategy", cfg, obs_db)

    # The strategy should NOT be promoted: no backtest evidence → drift_limit is False.
    assert not transition.promoted, (
        f"BUG-1: strategy with no backtest evidence was promoted. "
        f"reasons={transition.reasons}, notes={transition.notes}"
    )
    assert transition.details.get("drift_limit") is False or "drift" in transition.notes.lower(), (
        f"drift_limit was not False: {transition.reasons.get('drift_limit')}"
    )


# ---------------------------------------------------------------------------
# BUG-2: CANDIDATE state must never reach live_signal
# ---------------------------------------------------------------------------

def test_candidate_never_promoted_directly(tmp_path: Path, tmp_fit_db: Path) -> None:
    """Regression: a CANDIDATE strategy must never be promoted to live_signal.

    Previously: the evaluation loop accepted CANDIDATE alongside PAPER_FORWARD and
    BACKTEST_VALIDATED, so a CANDIDATE with enough equity rows and passing metrics
    could be routed straight to live capital — bypassing the offline backtest gate.
    """
    cfg = PromotionConfig(
        min_live_days=7,
        min_rolling_sharpe=0.0,
        max_drawdown=0.50,
        drift_limit=0.30,
        slippage_tolerance=0.10,
    )

    FitStore(tmp_fit_db).set_strategy_state(
        strategy_name="test_candidate",
        lifecycle_state=LifecycleState.CANDIDATE.value,
    )

    equity_rows = _equity_df(n=30)  # sufficient equity for min_live_days

    with tempfile.TemporaryDirectory() as obs_dir:
        obs_db = Path(obs_dir) / "obs.duckdb"
        import duckdb

        duckdb.connect(str(obs_db)).execute(
            "CREATE TABLE metrics (ts TIMESTAMP, name VARCHAR, value DOUBLE, tags JSON)"
        )
        for row in equity_rows:
            duckdb.connect(str(obs_db)).execute(
                "INSERT INTO metrics VALUES (?, 'equity', ?, json(?))",
                [
                    row["ts"],
                    row["equity"],
                    json.dumps({"strategy": "test_candidate", "instrument": "BTC/USDT"}),
                ],
            )

        transition = _evaluate_strategy("test_candidate", cfg, obs_db)

    assert transition.to_state != LifecycleState.LIVE_SIGNAL.value, (
        f"BUG-2: CANDIDATE was promoted to live_signal. "
        f"{transition.from_state} -> {transition.to_state}, notes={transition.notes}"
    )
    # CANDIDATE can be evaluated but must note the state constraint.
    assert "PAPER_FORWARD" in transition.notes or "candidate" in transition.notes.lower(), (
        f"expected note about PAPER_FORWARD requirement; got: {transition.notes}"
    )


# ---------------------------------------------------------------------------
# Drawdown breach must retire regardless of other criteria
# ---------------------------------------------------------------------------

def test_drawdown_breach_retires_even_if_sharpe_passes(tmp_path: Path, tmp_fit_db: Path) -> None:
    """Regression: a max_drawdown breach retires the strategy even when all other criteria pass.

    Previously: the decision tree prioritised promotion over retirement when all_passed
    and drawdown was also breached (the any_critical_fail path was not correctly ordered).
    """
    cfg = PromotionConfig(
        min_live_days=7,
        min_rolling_sharpe=0.0,  # easily passes
        max_drawdown=0.10,  # tight — equity series will breach this
        drift_limit=0.30,
        slippage_tolerance=0.10,
    )

    FitStore(tmp_fit_db).set_strategy_state(
        strategy_name="breach_strategy",
        lifecycle_state=LifecycleState.PAPER_FORWARD.value,
    )

    # Equity series that drops 40% — well beyond max_drawdown=0.10.
    equity = _make_equity_series(1000.0, n=30, drift=-0.05, vol=0.15)

    with tempfile.TemporaryDirectory() as obs_dir:
        obs_db = Path(obs_dir) / "obs.duckdb"
        import duckdb

        duckdb.connect(str(obs_db)).execute(
            "CREATE TABLE metrics (ts TIMESTAMP, name VARCHAR, value DOUBLE, tags JSON)"
        )
        for i, e in enumerate(equity):
            duckdb.connect(str(obs_db)).execute(
                "INSERT INTO metrics VALUES (?, 'equity', ?, json(?))",
                [
                    datetime.datetime(2024, 1, 1) + datetime.timedelta(days=i),
                    float(e),
                    json.dumps({"strategy": "breach_strategy", "instrument": "BTC/USDT"}),
                ],
            )

        transition = _evaluate_strategy("breach_strategy", cfg, obs_db)

    assert transition.retired, (
        f"strategy with {max(1, abs(_max_drawdown(np.diff(equity)/equity[:-1]))):.1%} DD "
        f"should have been retired but was: {transition.to_state}"
    )
    assert "drawdown" in transition.notes.lower() or "retired" in transition.notes.lower()


# ---------------------------------------------------------------------------
# Helper: _rolling_sharpe and _max_drawdown
# ---------------------------------------------------------------------------

def test_rolling_sharpe_zero_on_insufficient_data() -> None:
    """_rolling_sharpe must return 0.0 on fewer than 2 observations, not crash."""
    assert _rolling_sharpe(np.array([0.01])) == 0.0
    assert _rolling_sharpe(np.array([])) == 0.0


def test_max_drawdown_zero_on_empty() -> None:
    assert _max_drawdown(np.array([])) == 0.0


# ---------------------------------------------------------------------------
# _compute_oos_metrics edge cases (leaderboard contamination bugs)
# ---------------------------------------------------------------------------

def test_compute_oos_metrics_guards_len_before_std() -> None:
    """Regression: float(std()) must not crash on a 2-bar (1-return) series.

    Previously: std() of 1-element returns None; float(None) raises TypeError.
    The len < 2 guard must precede the std() call.
    """
    import polars as pl

    # 2 equity values → 1 return → len(rets) == 1 < 2 → sharpe must be 0.0, no crash.
    eq = pl.Series("equity", [1000.0, 1010.0])
    result = _compute_oos_metrics(eq)
    assert result["sharpe"] == 0.0
    assert "sharpe" in result


def test_compute_oos_metrics_empty_series() -> None:
    """Empty equity series must return zeros, not crash."""
    import polars as pl

    eq = pl.Series("equity", [])
    result = _compute_oos_metrics(eq)
    assert result["total_return"] == 0.0
    assert result["sharpe"] == 0.0
    assert result["max_drawdown"] == 0.0
    assert result["hit_rate"] == 0.0


def test_compute_oos_metrics_single_bar() -> None:
    """Single-bar equity series must return zeros, not crash."""
    import polars as pl

    eq = pl.Series("equity", [1000.0])
    result = _compute_oos_metrics(eq)
    assert result["total_return"] == 0.0
    assert result["sharpe"] == 0.0
    assert result["n_bars"] == 1


def test_compute_oos_metrics_uses_correct_annualization() -> None:
    """The _ANN_FACTOR constant must be sqrt(365.25), matching the rest of the codebase.

    Previously: leaderboard used sqrt(252), producing Sharpe ~24% low.
    The simplest invariant to test: the constant itself.
    """
    from signal_engine.obs.leaderboard import _ANN_FACTOR

    assert abs(_ANN_FACTOR - np.sqrt(365.25)) < 1e-9, (
        f"_ANN_FACTOR is {_ANN_FACTOR:.6f}, expected sqrt(365.25)={np.sqrt(365.25):.6f}. "
        f"This means Sharpe is annualised as equities (sqrt(252)) not crypto (sqrt(365.25))."
    )
    # Also verify it is NOT sqrt(252).
    assert abs(_ANN_FACTOR - np.sqrt(252)) > 0.1, (
        f"_ANN_FACTOR matches sqrt(252)={np.sqrt(252):.6f} — wrong annualisation!"
    )
