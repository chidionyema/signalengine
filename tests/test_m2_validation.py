"""M2 acceptance — validation depth (spec Part 6 + F5.5).

Proofs: T-MARGIN (F5.5), T-PLATEAU/T-REGIME/T-BOOTSTRAP (F6.7/F6.8), T-SPA (F6.6),
T-CPCV-INTEGRATION (F6.3), T-GATE (F6.9).
"""

import datetime

import numpy as np
import polars as pl

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.strategies.ts_momentum import TimeSeriesMomentum
from signal_engine.validation.cpcv import cpcv_oos_returns, generate_cpcv_splits
from signal_engine.validation.deflated_sharpe import reality_check_spa
from signal_engine.validation.promotion import evaluate_promotion
from signal_engine.validation.robustness import (
    bootstrap_distribution,
    parameter_plateau,
    regime_survival,
)


# --------------------------------------------------------------------------- F5.5
def test_cost_margin_gate():
    """T-MARGIN: a net edge within the cost-margin band is gated as no edge."""
    cm = CostModel(get_settings().costs)

    # Marginal: net positive (0.012 - 0.01 = 0.002) but does NOT survive a 1.5x cost stress.
    assert not cm.clears_cost_margin(gross_return=0.012, total_cost=0.01)
    # A strong edge clears costs with room to spare.
    assert cm.clears_cost_margin(gross_return=0.10, total_cost=0.01)
    # No gross edge → fails.
    assert not cm.clears_cost_margin(gross_return=0.0, total_cost=0.01)
    # Margin is configurable; at margin=1.0 the marginal edge just clears.
    assert cm.clears_cost_margin(gross_return=0.012, total_cost=0.01, margin=1.0)


# --------------------------------------------------------------------------- F6.7
def test_parameter_plateau():
    """T-PLATEAU: an edge on a broad plateau passes; a knife-edge peak fails."""
    broad = parameter_plateau({30: 0.1, 60: 0.9, 90: 1.0, 120: 0.95, 150: 0.2})
    assert broad.is_plateau
    assert broad.peak_param == 90
    assert broad.plateau_width >= 3

    knife = parameter_plateau({30: 0.0, 60: 0.05, 90: 1.0, 120: 0.05, 150: 0.0})
    assert not knife.is_plateau
    assert knife.plateau_width == 1

    # No positive edge anywhere → not a promotable plateau.
    assert not parameter_plateau({30: -0.5, 60: -0.2, 90: -0.3}).is_plateau


def test_regime_survival():
    """T-REGIME: per-regime performance is computed; collapse in any regime fails survival."""
    rng = np.random.default_rng(0)
    n = 120
    # First half: bull + low vol. Second half: bear + high vol.
    market = np.concatenate(
        [rng.normal(0.01, 0.01, 60), rng.normal(-0.01, 0.04, 60)]
    )
    regimes = ["bull", "bear", "high_vol", "low_vol"]

    # Survivor: positive every period → positive in every regime.
    good = regime_survival(np.full(n, 0.005), market, regimes, window=10)
    assert good.survives
    # Every requested regime that occurs is measured.
    assert set(good.per_regime.keys()) == set(regimes)
    assert all(good.per_regime_n[r] > 0 for r in regimes)

    # Loser: bleeds in the bear/high-vol second half → fails survival.
    bad_returns = np.concatenate([np.full(60, 0.005), np.full(60, -0.005)])
    bad = regime_survival(bad_returns, market, regimes, window=10)
    assert not bad.survives
    assert bad.per_regime["bear"] < 0


# --------------------------------------------------------------------------- F6.8
def test_bootstrap_distribution():
    """T-BOOTSTRAP: resampling yields an ordered, reproducible distribution, not one path."""
    rng = np.random.default_rng(1)
    returns = rng.normal(0.001, 0.01, 200)  # slight positive drift

    res = bootstrap_distribution(returns, n_boot=500, seed=7)

    # Percentiles ordered and genuinely spread (not a single collapsed path).
    assert res.total_return["p05"] < res.total_return["p50"] < res.total_return["p95"]
    assert res.sharpe["p05"] <= res.sharpe["p50"] <= res.sharpe["p95"]
    assert res.max_drawdown["p05"] <= res.max_drawdown["p95"]
    assert res.n_boot == 500
    assert 0.0 <= res.prob_negative <= 1.0
    # Positive drift → median path makes money.
    assert res.total_return["p50"] > 0.0

    # Deterministic for a fixed seed.
    res2 = bootstrap_distribution(returns, n_boot=500, seed=7)
    assert res.total_return == res2.total_return
    assert res.sharpe == res2.sharpe
    assert res.max_drawdown == res2.max_drawdown


# --------------------------------------------------------------------------- F6.6
def test_reality_check_spa():
    """T-SPA: White's RC / Hansen's SPA defeat data-snooping the naive test falls for."""
    rng = np.random.default_rng(0)
    n, n_models = 250, 50
    noise = rng.normal(0.0, 0.01, size=(n, n_models))

    spa_noise = reality_check_spa(noise, benchmark=0.0, n_boot=500, seed=0)

    # The data-snooping trap: the ex-post BEST of 50 noise models looks significant under a
    # naive single-model t-test...
    fbar = noise.mean(axis=0)
    naive_t = float(np.max(fbar / (noise.std(axis=0) / np.sqrt(n))))
    assert naive_t > 1.645

    # ...but the snooping-corrected tests do NOT reject (no true edge exists).
    assert spa_noise.rc_pvalue > 0.10
    assert spa_noise.spa_pvalue > 0.10

    # Reproducible for a fixed seed (bootstrap is deterministic).
    spa_again = reality_check_spa(noise, benchmark=0.0, n_boot=500, seed=0)
    assert spa_again.spa_pvalue == spa_noise.spa_pvalue
    assert spa_again.rc_pvalue == spa_noise.rc_pvalue

    # A genuine edge buried among the noise IS detected.
    signal = noise.copy()
    signal[:, 0] += 0.004  # model 0 has a real positive mean
    spa_sig = reality_check_spa(signal, benchmark=0.0, n_boot=500, seed=0)
    assert spa_sig.spa_pvalue < 0.05
    assert spa_sig.best_model == 0


# --------------------------------------------------------------------------- F6.3
def _synthetic_ohlcv(n: int) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    prices = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, n))
    ts = [datetime.datetime(2022, 1, 1) + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": ["BTC/USDT"] * n,
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1000.0] * n,
            "as_of": ts,
            "source": ["test"] * n,
        }
    )


def test_cpcv_integration():
    """T-CPCV-INTEGRATION (F6.3): CPCV runs the strategy through purged folds → OOS series."""
    n = 400
    df = _synthetic_ohlcv(n)
    strat = TimeSeriesMomentum()
    df_f = strat.features(df, as_of=df["timestamp_utc"].max())

    params = {"lookback": 30, "vol_window": 30, "holding": 1}
    rets, costs, mkt = cpcv_oos_returns(
        strat,
        df_f,
        CostModel(get_settings().costs),
        params,
        n_splits=5,
        purge_bars=5,
        embargo_bars=5,
    )

    # Test folds partition the series → stitched OOS length equals the sum of fold sizes.
    expected = sum(len(t) for _, t in generate_cpcv_splits(n, 5, 5, 5))
    assert len(rets) == expected == n
    assert len(rets) == len(costs) == len(mkt)
    assert np.all(np.isfinite(rets))
    assert np.all(np.isfinite(costs))


# --------------------------------------------------------------------------- F6.9
def test_promotion_gate():
    """T-GATE: a strategy failing ANY single criterion is not promoted."""
    passing = dict(
        wf_net_sharpe=0.5,
        cpcv_net_sharpe=0.4,
        dsr=0.99,
        cost_margin_ok=True,
        plateau_ok=True,
        regime_ok=True,
    )
    assert evaluate_promotion(**passing).promoted

    # Flip each criterion in turn → not promoted, and the offender is named.
    failures = {
        "wf_positive": {"wf_net_sharpe": -0.1},
        "cpcv_positive": {"cpcv_net_sharpe": -0.1},
        "dsr_significant": {"dsr": 0.5},
        "cost_margin": {"cost_margin_ok": False},
        "plateau": {"plateau_ok": False},
        "regime": {"regime_ok": False},
    }
    for criterion, override in failures.items():
        decision = evaluate_promotion(**{**passing, **override})
        assert not decision.promoted
        assert decision.failed_criteria == [criterion]
