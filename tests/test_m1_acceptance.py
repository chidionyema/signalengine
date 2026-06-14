"""M1 acceptance proofs that were previously claimed DONE without an executable test.

Covers: T-HOLDOUT, T-WF, T-OOS-ONLY, T-LAYOUT, T-E2E, T-METRICS, T-LOG-JSON,
T-HEARTBEAT, T-ALERTS. These exercise the wired pipeline end-to-end (against
deterministic mocked ingestion, so they are fast, offline and store-isolated).
"""

from __future__ import annotations

import datetime
import json
from unittest import mock

import duckdb
import numpy as np
import polars as pl
import pytest
import structlog

from signal_engine.config import get_settings
from signal_engine.costs.cost_model import CostModel
from signal_engine.obs.alerts import alert
from signal_engine.strategies.ts_momentum import TimeSeriesMomentum
from signal_engine.validation.holdout import lock_holdout
from signal_engine.validation.walkforward import walk_forward


def _seeded_ohlcv_df(n: int = 500) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.02, size=n)))
    base = datetime.datetime(2021, 1, 1)
    ts = [base + datetime.timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "symbol": ["BTC/USDT"] * n,
            "timestamp_utc": ts,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": [1_000_000.0] * n,
            "source": ["synthetic"] * n,
            "as_of": [t + datetime.timedelta(days=1) for t in ts],
        }
    )


def _ccxt_ohlcv_rows(n: int = 500) -> list[list[float]]:
    """CCXT-shaped [ts_ms, open, high, low, close, volume] rows, deterministic + past-dated."""
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.02, size=n)))
    base_ms = 1609459200000  # 2021-01-01
    return [
        [base_ms + i * 86400000, c, c * 1.01, c * 0.99, c, 1_000_000.0]
        for i, c in enumerate(close)
    ]


# --------------------------------------------------------------------------- #
# T-HOLDOUT
# --------------------------------------------------------------------------- #
def test_holdout_locked_unless_final_eval():
    """T-HOLDOUT: the trailing holdout slice is withheld unless final_eval is set."""
    df = _seeded_ohlcv_df(500)

    working = lock_holdout(df, final_eval=False, holdout_bars=90)
    final = lock_holdout(df, final_eval=True, holdout_bars=90)

    assert len(working) == 410  # last 90 bars withheld
    assert len(final) == 500  # full series only on the explicit final read
    # The withheld tail must not appear in the working set.
    assert working["timestamp_utc"].max() < df["timestamp_utc"].max()


# --------------------------------------------------------------------------- #
# T-WF / T-OOS-ONLY
# --------------------------------------------------------------------------- #
def test_walkforward_reports_oos_only():
    """T-WF + T-OOS-ONLY: reported perf is the stitched OOS test segments only.

    With train_bars=365, test_bars=step_bars=90 the folds tile [365, n) with no
    overlap and no gap, so the stitched OOS series has exactly n-365 points — never
    the full-history series, and never the in-sample region.
    """
    strat = TimeSeriesMomentum()
    cm = CostModel(get_settings().costs)
    n = 500
    df = _seeded_ohlcv_df(n)
    df_feat = strat.features(df, as_of=df["timestamp_utc"].max())

    res = walk_forward(
        strategy=strat,
        data=df_feat,
        cost_model=cm,
        params={"lookback": 60, "vol_window": 30, "holding": 1},
        train_bars=365,
        test_bars=90,
        step_bars=90,
    )

    # OOS-only: exactly the out-of-sample region, not the full history.
    assert len(res.oos_returns) == n - 365
    assert len(res.oos_returns) != n

    # The reported Sharpe is computed on the stitched OOS series, which differs
    # from the full-history (in-sample-inclusive) Sharpe.
    from signal_engine.validation.metrics import compute_metrics

    full_hist_strat_returns = []
    df_sorted = df_feat.sort("timestamp_utc").with_columns(
        (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("ar")
    )
    for i in range(1, n):
        w = strat.target_position(df_sorted.slice(0, i), {"lookback": 60}).get("BTC/USDT", 0.0)
        ar = df_sorted.row(i, named=True)["ar"]
        full_hist_strat_returns.append(w * (ar or 0.0))
    full_sharpe = compute_metrics(np.array(full_hist_strat_returns))["sharpe"]

    assert res.oos_metrics["sharpe"] != full_sharpe


# --------------------------------------------------------------------------- #
# T-LAYOUT
# --------------------------------------------------------------------------- #
def test_repo_layout_matches_spec():
    """T-LAYOUT: the spec Part 12 module layout exists."""
    root = get_settings().repo_root
    required = [
        "signal_engine/config.py",
        "signal_engine/data/store.py",
        "signal_engine/data/ingest/ccxt_crypto.py",
        "signal_engine/features/numeric.py",
        "signal_engine/strategies/base.py",
        "signal_engine/strategies/ts_momentum.py",
        "signal_engine/costs/cost_model.py",
        "signal_engine/validation/walkforward.py",
        "signal_engine/validation/cpcv.py",
        "signal_engine/validation/deflated_sharpe.py",
        "signal_engine/validation/robustness.py",
        "signal_engine/validation/trial_log.py",
        "signal_engine/execution/venue.py",
        "signal_engine/execution/paper.py",
        "signal_engine/reconciliation/recon.py",
        "signal_engine/signals/output.py",
        "signal_engine/obs/logging.py",
        "signal_engine/obs/metrics_sink.py",
        "signal_engine/obs/health.py",
        "signal_engine/obs/alerts.py",
        "signal_engine/scheduler/run_m1.py",
        "config.yaml",
    ]
    missing = [p for p in required if not (root / p).exists()]
    assert not missing, f"missing spec-layout paths: {missing}"


# --------------------------------------------------------------------------- #
# T-E2E / T-METRICS / T-LOG-JSON / T-HEARTBEAT
# --------------------------------------------------------------------------- #
@mock.patch("ccxt.binance")
def test_e2e_pipeline_emits_signal_metrics_logs_heartbeat(mock_binance, capsys):
    """T-E2E: one run traverses every stage and emits a Signal.
    T-METRICS: the run writes the required metric series.
    T-LOG-JSON: emitted log lines parse as JSON carrying run_id.
    T-HEARTBEAT: the job emits a heartbeat row.
    """
    structlog.reset_defaults()  # ensure JSON logger binds to the captured stdout
    mock_exchange = mock.MagicMock()
    mock_binance.return_value = mock_exchange
    mock_exchange.parse8601.return_value = 1609459200000
    mock_exchange.fetch_ohlcv.side_effect = [_ccxt_ohlcv_rows(500), []]

    from signal_engine.scheduler.run_m1 import run_e2e

    signal = run_e2e(final_eval=False)

    # T-E2E: a fully-formed Signal came out the far end of the pipeline.
    assert signal is not None
    assert signal.instrument == "BTC/USDT"
    assert signal.status == "experimental"
    assert signal.size == 0.0
    assert signal.thesis  # provenance present

    # T-LOG-JSON: stdout lines are JSON with run_id + event context.
    out = capsys.readouterr().out
    json_lines = [json.loads(ln) for ln in out.splitlines() if ln.strip().startswith("{")]
    assert json_lines, "no JSON log lines captured"
    assert any("run_id" in r and "event" in r for r in json_lines)

    # T-METRICS + T-HEARTBEAT: inspect the obs store.
    obs_db = str(get_settings().store_path / "obs.duckdb")
    with duckdb.connect(obs_db) as con:
        names = {r[0] for r in con.execute("SELECT DISTINCT name FROM metrics").fetchall()}
        hb = con.execute("SELECT COUNT(*) FROM heartbeats WHERE job = 'run_m1'").fetchone()[0]

    for required_metric in {
        "data_rows",
        "oos_sharpe_raw",
        "oos_sharpe_deflated",
        "trial_count",
        "slippage_realised_vs_modelled",
        "tracking_ratio",
    }:
        assert required_metric in names, f"metric {required_metric!r} not recorded"
    assert hb >= 1


# --------------------------------------------------------------------------- #
# T-ALERTS
# --------------------------------------------------------------------------- #
def test_alerts_emit_and_validate(capsys):
    """T-ALERTS: each level emits an actionable JSON alert line; bad level raises."""
    structlog.reset_defaults()
    from signal_engine.obs.logging import configure_logging

    configure_logging()
    for level in ("info", "warn", "error", "critical"):
        alert(level, f"{level}-condition", trigger=level)

    out = capsys.readouterr().out
    alert_lines = [
        json.loads(ln)
        for ln in out.splitlines()
        if ln.strip().startswith("{") and '"alert"' in ln
    ]
    assert len(alert_lines) == 4
    assert all(r.get("alert") is True for r in alert_lines)

    with pytest.raises(ValueError, match="invalid alert level"):
        alert("bogus", "nope")
