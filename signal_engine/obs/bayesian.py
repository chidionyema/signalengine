"""Bayesian Prior store — tracks strategy/regime fitness (Active Learning).

Schema (DuckDB, stored in data_store/obs.duckdb alongside metrics):

    bayesian_priors (
        strategy_name   VARCHAR,
        regime          VARCHAR,     -- RISK_ON | RISK_OFF | NEUTRAL
        prior_mean      DOUBLE,      -- Current expected Sharpe/Return
        prior_variance  DOUBLE,      -- Current confidence (lower is better)
        n_observations  INT,         -- Number of trade outcomes integrated
        updated_at      TIMESTAMP,
        PRIMARY KEY (strategy_name, regime)
    )

Design:
    - Online Updates: Every trade outcome (P&L) triggers a Bayesian update.
    - Conjugate Prior: Uses Normal-Inverse-Gamma for mean/variance updates.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import duckdb

from signal_engine.config import get_settings
from signal_engine.obs._dbio import write_with_retry

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bayesian_priors (
    strategy_name   VARCHAR,
    regime          VARCHAR,
    prior_mean      DOUBLE,
    prior_variance  DOUBLE,
    n_observations  INT,
    updated_at      TIMESTAMP,
    PRIMARY KEY (strategy_name, regime)
);
"""

def _db_path() -> Path:
    s = get_settings()
    return s.repo_root / "data_store" / "obs.duckdb"

def ensure_bayesian_schema():
    path = _db_path()
    write_with_retry(path, lambda con: con.execute(_SCHEMA))

def get_prior(strategy_name: str, regime: str) -> tuple[float, float]:
    """Returns (mean, variance) for a given strategy and regime."""
    ensure_bayesian_schema()
    path = _db_path()
    with duckdb.connect(str(path), read_only=True) as con:
        row = con.execute(
            "SELECT prior_mean, prior_variance "
            "FROM bayesian_priors WHERE strategy_name = ? AND regime = ?",
            [strategy_name, regime]
        ).fetchone()
    
    if row:
        return float(row[0]), float(row[1])
    return 0.0, 1.0 # Default: Neutral prior with high uncertainty

def update_prior(strategy_name: str, regime: str, realized_return: float):
    """
    Perform a Bayesian Update using a new trade outcome.
    Assumes a Normal-Inverse-Gamma conjugate prior setup (simplified).
    """
    ensure_bayesian_schema()
    path = _db_path()
    
    # 1. Fetch current prior
    with duckdb.connect(str(path), read_only=True) as con:
        row = con.execute(
            "SELECT prior_mean, prior_variance, n_observations "
            "FROM bayesian_priors WHERE strategy_name = ? AND regime = ?",
            [strategy_name, regime]
        ).fetchone()
    
    if row:
        mu_0, var_0, n = float(row[0]), float(row[1]), int(row[2])
    else:
        mu_0, var_0, n = 0.0, 1.0, 0
    
    # 2. Bayesian Update (Online Mean Calculation)
    # mu_n = (n*mu_0 + x) / (n+1)
    # var_n = updated uncertainty
    n_new = n + 1
    mu_new = (n * mu_0 + realized_return) / n_new
    
    # Uncertainty shrinks as we get more evidence
    var_new = var_0 * (n / n_new) if n > 0 else 0.5
    
    # 3. Persist
    def _upsert(con):
        con.execute(
            """
            INSERT OR REPLACE INTO bayesian_priors 
            (strategy_name, regime, prior_mean, prior_variance, n_observations, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [strategy_name, regime, mu_new, var_new, n_new, datetime.datetime.now(datetime.UTC)]
        )
    
    write_with_retry(path, _upsert)
    logger.debug("Bayesian update: %s|%s -> mu=%.4f, n=%d", strategy_name, regime, mu_new, n_new)
