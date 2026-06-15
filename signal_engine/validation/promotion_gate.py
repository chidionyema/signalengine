"""
Live Promotion Gate — the automated risk advancement service (Phase 3, spec Part 6 + 10).

A nightly job that scans the obs.duckdb history for every strategy and evaluates whether
it should advance from ``candidate`` / ``backtest_validated`` / ``paper_forward`` to
``live_signal``.  Removes human emotion from the decision to deploy real capital.

Design constraints (spec Part 6, F6.9):
  1. Only strategies that have passed the OFFLINE backtest promotion gate advance.
     This service only handles the PAPER → LIVE transition (forward evidence).
  2. The criteria are pessimistic — a strategy is promoted ONLY when the evidence
     is unambiguous. A "no edge" verdict on live paper is correctly retired.
  3. State transitions are written to the FitStore's strategy_state table. The
     ``run_paper`` loop reads this on startup to know whether to route signals
     to the ``live`` execution venue (BinanceLiveVenue) or keep them in paper.

Criteria (config-driven via PromotionConfig):
  min_live_days      : ≥ N days of live paper trading
  min_rolling_sharpe: rolling Sharpe ratio ≥ threshold on the paper-forward series
  max_drawdown       : paper-forward max DD must be within the configured ceiling
  drift_limit        : |1 - tracking_ratio| ≤ threshold (realised vs backtest)
  slippage_tolerance : realised slippage within fraction of cost model prediction

Run as a nightly cron / scheduler job:
  python -m signal_engine.validation.promotion_gate

Or imported as a library:
  >>> from signal_engine.validation.promotion_gate import run_promotion_gate
  >>> report = run_promotion_gate()
  >>> for transition in report.transitions:
  ...     print(transition)
"""

from __future__ import annotations

import dataclasses
import datetime
import logging
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from signal_engine.config import PromotionConfig, get_settings
from signal_engine.learning.lifecycle import (
    LifecycleState,
)
from signal_engine.research.fit_store import FitStore

logger = logging.getLogger(__name__)

_ANN_FACTOR = float(np.sqrt(365.25))  # must match validation.metrics.ANN_FACTOR


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class PromotionTransition:
    """One strategy's state transition decision from the promotion gate."""

    strategy_name: str
    from_state: str
    to_state: str
    promoted: bool
    retired: bool
    reasons: dict[str, bool]
    details: dict[str, float]
    notes: str


@dataclasses.dataclass(frozen=True)
class PromotionReport:
    """Summary of one promotion gate run."""

    run_at: datetime.datetime
    strategies_evaluated: int
    transitions: list[PromotionTransition]
    errors: list[str]


# ---------------------------------------------------------------------------
# Criteria evaluation
# ---------------------------------------------------------------------------

def _rolling_sharpe(returns: np.ndarray, window: int = 30) -> float:
    """Rolling Sharpe of the most recent `window` observations.

    Returns 0.0 if fewer than 2 observations are available.
    """
    if len(returns) < 2:
        return 0.0
    rets = returns[-window:] if len(returns) >= window else returns
    std = float(np.std(rets, ddof=1))
    if std == 0:
        return 0.0
    return float(np.mean(rets) / std) * _ANN_FACTOR


def _max_drawdown(returns: np.ndarray) -> float:
    """Maximum drawdown of a cumulative return series."""
    if len(returns) == 0:
        return 0.0
    cum = np.cumprod(1.0 + returns)
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max) / running_max
    return float(np.min(dd))


def _evaluate_strategy(
    strategy_name: str,
    cfg: PromotionConfig,
    obs_db: Path,
) -> PromotionTransition:
    """
    Evaluate promotion criteria for one strategy using its live paper evidence.

    Returns a ``PromotionTransition`` describing the recommended state change.
    Does NOT write to the FitStore — callers must do that with dry_run=False.
    """
    # Determine current state from the FitStore.
    fit_store_path = obs_db.parent / "fits.duckdb"
    store = FitStore(fit_store_path)
    state = store.get_strategy_state(strategy_name)

    if state:
        current_lifecycle = state.get("lifecycle_state", "candidate")
    else:
        # First time seeing this strategy: start in candidate state.
        current_lifecycle = LifecycleState.CANDIDATE.value

    # Skip retired strategies (no further transitions).
    if current_lifecycle == LifecycleState.RETIRED.value:
        return PromotionTransition(
            strategy_name=strategy_name,
            from_state=current_lifecycle,
            to_state=LifecycleState.RETIRED.value,
            promoted=False,
            retired=False,
            reasons={},
            details={},
            notes="already retired",
        )

    # Only PAPER_FORWARD strategies can be promoted to live_signal.
    # CANDIDATE and BACKTEST_VALIDATED may be retired on drawdown breach
    # but are never promoted without first passing the offline backtest gate.
    if current_lifecycle == LifecycleState.RETIRED.value:
        return PromotionTransition(
            strategy_name=strategy_name,
            from_state=current_lifecycle,
            to_state=LifecycleState.RETIRED.value,
            promoted=False,
            retired=False,
            reasons={},
            details={},
            notes="already retired",
        )

    if current_lifecycle == LifecycleState.LIVE_SIGNAL.value:
        return PromotionTransition(
            strategy_name=strategy_name,
            from_state=current_lifecycle,
            to_state=LifecycleState.LIVE_SIGNAL.value,
            promoted=False,
            retired=False,
            reasons={},
            details={},
            notes="already live_signal; no further promotion",
        )

    eligible_for_promotion = current_lifecycle == LifecycleState.PAPER_FORWARD.value

    # Load live paper equity series from obs.duckdb.
    try:
        equity_df = _load_equity_series(strategy_name, obs_db)
    except Exception as exc:
        return PromotionTransition(
            strategy_name=strategy_name,
            from_state=current_lifecycle,
            to_state=current_lifecycle,
            promoted=False,
            retired=False,
            reasons={},
            details={},
            notes=f"could not load equity series: {exc}",
        )

    if equity_df is None or len(equity_df) < cfg.min_live_days:
        days_available = len(equity_df) if equity_df is not None else 0
        return PromotionTransition(
            strategy_name=strategy_name,
            from_state=current_lifecycle,
            to_state=current_lifecycle,
            promoted=False,
            retired=False,
            reasons={},
            details={"days_observed": float(days_available)},
            notes=f"insufficient live days ({days_available} < {cfg.min_live_days}); not evaluated",
        )

    # Compute metrics from the equity series.
    equity = np.array(equity_df["equity"].to_list())
    daily_rets = np.diff(equity) / equity[:-1]
    daily_rets = np.nan_to_num(daily_rets, nan=0.0, posinf=0.0, neginf=0.0)

    rolling_sharpe = _rolling_sharpe(daily_rets, window=min(cfg.min_live_days, len(daily_rets)))
    max_dd = abs(_max_drawdown(daily_rets))

    # Load backtest metrics for tracking ratio computation.
    backtest_sharpe, paper_sharpe = _load_sharpe_comparison(strategy_name, obs_db)
    has_backtest_evidence = (
        backtest_sharpe is not None
        and paper_sharpe is not None
        and backtest_sharpe != 0
    )
    tracking_ratio: float = 1.0  # default only used when no backtest evidence
    if has_backtest_evidence:
        tracking_ratio = paper_sharpe / backtest_sharpe  # type: ignore[operator,arg-type]
    # NOTE: tracking_ratio is left at 1.0 only for the details dict.
    # The drift_limit criterion below is FAIL-SAFE when evidence is absent.

    slippage_gap = _load_slippage_gap(strategy_name, obs_db)

    # Evaluate each criterion.
    reasons: dict[str, bool] = {}
    details: dict[str, float] = {
        "rolling_sharpe": rolling_sharpe if rolling_sharpe is not None else float("nan"),
        "max_drawdown": max_dd,
        "tracking_ratio": tracking_ratio,
        "slippage_gap": slippage_gap if slippage_gap is not None else float("nan"),
        "days_observed": float(len(equity_df)),
    }

    reasons["min_live_days"] = len(equity_df) >= cfg.min_live_days
    reasons["min_rolling_sharpe"] = (
        rolling_sharpe is not None and rolling_sharpe >= cfg.min_rolling_sharpe
    )
    reasons["max_drawdown"] = max_dd <= cfg.max_drawdown
    reasons["drift_limit"] = has_backtest_evidence and abs(1.0 - tracking_ratio) <= cfg.drift_limit
    reasons["slippage_tolerance"] = (
        slippage_gap is not None and slippage_gap <= cfg.slippage_tolerance
    )

    all_passed = all(reasons.values())
    any_critical_fail = not reasons.get("max_drawdown", False)

    # Decision tree: order matters — retirement takes precedence over promotion.
    if any_critical_fail:
        to_state = LifecycleState.RETIRED.value
        notes = (
            f"max drawdown breached ({max_dd:.2%} > {cfg.max_drawdown:.2%}): "
            "strategy retired"
        )
    elif eligible_for_promotion and all_passed:
        to_state = LifecycleState.LIVE_SIGNAL.value
        notes = (
            f"all criteria met — promoting to live_signal. "
            f"Sharpe={rolling_sharpe:.3f}, DD={max_dd:.2%}, "
            f"tracking_ratio={tracking_ratio:.3f}"
        )
    elif not eligible_for_promotion:
        to_state = current_lifecycle
        failed = [k for k, v in reasons.items() if not v]
        notes = (
            f"strategy in {current_lifecycle} state; requires PAPER_FORWARD before "
            f"promotion is considered. criteria status: {reasons}"
        )
    else:
        to_state = current_lifecycle  # in PAPER_FORWARD but not all criteria passed
        failed = [k for k, v in reasons.items() if not v]
        notes = f"not promoted; criteria not met: {', '.join(failed)}"

    return PromotionTransition(
        strategy_name=strategy_name,
        from_state=current_lifecycle,
        to_state=to_state,
        promoted=to_state == LifecycleState.LIVE_SIGNAL.value,
        retired=to_state == LifecycleState.RETIRED.value,
        reasons=reasons,
        details=details,
        notes=notes,
    )


def _load_equity_series(strategy_name: str, obs_db: Path) -> Any:
    """Load the equity series for one strategy from obs.duckdb.

    Returns a Polars DataFrame with columns [ts, equity] sorted by ts ascending,
    or None if no data exists.
    """
    try:
        with duckdb.connect(str(obs_db), read_only=True) as con:
            df = con.execute(
                """
                SELECT ts, value AS equity
                FROM metrics
                WHERE json_extract_string(tags, '$.strategy') = ?
                  AND name = 'equity'
                ORDER BY ts ASC
                """,
                [strategy_name],
            ).pl()
        if df.is_empty():
            return None
        return df
    except Exception:
        return None


def _load_sharpe_comparison(
    strategy_name: str, obs_db: Path
) -> tuple[float | None, float | None]:
    """Return (backtest_sharpe, paper_sharpe) from obs.duckdb metrics, or (None, None)."""
    try:
        with duckdb.connect(str(obs_db), read_only=True) as con:
            rows = con.execute(
                """
                SELECT name, value
                FROM metrics
                WHERE json_extract_string(tags, '$.strategy') = ?
                  AND name IN ('oos_sharpe_raw', 'tracking_ratio')
                ORDER BY ts ASC
                """,
                [strategy_name],
            ).fetchall()
    except Exception:
        return None, None

    backtest_sharpe = None
    paper_sharpe = None
    for name, value in rows:
        if name == "oos_sharpe_raw":
            backtest_sharpe = float(value)
        elif name == "tracking_ratio":
            # paper_sharpe = tracking_ratio * backtest_sharpe
            if backtest_sharpe is not None:
                paper_sharpe = float(value) * backtest_sharpe

    return backtest_sharpe, paper_sharpe


def _load_slippage_gap(strategy_name: str, obs_db: Path) -> float | None:
    """Return the most recent slippage gap (realised - modelled) / modelled, or None."""
    try:
        with duckdb.connect(str(obs_db), read_only=True) as con:
            row = con.execute(
                """
                SELECT value
                FROM metrics
                WHERE json_extract_string(tags, '$.strategy') = ?
                  AND name = 'slippage_realised_vs_modelled'
                ORDER BY ts DESC
                LIMIT 1
                """,
                [strategy_name],
            ).fetchone()
        return float(row[0]) if row else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Promotion report
# ---------------------------------------------------------------------------

def run_promotion_gate(
    store_path: Path | None = None,
    dry_run: bool | None = None,
) -> PromotionReport:
    """
    Run the full promotion gate across all strategies.

    Args:
        store_path:  path to the data store (obs.duckdb parent); defaults to settings.
        dry_run:     if True, log decisions but don't write state transitions.
                     Defaults to ``settings.promotion.dry_run``.

    Returns a ``PromotionReport`` summarizing every strategy evaluated and any errors.
    """
    settings = get_settings()
    store_path = store_path or settings.store_path
    obs_db = store_path / "obs.duckdb"
    fit_store = FitStore(store_path / "fits.duckdb")

    if dry_run is None:
        dry_run = settings.promotion.dry_run

    cfg = settings.promotion
    now = datetime.datetime.now(datetime.UTC)

    logger.info(
        "starting promotion gate run (dry_run=%s, obs_db=%s, min_live_days=%s, "
        "min_rolling_sharpe=%s, max_drawdown=%s, drift_limit=%s)",
        dry_run, str(obs_db), cfg.min_live_days, cfg.min_rolling_sharpe,
        cfg.max_drawdown, cfg.drift_limit,
    )

    # Discover all strategies that have ever produced metrics.
    try:
        with duckdb.connect(str(obs_db), read_only=True) as con:
            strategy_names = [
                r[0]
                for r in con.execute(
                    """
                    SELECT DISTINCT json_extract_string(tags, '$.strategy')
                    FROM metrics
                    WHERE json_extract_string(tags, '$.strategy') IS NOT NULL
                    """
                ).fetchall()
            ]
    except Exception as exc:
        logger.error("could not discover strategies from obs.duckdb: %s", exc)
        return PromotionReport(
            run_at=now,
            strategies_evaluated=0,
            transitions=[],
            errors=[f"duckdb error: {exc}"],
        )

    transitions: list[PromotionTransition] = []
    errors: list[str] = []

    for strategy_name in strategy_names:
        try:
            transition = _evaluate_strategy(strategy_name, cfg, obs_db)
            transitions.append(transition)

            # Log the decision.
            logger.info(
                "promotion gate decision for %s: %s -> %s (promoted=%s, retired=%s, notes=%s)",
                strategy_name, transition.from_state, transition.to_state,
                transition.promoted, transition.retired, transition.notes,
            )

            # Persist state change if not dry-run and a real transition occurred.
            if not dry_run and transition.from_state != transition.to_state:
                fit_store.set_strategy_state(
                    strategy_name=strategy_name,
                    lifecycle_state=transition.to_state,
                    promotion_decision={
                        "reasons": transition.reasons,
                        "details": transition.details,
                        "run_at": str(now),
                        "notes": transition.notes,
                    },
                    notes=transition.notes,
                )
                logger.info(
                    "state transition persisted to fits.duckdb: %s %s -> %s",
                    strategy_name, transition.from_state, transition.to_state,
                )

        except Exception as exc:
            msg = f"error evaluating {strategy_name}: {exc}"
            logger.error(msg, exc_info=True)
            errors.append(msg)

    promoted_count = sum(1 for t in transitions if t.promoted)
    retired_count = sum(1 for t in transitions if t.retired)

    logger.info(
        "promotion gate complete: %d strategies, %d promoted, %d retired, %d errors",
        len(transitions), promoted_count, retired_count, len(errors),
    )

    return PromotionReport(
        run_at=now,
        strategies_evaluated=len(transitions),
        transitions=transitions,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import structlog

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )

    report = run_promotion_gate()

    print(f"\n{'='*60}")
    print(f"  PROMOTION GATE REPORT  —  {report.run_at:%Y-%m-%d %H:%M UTC}")
    print(f"{'='*60}")
    print(f"  Strategies evaluated : {report.strategies_evaluated}")
    print(f"  Promoted to live     : {sum(1 for t in report.transitions if t.promoted)}")
    print(f"  Retired              : {sum(1 for t in report.transitions if t.retired)}")
    print(f"  Errors               : {len(report.errors)}")
    print(f"{'='*60}\n")

    for t in report.transitions:
        icon = "🚀" if t.promoted else ("🪦" if t.retired else "📄")
        print(f"  {icon} {t.strategy_name}")
        print(f"     {t.from_state} → {t.to_state}")
        print(f"     {t.notes}")
        print()

    if report.errors:
        print("ERRORS:")
        for e in report.errors:
            print(f"  ⚠️  {e}")

    # Exit code 1 if any error occurred.
    sys.exit(1 if report.errors else 0)


if __name__ == "__main__":
    main()
