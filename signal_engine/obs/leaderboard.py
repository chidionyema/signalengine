"""Leaderboard logic to rank and track strategy performance (Incubator, Phase 2).

Aggregates per-strategy metrics from obs.duckdb to rank strategies by OOS Sharpe,
total return, and max drawdown. Reads from the append-only metrics table written
by MetricsSink so the dashboard always reflects the latest live/paper evidence.

Data pipeline:
  run_paper  ->  MetricsSink.record(run_id, ts, "equity", equity, strategy=..., instrument=...)
  run_m1     ->  MetricsSink.record(run_id, ts, "equity", equity, strategy=..., instrument=...)
  Leaderboard ->  groups equity series by strategy tag, computes OOS metrics
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl

# Default matches the system's 365.25 annualisation (metrics.py / promotion_gate.py).
_ANN_FACTOR: float = float(np.sqrt(365.25))


def _compute_oos_metrics(
    equity_series: pl.Series,
    ann_factor: float = _ANN_FACTOR,
) -> dict[str, Any]:
    """Compute Return / Sharpe / MaxDD / Hit Rate / Win Rate from an equity series.

    All metrics are computed from the equity series itself so callers (dashboard,
    promotion gate, API) get consistent numbers without re-implementing the logic.
    """
    n = equity_series.len()
    if n < 2:
        return {
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "hit_rate": 0.0,
            "n_bars": n,
        }
    # Cast to Float64 so arithmetic is unambiguous for mypy.
    eq: pl.Series = equity_series.cast(pl.Float64)
    start_eq: float = float(eq[0])  # type: ignore[arg-type]
    end_eq: float = float(eq[-1])  # type: ignore[arg-type]
    total_return: float = (end_eq / start_eq) - 1.0 if start_eq != 0 else 0.0

    rets = eq.pct_change().drop_nulls()
    # Guard len FIRST — std() of 1-bar returns None and float(None) crashes.
    if len(rets) < 2:
        sharpe = 0.0
    else:
        std_val = float(rets.std())  # type: ignore[arg-type]
        sharpe = 0.0 if std_val == 0 else float(rets.mean()) / std_val * ann_factor  # type: ignore[arg-type]

    # Max drawdown: cumulative maximum -> drawdown series -> minimum.
    cum_max = eq.cum_max()
    dd = (eq / cum_max) - 1.0
    max_dd = float(dd.min())  # type: ignore[arg-type]

    hit_rate = float((rets > 0).mean())  # type: ignore[arg-type]

    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "hit_rate": hit_rate,
        "n_bars": n,
    }


class Leaderboard:
    """Aggregates metrics from obs.duckdb to rank strategies."""

    # Annualisation constant -- must match validation.metrics.ANN_FACTOR convention (sqrt(365.25)).
    _ANN: float = float(np.sqrt(365.25))

    def __init__(self, db_path: Path) -> None:
        self._db = db_path

    # ------------------------------------------------------------------
    # Query helpers (used by dashboard, promotion gate, and API).
    # ------------------------------------------------------------------

    def _equity_df(self) -> pl.DataFrame:
        """Raw equity rows from the metrics table, with strategy tag parsed."""
        if not self._db.exists():
            return pl.DataFrame()

        try:
            with duckdb.connect(str(self._db), read_only=True) as con:
                result = con.execute(
                    """
                    SELECT
                        ts,
                        value AS equity,
                        strategy,
                        instrument,
                        run_id,
                        name
                    FROM (
                        SELECT
                            ts,
                            value,
                            json_extract_string(tags, '$.strategy') AS strategy,
                            json_extract_string(tags, '$.instrument') AS instrument,
                            run_id,
                            name
                        FROM metrics
                        WHERE
                            name IN ('equity', 'oos_sharpe_raw', 'oos_sharpe_deflated',
                                     'cpcv_sharpe', 'promoted', 'spa_pvalue')
                    )
                    WHERE strategy IS NOT NULL
                    ORDER BY ts ASC
                    """
                ).pl()
                # .pl() may return LazyFrame in some duckdb-polars versions.
                return result.collect() if hasattr(result, "collect") else result
        except Exception:
            return pl.DataFrame()

    def get_rankings(
        self,
        strategy_filter: str | None = None,
        instrument_filter: str | None = None,
    ) -> pl.DataFrame:
        """Calculate Sharpe, Return, and MaxDD per strategy from the metrics table.

        Args:
            strategy_filter: restrict to a named strategy (e.g. "ts_momentum").
            instrument_filter: restrict to a named instrument (e.g. "BTC/USDT").

        Returns a DataFrame sorted by Sharpe descending. Columns:
            Strategy, Instrument, Return, Sharpe, MaxDD, Hit Rate, Days Active, Status
        """
        df = self._equity_df()
        if df.is_empty():
            return pl.DataFrame(
                schema=[
                    "Strategy", "Instrument", "Return", "Sharpe",
                    "MaxDD", "Hit Rate", "Days Active", "Status",
                ]
            )

        # Optionally filter
        if strategy_filter:
            df = df.filter(pl.col("strategy") == strategy_filter)
        if instrument_filter:
            df = df.filter(pl.col("instrument") == instrument_filter)

        if df.is_empty():
            return pl.DataFrame()

        # Also pull the latest per-strategy scalar metrics (sharpe, promoted, etc.)
        scalars = (
            df.filter(pl.col("name") == "oos_sharpe_raw")
            .group_by(["strategy", "instrument"])
            .agg(
                # _equity_df aliases the metrics `value` column to `equity` for ALL
                # name rows, so the scalar's value lives in the `equity` column here.
                pl.col("equity").last().alias("oos_sharpe_raw"),
                pl.col("ts").max().alias("last_updated"),
            )
        )

        # Per-(strategy, instrument) equity series aggregation
        rankings: list[dict[str, Any]] = []
        for (strat, instr), group in df.group_by(["strategy", "instrument"]):
            # FIX: _equity_df returns rows with name IN (equity, oos_sharpe_raw, ...)
            # all aliased to the value AS equity column. We must filter to equity-only
            # rows before computing metrics — otherwise Sharpe values, promoted flags, and
            # p-values are fed into return/Sharpe/MaxDD math (contamination bug).
            equity_rows = group.filter(pl.col("name") == "equity").sort("ts")
            if equity_rows.is_empty():
                continue
            equity = equity_rows["equity"]
            metrics = _compute_oos_metrics(equity)

            # Get the latest promoted / oos_sharpe row for status.
            strat_instr = scalars.filter(
                (pl.col("strategy") == strat) & (pl.col("instrument") == instr)
            )
            oos_sharpe = (
                float(strat_instr["oos_sharpe_raw"][0])  # type: ignore[arg-type]
                if not strat_instr.is_empty()
                else metrics["sharpe"]
            )

            # Status: promoted if the backtest promotion gate passed.
            status = "experimental"
            if not strat_instr.is_empty():
                promoted_rows = df.filter(
                    (pl.col("strategy") == strat)
                    & (pl.col("name") == "promoted")
                    & (pl.col("instrument") == instr)
                )
                if not promoted_rows.is_empty():
                    # `value` is aliased to `equity` in _equity_df (see scalars agg above).
                    promoted_val = float(promoted_rows["equity"][-1])  # type: ignore[arg-type]
                    status = "paper_forward" if promoted_val == 1.0 else "experimental"

            rankings.append({
                "Strategy": strat,
                "Instrument": instr,
                "Return": metrics["total_return"],
                "Sharpe": metrics["sharpe"],
                "MaxDD": metrics["max_drawdown"],
                "Hit Rate": metrics["hit_rate"],
                "Days Active": metrics["n_bars"],
                "Status": status,
                # Internal: per-observation Sharpe for DSR
                "_oos_sharpe_raw": oos_sharpe,
            })

        result = pl.DataFrame(rankings)
        if result.is_empty():
            return result
        return result.sort("Sharpe", descending=True)

    def get_equity_curves(self) -> pl.DataFrame:
        """Return a pivoted table of equity curves for plotting.

        Returns columns: ts, <strategy>_<instrument> per strategy-instrument pair.
        """
        df = self._equity_df()
        if df.is_empty():
            return pl.DataFrame()

        try:
            # Pivot: one column per (strategy, instrument) pair.
            pivoted = df.pivot(
                values="equity",
                index="ts",
                on=["strategy", "instrument"],
                aggregate_function="first",
            )
            return pivoted.sort("ts")
        except Exception:
            return pl.DataFrame()

    def get_strategy_detail(self, strategy_name: str) -> dict[str, Any]:
        """Return a detail dict for one strategy: equity series, latest metrics, parameters.

        Used by the dashboard drill-down panel.
        """
        df = self._equity_df()
        if df.is_empty():
            return {}

        strat_df = df.filter(pl.col("strategy") == strategy_name)
        if strat_df.is_empty():
            return {}

        instruments = strat_df["instrument"].unique().to_list()
        curves: dict[str, pl.Series] = {}
        for instr in instruments:
            instr_df = (
                strat_df.filter(pl.col("instrument") == instr)
                .sort("ts")
            )
            key = f"{strategy_name}_{instr}"
            curves[key] = instr_df["equity"]
            # Also store the timestamp series (used by the dashboard chart).
            if "ts" not in curves:
                curves["ts"] = instr_df["ts"]

        # Aggregate metrics across instruments (mean of per-instrument metrics).
        ranks = self.get_rankings(strategy_filter=strategy_name)
        if not ranks.is_empty():
            metrics = {
                k: float(ranks[k].mean())  # type: ignore[arg-type]
                for k in ["Return", "Sharpe", "MaxDD", "Hit Rate"]
            }
        else:
            metrics = {k: 0.0 for k in ["Return", "Sharpe", "MaxDD", "Hit Rate"]}

        # Latest run_id for provenance.
        latest_run: str = (
            str(strat_df.sort("ts", descending=True)["run_id"][0])  # type: ignore[arg-type]
            if not strat_df.is_empty()
            else ""
        )

        return {
            "strategy": strategy_name,
            "instruments": instruments,
            "metrics": metrics,
            "latest_run_id": latest_run,
            "curves": curves,
        }

    def get_trades(
        self,
        strategy_name: str | None = None,
        instrument: str | None = None,
        limit: int = 50,
    ) -> pl.DataFrame:
        """Return the most recent trade signals from the OMS ledger (oms.duckdb).

        Columns: ts, client_order_id, symbol, side, notional, status, strategy, run_id.
        """
        oms_db = self._db.parent / "oms.duckdb"
        if not oms_db.exists():
            return pl.DataFrame()

        query = """
            SELECT
                ts,
                client_order_id,
                symbol,
                side,
                notional,
                status,
                run_id
            FROM oms_ledger
            WHERE 1=1
        """
        params: list[str] = []
        if strategy_name:
            query += " AND json_extract_string(run_id, '$.strategy') = ?"
            params.append(strategy_name)
        if instrument:
            query += " AND symbol = ?"
            params.append(instrument)
        query += " ORDER BY ts DESC LIMIT ?"
        params.append(str(limit))

        try:
            with duckdb.connect(str(oms_db), read_only=True) as con:
                return con.execute(query, params).fetchdf()
        except Exception:
            return pl.DataFrame()

    def get_benchmark(self, symbol: str = "BTC/USDT") -> pl.Series | None:
        """Return the buy-and-hold equity curve for the given symbol.

        Computed from the stored OHLCV bars -- no separate benchmark table needed.
        """
        from signal_engine.data.store import read_ohlcv

        try:
            df = read_ohlcv(symbol)
            if df.is_empty() or "close" not in df.columns:
                return None
            close: pl.Series = df["close"]
            # Cumulative return starting at 1.0.
            rets: pl.Series = close / float(close[0]) - 1.0  # type: ignore[arg-type]
            return rets
        except Exception:
            return None
