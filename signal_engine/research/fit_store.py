"""Persisted, content-addressed store of fitted model artifacts (DuckDB).

Mirrors the persistence style of `signal_engine/execution/oms.py`: a single DuckDB file with
a `CREATE TABLE IF NOT EXISTS` schema, short `duckdb.connect(...)` context blocks per operation.

The store is content-addressed: `fit_data_hash` produces a cheap deterministic signature of the
fit inputs so a re-fit on identical data can be skipped via `FitStore.has_fit`.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

if TYPE_CHECKING:
    import polars as pl

_FIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS fit_artifacts (
    strategy_name VARCHAR,
    params_json VARCHAR,
    weight DOUBLE,
    scope VARCHAR,
    as_of TIMESTAMP,
    data_hash VARCHAR
);
CREATE TABLE IF NOT EXISTS wf_results (
    strategy_name VARCHAR,
    params_json VARCHAR,
    data_hash VARCHAR,
    pooled_score DOUBLE,
    oos_returns_json VARCHAR
);
"""


@dataclasses.dataclass
class FittedModel:
    strategy_name: str
    params: dict[str, Any]
    weight: float
    scope: str
    as_of: datetime.datetime
    data_hash: str


def fit_data_hash(frames: dict[str, pl.DataFrame]) -> str:
    """Cheap deterministic content signature of fit inputs.

    Hashes the sorted ``(symbol, row_count, last_timestamp_iso, last_close)`` tuples with
    SHA-256 and returns the hex digest. Does not hash full frame contents.

    Assumes each frame has a timestamp-like column and a ``close`` column; the last row (by
    frame order) supplies the last timestamp and close. Empty frames contribute empty values.
    """
    parts: list[tuple[str, int, str, str]] = []
    for symbol in sorted(frames):
        frame = frames[symbol]
        row_count = frame.height
        if row_count == 0:
            parts.append((symbol, 0, "", ""))
            continue
        last = frame.row(-1, named=True)
        ts: Any = last.get(
            "timestamp_utc", last.get("timestamp", last.get("ts", last.get("date")))
        )
        last_ts_iso = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
        last_close = last.get("close")
        last_close_str = "" if last_close is None else repr(last_close)
        parts.append((symbol, row_count, last_ts_iso, last_close_str))

    digest = hashlib.sha256()
    for symbol, row_count, last_ts_iso, last_close_str in sorted(parts):
        digest.update(f"{symbol}\x1f{row_count}\x1f{last_ts_iso}\x1f{last_close_str}\x1e".encode())
    return digest.hexdigest()


class FitStore:
    """DuckDB-backed store of fitted model artifacts.

    Table ``fit_artifacts(strategy_name, params_json, weight, scope, as_of, data_hash)``.
    A "fit batch" is the set of rows sharing one ``as_of`` within a ``scope``.
    """

    def __init__(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = path
        with duckdb.connect(str(self._db)) as con:
            con.execute(_FIT_SCHEMA)

    def save(self, models: list[FittedModel]) -> None:
        """Persist a list of fitted models; params serialized as JSON."""
        if not models:
            return
        rows = [
            [
                m.strategy_name,
                json.dumps(m.params, sort_keys=True),
                float(m.weight),
                m.scope,
                m.as_of,
                m.data_hash,
            ]
            for m in models
        ]
        with duckdb.connect(str(self._db)) as con:
            con.executemany(
                "INSERT INTO fit_artifacts VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def scopes(self) -> list[str]:
        """Return all scope names present in the store, ordered alphabetically."""
        with duckdb.connect(str(self._db), read_only=True) as con:
            rows = con.execute(
                "SELECT DISTINCT scope FROM fit_artifacts ORDER BY scope"
            ).fetchall()
        return [r[0] for r in rows]

    def latest(
        self,
        *,
        scope: str,
        as_of: datetime.datetime | None = None,
    ) -> list[FittedModel]:
        """Most-recent fit batch for ``scope`` with fit ``as_of`` <= given ``as_of``.

        If ``as_of`` is None, returns the overall latest batch for the scope. Returns an empty
        list if no matching batch exists.
        """
        # NOTE: DuckDB's parameterised queries (? binding) on this file are ~160x slower
        # than f-string literals. Scope values are codebase-controlled, not user input,
        # so embedding them directly is safe.
        scope_lit = scope.replace("'", "''")
        with duckdb.connect(str(self._db), read_only=True) as con:
            if as_of is None:
                target = con.execute(
                    f"SELECT max(as_of) FROM fit_artifacts WHERE scope = '{scope_lit}'"
                ).fetchone()
            else:
                # DuckDB is ~1000x slower with datetime parameters than string
                # literals on this file; convert datetime to ISO string.
                as_of_str = (
                    as_of.isoformat()
                    if isinstance(as_of, datetime.datetime)
                    else str(as_of)
                )
                target = con.execute(
                    f"SELECT max(as_of) FROM fit_artifacts WHERE scope = '{scope_lit}'"
                    f" AND as_of <= '{as_of_str}'"
                ).fetchone()

            if target is None or target[0] is None:
                return []
            batch_as_of = target[0]

            # Convert datetime to string literal for the second query too
            batch_str = (
                batch_as_of.isoformat()
                if isinstance(batch_as_of, datetime.datetime)
                else str(batch_as_of)
            )
            rows = con.execute(
                f"""
                SELECT strategy_name, params_json, weight, scope, as_of, data_hash
                FROM fit_artifacts
                WHERE scope = '{scope_lit}' AND as_of = '{batch_str}'
                """
            ).fetchall()

        return [
            FittedModel(
                strategy_name=row[0],
                params=json.loads(row[1]),
                weight=float(row[2]),
                scope=row[3],
                as_of=row[4],
                data_hash=row[5],
            )
            for row in rows
        ]

    def get_by_hash(self, *, data_hash: str, scope: str) -> list[FittedModel]:
        """Return the fit batch whose inputs have content hash ``data_hash`` within ``scope``.

        This is the content-addressed retrieval that backs ``fit_pooled``'s skip: identical
        inputs (same hash) reuse the stored batch regardless of the *current* as_of, and the
        returned batch carries its ORIGINAL as_of — no lookahead, and never a wrong newer batch
        (the bug when retrieval used ``latest(scope)``, which ignores the hash). If the same hash
        was somehow stored at multiple as_ofs, the earliest (canonical) batch wins.
        """
        with duckdb.connect(str(self._db), read_only=True) as con:
            target = con.execute(
                "SELECT min(as_of) FROM fit_artifacts WHERE scope = ? AND data_hash = ?",
                [scope, data_hash],
            ).fetchone()
            if target is None or target[0] is None:
                return []
            batch_as_of = target[0]
            rows = con.execute(
                """
                SELECT strategy_name, params_json, weight, scope, as_of, data_hash
                FROM fit_artifacts
                WHERE scope = ? AND data_hash = ? AND as_of = ?
                """,
                [scope, data_hash, batch_as_of],
            ).fetchall()

        return [
            FittedModel(
                strategy_name=row[0],
                params=json.loads(row[1]),
                weight=float(row[2]),
                scope=row[3],
                as_of=row[4],
                data_hash=row[5],
            )
            for row in rows
        ]

    def has_fit(self, *, data_hash: str, as_of: datetime.datetime) -> bool:
        """Content-addressed skip check: True if a batch with both ``data_hash``
        and ``as_of`` exists.

        M2 fix: both the content hash AND the as_of cutoff must match. Previously only the hash
        was checked, so ``store.latest(scope)`` could return a newer-as_of batch with a different
        (or absent) hash — a latent lookahead in a reused store.
        """
        with duckdb.connect(str(self._db)) as con:
            row = con.execute(
                "SELECT 1 FROM fit_artifacts WHERE data_hash = ? AND as_of = ? LIMIT 1",
                [data_hash, as_of],
            ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Strategy lifecycle state (Phase 3: promotion gate integration)
    # ------------------------------------------------------------------

    def get_strategy_state(self, strategy_name: str) -> dict[str, Any] | None:
        """Return the current lifecycle/ramp state for a strategy, or None if unknown."""
        with duckdb.connect(str(self._db), read_only=True) as con:
            try:
                row = con.execute(
                    """
                    SELECT lifecycle_state, ramp_state, promotion_decision_json,
                           updated_at, notes
                    FROM strategy_state
                    WHERE strategy_name = ?
                    """,
                    [strategy_name],
                ).fetchone()
            except duckdb.CatalogException:
                return None
        if row is None:
            return None
        return {
            "lifecycle_state": row[0],
            "ramp_state": row[1],
            "promotion_decision": json.loads(row[2]) if row[2] else None,
            "updated_at": row[3],
            "notes": row[4],
        }

    def get_all_strategy_states(self) -> dict[str, dict[str, Any]]:
        """Return the full strategy state map: ``{strategy_name: state_dict}``."""
        with duckdb.connect(str(self._db), read_only=True) as con:
            try:
                rows = con.execute(
                    """
                    SELECT strategy_name, lifecycle_state, ramp_state,
                           promotion_decision_json, updated_at, notes
                    FROM strategy_state
                    """,
                ).fetchall()
            except duckdb.CatalogException:
                return {}
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            out[str(row[0])] = {
                "lifecycle_state": row[1],
                "ramp_state": row[2],
                "promotion_decision": json.loads(row[3]) if row[3] else None,
                "updated_at": row[4],
                "notes": row[5],
            }
        return out

    def set_strategy_state(
        self,
        strategy_name: str,
        lifecycle_state: str,
        ramp_state: str | None = None,
        promotion_decision: dict[str, Any] | None = None,
        notes: str = "",
    ) -> None:
        """Write or upsert a strategy's lifecycle state.

        Used exclusively by the promotion gate to record state transitions.
        ``lifecycle_state`` is one of: candidate / backtest_validated /
        paper_forward / live_signal / retired.
        """
        decision_json = (
            json.dumps(promotion_decision, sort_keys=True)
            if promotion_decision
            else None
        )
        now = datetime.datetime.now(datetime.UTC)
        with duckdb.connect(str(self._db)) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS strategy_state (
                    strategy_name VARCHAR PRIMARY KEY,
                    lifecycle_state VARCHAR,
                    ramp_state VARCHAR,
                    promotion_decision_json VARCHAR,
                    updated_at TIMESTAMP,
                    notes VARCHAR
                )
                """
            )
            con.execute(
                """
                INSERT INTO strategy_state
                    (strategy_name, lifecycle_state, ramp_state,
                     promotion_decision_json, updated_at, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (strategy_name) DO UPDATE SET
                    lifecycle_state        = excluded.lifecycle_state,
                    ramp_state           = excluded.ramp_state,
                    promotion_decision_json = excluded.promotion_decision_json,
                    updated_at           = excluded.updated_at,
                    notes                = excluded.notes
                """,
                [strategy_name, lifecycle_state, ramp_state, decision_json, now, notes],
            )

    def save_wf_result(
        self,
        strategy_name: str,
        params: dict[str, Any],
        data_hash: str,
        pooled_score: float,
        oos_returns_by_symbol: dict[str, list[float]],
    ) -> None:
        """Persist a single walk-forward evaluation result (Tier 4)."""
        with duckdb.connect(str(self._db)) as con:
            con.execute(
                "INSERT INTO wf_results VALUES (?, ?, ?, ?, ?)",
                [
                    strategy_name,
                    json.dumps(params, sort_keys=True),
                    data_hash,
                    float(pooled_score),
                    json.dumps(oos_returns_by_symbol),
                ],
            )

    def get_wf_result(
        self,
        strategy_name: str,
        params: dict[str, Any],
        data_hash: str,
    ) -> tuple[float, dict[str, list[float]]] | None:
        """Retrieve a cached walk-forward result (Tier 4)."""
        with duckdb.connect(str(self._db), read_only=True) as con:
            try:
                row = con.execute(
                    """
                    SELECT pooled_score, oos_returns_json
                    FROM wf_results
                    WHERE strategy_name = ? AND params_json = ? AND data_hash = ?
                    LIMIT 1
                    """,
                    [strategy_name, json.dumps(params, sort_keys=True), data_hash],
                ).fetchone()
                if row:
                    return float(row[0]), json.loads(row[1])
            except duckdb.CatalogException:
                pass
        return None
