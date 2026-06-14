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
        ts: Any = last.get("timestamp", last.get("ts", last.get("date")))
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

    def __init__(self, path: Path) -> None:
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
        with duckdb.connect(str(self._db)) as con:
            if as_of is None:
                target = con.execute(
                    "SELECT max(as_of) FROM fit_artifacts WHERE scope = ?",
                    [scope],
                ).fetchone()
            else:
                target = con.execute(
                    "SELECT max(as_of) FROM fit_artifacts WHERE scope = ? AND as_of <= ?",
                    [scope, as_of],
                ).fetchone()

            if target is None or target[0] is None:
                return []
            batch_as_of = target[0]

            rows = con.execute(
                """
                SELECT strategy_name, params_json, weight, scope, as_of, data_hash
                FROM fit_artifacts
                WHERE scope = ? AND as_of = ?
                """,
                [scope, batch_as_of],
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

    def has_fit(self, *, data_hash: str) -> bool:
        """Content-addressed skip check: True if any artifact with ``data_hash`` exists."""
        with duckdb.connect(str(self._db)) as con:
            row = con.execute(
                "SELECT 1 FROM fit_artifacts WHERE data_hash = ? LIMIT 1",
                [data_hash],
            ).fetchone()
        return row is not None
