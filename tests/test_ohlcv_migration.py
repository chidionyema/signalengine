"""RC3: consolidate the legacy OHLCV layout into the timeframe-partitioned one.

A legacy file lives at symbol={s}/data.parquet; the canonical layout is
symbol={s}/timeframe={tf}/data.parquet. migrate_ohlcv_partitions moves each
legacy file into the partition for ITS OWN inferred timeframe, so a symbol that
already has live 1h bars plus a stale daily history file ends up with both
timeframe=1h/ and timeframe=1d/ — no orphan left one level up. The move is
non-destructive: a true same-timeframe collision is left in place, never
overwritten.
"""

import datetime

import polars as pl

from signal_engine.data.store import migrate_ohlcv_partitions


def _write(path, start, step, n, base=100.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        ts = start + step * i
        rows.append(
            {
                "symbol": "X",
                "timestamp_utc": ts,
                "open": base + i,
                "high": base + i + 1,
                "low": base + i - 1,
                "close": base + i,
                "volume": 1.0,
                "source": "test",
                "as_of": ts,
            }
        )
    pl.DataFrame(rows).write_parquet(str(path))


def _ac(store):
    return store / "ohlcv" / "asset_class=crypto"


def test_legacy_only_symbol_is_moved_to_inferred_timeframe(tmp_path):
    sym = _ac(tmp_path) / "symbol=BTC-USDT"
    legacy = sym / "data.parquet"
    _write(legacy, datetime.datetime(2024, 1, 1), datetime.timedelta(days=1), 10)

    moved = migrate_ohlcv_partitions(tmp_path)

    assert moved == 1
    assert not legacy.exists()
    assert (sym / "timeframe=1d" / "data.parquet").exists()


def test_legacy_daily_coexists_with_live_hourly(tmp_path):
    sym = _ac(tmp_path) / "symbol=BTC-USDT"
    # live hourly partition already present
    _write(sym / "timeframe=1h" / "data.parquet",
           datetime.datetime(2024, 6, 1), datetime.timedelta(hours=1), 9)
    # stale daily history one level up
    _write(sym / "data.parquet",
           datetime.datetime(2024, 1, 1), datetime.timedelta(days=1), 30)

    moved = migrate_ohlcv_partitions(tmp_path)

    assert moved == 1
    assert not (sym / "data.parquet").exists()            # orphan consolidated
    assert (sym / "timeframe=1d" / "data.parquet").exists()  # daily -> 1d
    assert (sym / "timeframe=1h" / "data.parquet").exists()  # live 1h untouched


def test_idempotent_second_run_moves_nothing(tmp_path):
    sym = _ac(tmp_path) / "symbol=BTC-USDT"
    _write(sym / "data.parquet",
           datetime.datetime(2024, 1, 1), datetime.timedelta(days=1), 10)

    assert migrate_ohlcv_partitions(tmp_path) == 1
    assert migrate_ohlcv_partitions(tmp_path) == 0


def test_same_timeframe_collision_left_in_place(tmp_path):
    sym = _ac(tmp_path) / "symbol=BTC-USDT"
    # existing 1h partition AND a legacy file that also infers to 1h -> conflict
    _write(sym / "timeframe=1h" / "data.parquet",
           datetime.datetime(2024, 6, 1), datetime.timedelta(hours=1), 9)
    _write(sym / "data.parquet",
           datetime.datetime(2024, 5, 1), datetime.timedelta(hours=1), 9)

    moved = migrate_ohlcv_partitions(tmp_path)

    assert moved == 0
    assert (sym / "data.parquet").exists()  # left for manual review, not overwritten
