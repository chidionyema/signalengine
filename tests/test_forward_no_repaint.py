"""RC1 regression: the forward loop must not re-trade a repeated bar.

The stale-bar fallback in ForwardRunner.tick() re-selects the most recent
closed bar on every cycle when no new bar has arrived. Order placement is
gated on ``new_bar`` — a strictly-newer-than-last_tick check — so the engine
marks-to-market but does NOT emit a fresh cost-bearing order against a bar it
already processed.

The comparison normalises both operands through ``_to_naive_utc`` because bar
timestamps arrive in two spellings (tz-aware UTC from the fallback path,
tz-naive from DuckDB/Polars). Comparing them raw raises TypeError; this test
locks the normalisation and the resulting new-bar decision.
"""

import datetime

from signal_engine.scheduler.run_forward import _to_naive_utc


def _new_bar(next_ts, last_tick):
    """Mirror the gate expression in ForwardRunner.tick()."""
    return next_ts is not None and (
        last_tick is None or _to_naive_utc(next_ts) > _to_naive_utc(last_tick)
    )


def test_to_naive_utc_strips_tzinfo():
    aware = datetime.datetime(2024, 6, 14, 12, 0, tzinfo=datetime.UTC)
    assert _to_naive_utc(aware) == datetime.datetime(2024, 6, 14, 12, 0)
    assert _to_naive_utc(aware).tzinfo is None


def test_to_naive_utc_converts_offset_to_utc():
    bst = datetime.datetime(
        2024, 6, 14, 13, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=1))
    )
    assert _to_naive_utc(bst) == datetime.datetime(2024, 6, 14, 12, 0)


def test_to_naive_utc_passthrough_naive_and_none():
    naive = datetime.datetime(2024, 6, 14, 12, 0)
    assert _to_naive_utc(naive) == naive
    assert _to_naive_utc(None) is None


def test_first_bar_is_new():
    assert _new_bar(datetime.datetime(2024, 6, 14, 12, 0), None) is True


def test_repeated_bar_mixed_tz_is_not_new():
    # last_tick was stored tz-aware (fallback path); next_ts comes back naive
    # (DuckDB read). Same instant -> must NOT be treated as a new bar.
    last = datetime.datetime(2024, 6, 14, 12, 0, tzinfo=datetime.UTC)
    nxt = datetime.datetime(2024, 6, 14, 12, 0)
    assert _new_bar(nxt, last) is False


def test_strictly_newer_bar_is_new():
    last = datetime.datetime(2024, 6, 14, 12, 0)
    nxt = datetime.datetime(2024, 6, 14, 13, 0, tzinfo=datetime.UTC)
    assert _new_bar(nxt, last) is True
