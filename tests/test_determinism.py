"""T-DET — backtest reproducibility guard (spec Part 4, hard rule #1).

Two identical backtest runs must produce a byte-identical result hash. The backtest core
lands in M1; this test is scaffolded now (skipped) so the guard exists from day 0 and is
filled the moment the harness can run.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="M1: enable once validation/walkforward.py exists")
def test_backtest_is_deterministic() -> None:
    # from signal_engine.validation.walkforward import walk_forward
    # r1 = walk_forward(...); r2 = walk_forward(...)
    # assert result_hash(r1) == result_hash(r2)
    raise NotImplementedError
