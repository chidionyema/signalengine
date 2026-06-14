"""Locked final holdout (spec Part 6).

A final slice of history is carved off and NEVER seen during search/validation. It is
read exactly once, at the very end, and only in an explicit `--final-eval` run. Tuning on
it would silently leak the one piece of evidence kept for an honest final read.
"""

from __future__ import annotations

import polars as pl


def lock_holdout(df: pl.DataFrame, final_eval: bool, holdout_bars: int) -> pl.DataFrame:
    """Return the data the harness is allowed to use.

    When `final_eval` is False (the normal search/validation path) the trailing
    `holdout_bars` rows are withheld. When True (the explicit final read) the full
    series is returned. The input is assumed sorted ascending by time.
    """
    if final_eval:
        return df
    keep = max(0, len(df) - holdout_bars)
    return df.slice(0, keep)
