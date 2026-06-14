"""The strategy library (spec Part 4) — importing this package registers every strategy.

Each module calls `@register(<family>)` at import time. `registry.load_library()` imports this
package to populate the registry. Add a new strategy by dropping a module here and importing it
below; the harness discovers it automatically — no orchestrator edit needed (this is the plug-in
pattern that M1 lacked).

Today only the `technical` family runs end to end: it needs nothing but OHLCV, which the crypto
ingestion already provides. The `fundamental` and `event` families are real spec families but
depend on the SEC EDGAR / FRED / news adapters (ingestion, later milestone); their strategies are
added here once that data lands, so a strategy is never registered before it has data to run on.
"""

from __future__ import annotations

from signal_engine.strategies.library import (
    breakout,  # noqa: F401
    ma_trend,  # noqa: F401
    mean_reversion,  # noqa: F401
    rsi_reversal,  # noqa: F401
)

# Technical family — runnable on OHLCV today.
from signal_engine.strategies.ts_momentum import TimeSeriesMomentum  # noqa: F401
