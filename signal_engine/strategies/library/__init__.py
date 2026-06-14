"""Strategy library — importing a module triggers its @register side effect.

All technical-family strategies self-register on import. Add new modules here so the
registry's `load_library()` discovers them.
"""

from signal_engine.strategies.library import (  # noqa: F401
    atr_channel,
    bollinger_breakout,
    donchian_breakout,
    donchian_position,
    dual_momentum,
    macd_trend,
    ma_slope,
    ma_trend,
    mean_reversion,
    rsi_reversal,
    short_term_reversal,
    vol_breakout,
)
