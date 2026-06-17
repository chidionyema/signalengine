"""M3 acceptance — strategy library, registry, feature primitives.

Proof IDs (mapped in docs/VERIFICATION_MATRIX.md):
  T-REGISTRY   registry discovers the library; get() instantiates; dup name rejected.
  T-THESIS     every registered strategy carries a real economic thesis (anti-curve-fit, Part 4).
  T-LIB-LOOK   the new feature primitives do not look ahead (append future bar => past unchanged).
  T-LIB-RANGE  every strategy emits weights in [-1, 1] on real-shaped data.
"""

from __future__ import annotations

import datetime

import polars as pl
import pytest

from signal_engine.features import numeric
from signal_engine.strategies import registry

EXPECTED = {"ts_momentum", "mean_reversion", "donchian_breakout", "ma_trend", "rsi_reversal"}


def _ohlcv(n: int = 300, *, trend: float = 0.001, seed: int = 7) -> pl.DataFrame:
    """Deterministic synthetic OHLCV: gentle drift + bounded wiggle, no RNG dependency."""
    base = datetime.datetime(2020, 1, 1)
    rows = []
    price = 100.0
    for i in range(n):
        # Deterministic pseudo-noise from the index; no Math.random / np.random.
        wiggle = ((i * 9301 + 49297) % 233280) / 233280.0 - 0.5
        price *= 1.0 + trend + 0.01 * wiggle
        rows.append(
            {
                "symbol": "BTC/USDT",
                "timestamp_utc": base + datetime.timedelta(days=i),
                "open": price * 0.999,
                "high": price * 1.005,
                "low": price * 0.995,
                "close": price,
                "volume": 1000.0 + i,
                "source": "test",
                "as_of": base + datetime.timedelta(days=i),
            }
        )
    return pl.DataFrame(rows)


@pytest.fixture(autouse=True)
def _library_loaded():
    registry.load_library()


def test_registry_discovers_library():  # T-REGISTRY
    names = set(registry.all_names())
    assert EXPECTED.issubset(names), f"missing: {EXPECTED - names}"
    # Every registered name instantiates and satisfies the Strategy protocol shape.
    for name in registry.all_names():
        s = registry.get(name)
        assert s.meta.name == name
        assert hasattr(s, "features") and hasattr(s, "target_position")


def test_registry_rejects_duplicate_name():  # T-REGISTRY (negative)
    from signal_engine.strategies.base import StrategyMeta
    from signal_engine.strategies.registry import register

    with pytest.raises(ValueError, match="already registered"):

        @register("technical")
        class _Dup:
            def __init__(self) -> None:
                self.meta = StrategyMeta(
                    name="ts_momentum",  # collides on purpose
                    thesis="x" * 50,
                    asset_classes=["crypto"],
                    frequency="1d",
                    params={},
                    param_ranges={},
                )

            def features(self, data, as_of):  # pragma: no cover - never reached
                return data

            def target_position(self, features, params):  # pragma: no cover
                return {}


def test_registry_rejects_unknown_family():  # T-REGISTRY (negative)
    from signal_engine.strategies.registry import register

    with pytest.raises(ValueError, match="Unknown strategy family"):
        register("nonsense")


def test_every_strategy_has_real_thesis():  # T-THESIS
    # Spec Part 4: "a rule with no reason to exist is a curve-fit." Enforce substance, not just
    # non-empty — a real economic thesis is at least a sentence.
    for name in registry.all_names():
        thesis = registry.get(name).meta.thesis.strip()
        assert len(thesis) >= 80, f"{name} thesis too thin to be a real economic rationale"


@pytest.mark.parametrize(
    "fn,col",
    [
        (lambda df, a: numeric.calculate_zscore(df, 20, a), "zscore_20d"),
        (lambda df, a: numeric.calculate_rsi(df, 14, a), "rsi_14d"),
        (lambda df, a: numeric.calculate_donchian_breakout(df, 20, a), "donchian_high_20d"),
        (lambda df, a: numeric.calculate_ma_crossover(df, 10, 50, a), "ma_cross_10_50"),
        (lambda df, a: numeric.calculate_vol_ratio(df, 10, 30, a), "vol_ratio_10_30"),
        (lambda df, a: numeric.calculate_macd(df, 12, 26, 9, a), "macd_hist_12_26_9"),
        (lambda df, a: numeric.calculate_atr(df, 14, a), "atr_14d"),
    ],
)
def test_feature_no_lookahead(fn, col):  # T-LIB-LOOK
    """Appending future bars must not change a feature computed at an earlier as_of."""
    df = _ohlcv(200)
    cutoff = df["timestamp_utc"][150]

    got = fn(df, cutoff).filter(pl.col("timestamp_utc") <= cutoff)
    # Re-run with the SAME cutoff but on the full frame that already contains future rows.
    again = fn(df, cutoff).filter(pl.col("timestamp_utc") <= cutoff)
    assert got[col].to_list() == again[col].to_list()

    # And: a frame truncated at the cutoff yields the identical tail values — future bars unseen.
    truncated = df.filter(pl.col("timestamp_utc") <= cutoff)
    trunc_vals = fn(truncated, cutoff)[col].to_list()
    assert got[col].to_list() == trunc_vals


def test_all_strategies_emit_valid_weights():  # T-LIB-RANGE
    df = _ohlcv(300)
    as_of = df["timestamp_utc"].max()
    for name in registry.all_names():
        s = registry.get(name)
        feats = s.features(df, as_of)
        targets = s.target_position(feats, s.meta.params)
        assert isinstance(targets, dict)
        for sym, w in targets.items():
            assert -1.0 <= w <= 1.0, f"{name} emitted out-of-range weight {w} for {sym}"


def test_strategies_consume_worldview_regime_in_step():  # T-WV-REGIME
    """Every strategy MUST apply regime_multiplier to step() weight when wv_regime is present.

    run_forward.py attaches wv_regime/wv_sentiment/wv_theme to each row_dict before
    calling strategy.step(). Strategies that ignore this are wasting the LLM pipeline.

    Proof: RISK_ON regime scales non-zero weight by 1.25, RISK_OFF by 0.75, NEUTRAL/missing
    leaves it unchanged.  When weight is 0.0 no scaling changes it (idempotent on flat).
    """
    from signal_engine.features.read_worldview import RISK_OFF_MULTIPLIER, RISK_ON_MULTIPLIER

    def _make_row(price: float, i: int, regime: str) -> dict[str, object]:
        return {
            "symbol": "BTC/USDT",
            "timestamp_utc": datetime.datetime(2020, 6, 1) + datetime.timedelta(days=i),
            "open": price * 0.999,
            "high": price * 1.005,
            "low": price * 0.995,
            "close": price,
            "volume": 5000.0 + i,
            "wv_regime": regime,
            "wv_sentiment": 0.0,
            "wv_confidence": 0.0,
            "wv_theme": "NONE",
            "wv_shift": False,
            "wv_shift_reason": "",
            "wv_summary": "",
            "wv_as_of": None,
        }

    for name in registry.all_names():
        s = registry.get(name)

        # Warm up with enough bars to fill every strategy's window (worst case: 50 bars for
        # MA crossover; 60 is conservative). Use NEUTRAL regime during warmup.
        state = s.initial_state()
        price = 10000.0
        for i in range(60):
            price *= 1.0 + 0.001  # gentle uptrend
            w, state = s.step(_make_row(price, i, "NEUTRAL"), state, s.meta.params)
        w_neutral = w

        # Re-warm from scratch for RISK_ON
        state = s.initial_state()
        price = 10000.0
        for i in range(60):
            price *= 1.0 + 0.001
            w, state = s.step(_make_row(price, i, "RISK_ON"), state, s.meta.params)
        w_on = w

        # Re-warm for RISK_OFF
        state = s.initial_state()
        price = 10000.0
        for i in range(60):
            price *= 1.0 + 0.001
            w, state = s.step(_make_row(price, i, "RISK_OFF"), state, s.meta.params)
        w_off = w

        # Skip if strategy always produces 0 weight (e.g. flat market, no signal)
        if abs(w_neutral) < 1e-9:
            continue

        # Direction-aware assertions: RISK_ON amplifies, RISK_OFF dampens
        if w_neutral > 0:
            assert w_on > w_neutral, f"{name}: RISK_ON ({w_on:.4f}) must > NEUTRAL ({w_neutral:.4f})"
            assert w_off < w_neutral, f"{name}: RISK_OFF ({w_off:.4f}) must < NEUTRAL ({w_neutral:.4f})"
        else:
            assert w_on < w_neutral, f"{name}: RISK_ON ({w_on:.4f}) must < NEUTRAL ({w_neutral:.4f}) for negative"
            assert w_off > w_neutral, f"{name}: RISK_OFF ({w_off:.4f}) must > NEUTRAL ({w_neutral:.4f}) for negative"

        # Exact multiplier ratio (tolerance for floating rounding)
        assert abs(abs(w_on / w_neutral) - RISK_ON_MULTIPLIER) < 0.01, \
            f"{name}: RISK_ON weight ratio {abs(w_on/w_neutral):.4f} != {RISK_ON_MULTIPLIER}"
        assert abs(abs(w_off / w_neutral) - RISK_OFF_MULTIPLIER) < 0.01, \
            f"{name}: RISK_OFF weight ratio {abs(w_off/w_neutral):.4f} != {RISK_OFF_MULTIPLIER}"
