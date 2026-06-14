# Hand-off — Expand the technical strategy library

> Audience: a coding agent (Aider/DeepSeek/Gemini) working **without** the original design
> conversation. This is a self-contained, executable contract. Do exactly what it says, verify with
> the one command in §7, and stop. Do **not** broaden scope beyond adding strategies + the feature
> primitives those strategies need.

---

## 0. What this project is (1 paragraph)

A systematic signal engine that runs many economically-motivated trading strategies as
**honestly-measured** experiments. The validation harness is the spine; strategies plug into it.
The one principle: **every reported number is out-of-sample, and a strategy with no real economic
reason to exist is a curve-fit.** Your job is to grow the *library* of strategies — not to touch
the harness, costs, execution, or orchestration.

Your task adds strategies to the **`technical` family only** (they need nothing but OHLCV price
data, which already exists). Do **not** add `fundamental` or `event` strategies — they need data
adapters that do not exist yet, and a strategy must never be registered before it has data to run.

---

## 1. The task

Add the strategies listed in **§5** to `signal_engine/strategies/library/`, one module per
strategy, each self-registering via the registry. Add a new feature primitive to
`signal_engine/features/numeric.py` **only** when a strategy in §5 says it needs one (§4 gives the
contract). When done, every check in §7 must be green. That is the whole job.

---

## 2. The interface you implement (do not change it)

Every strategy is a class satisfying this protocol (defined in
`signal_engine/strategies/base.py` — read it, do not edit it):

```python
class Strategy(Protocol):
    meta: StrategyMeta
    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame: ...
    def target_position(self, features: pl.DataFrame, params: dict) -> dict[str, float]: ...
```

- `StrategyMeta` fields: `name` (unique, snake_case), `thesis` (see §3), `asset_classes`
  (`["crypto"]`), `frequency` (`"1d"`), `params` (default param dict), `param_ranges` (the sweep
  grid — a dict of param-name → list of values).
- `features(data, as_of)`: compute the columns your `target_position` reads, for **every** value
  in `param_ranges` (so the harness's param sweep can pick any of them). **No lookahead** — see §4.
- `target_position(features, params)`: read the latest row per symbol, return
  `{symbol: weight}` with each weight in **[-1, 1]**. Return `{}` if the needed column is absent.

Register the class so the harness discovers it (registry in
`signal_engine/strategies/registry.py`):

```python
from signal_engine.strategies.registry import register

@register("technical")
class MyStrategy(Strategy):
    ...
```

`@register` instantiates the class once to read `meta.name`; duplicate names raise. The library is
auto-loaded via `signal_engine/strategies/library/__init__.py` — **add an import line there for
each new module** (that import is what triggers registration).

---

## 3. The thesis rule (enforced by a test — do not game it)

`meta.thesis` must be a **real, specific economic rationale** of at least ~80 characters: a risk
premium, a structural/microstructure quirk, or a behavioural bias, plus *why that produces a
tradeable edge and roughly at what horizon*. A generic sentence ("this indicator predicts price")
fails the spirit even if it passes the length check. The test `T-THESIS`
(`tests/test_m3_library.py::test_every_strategy_has_real_thesis`) checks length; **you** are
responsible for substance. A thesis is what later tells us a surviving result is signal, not luck.

---

## 4. The no-lookahead rule (enforced by a test — non-negotiable)

A feature at time *t* may use **only** rows with `timestamp_utc <= t`. This single rule, broken,
fakes most "great" backtests. Every primitive in `features/numeric.py` follows this shape:

```python
def calculate_<name>(df: pl.DataFrame, <params>, as_of: datetime.datetime) -> pl.DataFrame:
    filtered = _filtered_sorted(df, as_of)   # keeps only rows <= as_of, sorted ascending
    if filtered.is_empty():
        return filtered
    # Use ONLY trailing ops: .shift(k), .rolling_mean/.rolling_std/.rolling_max/.rolling_min.
    # NEVER a forward shift, a centred window, or .reverse(). Channel/extreme features that could
    # read the current bar's own value must .shift(1) first (see calculate_donchian_breakout).
    return filtered.with_columns(<expr>.alias("<column_name>"))
```

**If you add a new primitive, you MUST add its column to the parametrized list in**
`tests/test_m3_library.py::test_feature_no_lookahead` (the `@pytest.mark.parametrize` block). That
test proves the primitive is point-in-time safe by appending future bars and asserting the past
value is unchanged. A new primitive without that test row is incomplete.

### Existing primitives you can reuse (no new code needed)
- `calculate_momentum(df, lookback_days, as_of)` → `momentum_{n}d`
- `calculate_realized_volatility(df, window_days, as_of)` → `realized_vol_{n}d`
- `calculate_zscore(df, window_days, as_of)` → `zscore_{n}d`
- `calculate_donchian_breakout(df, window_days, as_of)` → `donchian_high_{n}d`, `donchian_low_{n}d`
- `calculate_rsi(df, window_days, as_of)` → `rsi_{n}d`
- `calculate_ma_crossover(df, fast_days, slow_days, as_of)` → `ma_cross_{f}_{s}`
- `calculate_vol_ratio(df, short_days, long_days, as_of)` → `vol_ratio_{s}_{l}`

---

## 5. Strategies to add

Build these in order. **Group A** reuses existing primitives only (do these first — lowest risk).
**Group B** each needs ONE new primitive (build the primitive per §4, then the strategy).

### Group A — reuse existing primitives

| name | primitive | rule (target_position) | thesis seed (expand to ≥80 chars, make it real) |
|------|-----------|------------------------|--------------------------------------------------|
| `dual_momentum` | `calculate_momentum` (two lookbacks, e.g. 30 & 90) | +1 only if BOTH lookback returns > 0; -1 if both < 0; else 0 | Requiring agreement across horizons filters whipsaw and isolates persistent under-reaction trends; single-horizon momentum trades noise that two horizons cancel. |
| `short_term_reversal` | `calculate_momentum` (short lookback 1–5d) | fade it: weight = -sign(short momentum), scaled | At 1–5 day horizons returns *reverse*: liquidity providers are compensated for absorbing order-flow imbalances, so very-recent moves overshoot and snap back — the opposite regime to multi-week momentum. |
| `vol_breakout` | `calculate_vol_ratio` + `calculate_momentum` | when `vol_ratio` > k (vol expanding), trade WITH the sign of recent momentum; else flat | Volatility expansion marks regime transitions where new information forces repricing; the initial move tends to continue as constrained participants adjust, so trading the direction of a vol breakout captures the early trend leg. |
| `donchian_position` | `calculate_donchian_breakout` | weight = where close sits in the channel, scaled to [-1,1]: `2*(close-low)/(high-low) - 1` | Position within an established range proxies trend pressure; persistent closes near the top reflect sustained demand that tends to continue before mean-reverting — a graded version of the binary breakout. |
| `ma_slope` | `calculate_ma_crossover` (one fast/slow pair) | sign of the spread but require it to exceed a small band to avoid chop | Trend persistence from gradual information diffusion; a sustained fast-over-slow spread beyond a deadband marks an established trend worth following while avoiding flat-market whipsaw. |
| `bollinger_breakout` | `calculate_zscore` (no new primitive) — HIGH threshold, trade WITH the move | when `zscore` > +k go +1 (upside breakout), < -k go -1; flat inside the band | At small deviations price mean-reverts, but a close *far* beyond the volatility band (large \|z\|) signals a genuine breakout on expanding range rather than noise — so beyond a high threshold you trade with the move, not against it. (Distinct from `mean_reversion`, which fades small z.) |

### Group B — each needs one new primitive (build per §4 first)

| name | NEW primitive to add | strategy rule | thesis seed |
|------|----------------------|---------------|-------------|
| `macd_trend` | `calculate_macd(df, fast, slow, signal, as_of)` → `macd_hist_{f}_{s}_{sig}` (EMA fast − EMA slow, minus its EMA signal line; use `.ewm_mean(span=...)`, trailing only) | sign of the MACD histogram | MACD histogram captures acceleration of trend, not just direction; a rising histogram reflects strengthening under-reaction flow, giving an earlier, smoother trend entry than a raw MA crossover. |
| `atr_channel` | `calculate_atr(df, window, as_of)` → `atr_{n}d` (rolling mean of true range, trailing) | breakout when close exceeds prior close + m·ATR (+1) or below prior close − m·ATR (−1) | Normalising breakouts by realised range (ATR) makes the signal comparable across volatility regimes, so the strategy takes consistent risk-adjusted breakout bets rather than being dominated by high-vol periods. |

> **`atr_channel` is a two-parameter strategy** — `window` (the ATR lookback) **and** `m` (the
> multiplier). The §6 template shows a single-param shape; for this one use
> `params={"window": 14, "m": 2.0}` and `param_ranges={"window": [10, 14, 20], "m": [1.5, 2.0, 3.0]}`.
> `features()` only needs to compute `atr_{n}d` for each `window` (m is not a feature, it's applied
> in `target_position`). In `target_position`, read both `window` and `m` from `params`, fetch
> `atr_{window}d` plus the prior close (`close` shifted one bar — already point-in-time in the
> filtered frame), and emit +1 / −1 / 0 per the rule. True range per bar =
> `max(high−low, |high−prev_close|, |low−prev_close|)`, all trailing.
>
> If a Group B primitive proves awkward, skip that one strategy and note it — do **not** invent a
> non-trailing or centred computation to force it. Correctness beats coverage.

---

## 6. Template — copy this shape exactly

This is the existing `signal_engine/strategies/library/mean_reversion.py`, annotated. Mirror it.

```python
"""<One-line description> — technical family."""

from __future__ import annotations

import datetime
from typing import Any

import polars as pl

from signal_engine.features.numeric import calculate_<primitive>
from signal_engine.strategies.base import Strategy, StrategyMeta
from signal_engine.strategies.registry import register


@register("technical")
class MyStrategy(Strategy):
    def __init__(self) -> None:
        self.meta = StrategyMeta(
            name="my_strategy",                 # unique, snake_case
            thesis=("... ≥80 chars, a real economic reason ..."),
            asset_classes=["crypto"],
            frequency="1d",
            params={"window": 20},              # defaults
            param_ranges={"window": [10, 20, 30]},  # the sweep grid
        )

    def features(self, data: pl.DataFrame, as_of: datetime.datetime) -> pl.DataFrame:
        for w in self.meta.param_ranges["window"]:   # compute for the WHOLE grid
            data = calculate_<primitive>(data, window_days=w, as_of=as_of)
        return data

    def target_position(self, features: pl.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        window = params.get("window", self.meta.params["window"])
        col = f"<column>_{window}d"
        if features.is_empty() or col not in features.columns:
            return {}
        latest = features.sort("timestamp_utc").group_by("symbol").last()
        targets: dict[str, float] = {}
        for row in latest.iter_rows(named=True):
            value = row[col]
            targets[row["symbol"]] = 0.0 if value is None else max(-1.0, min(1.0, <weight expr>))
        return targets
```

Then add to `signal_engine/strategies/library/__init__.py`:
```python
from signal_engine.strategies.library import my_strategy  # noqa: F401
```

---

## 7. Definition of done — run this, all must pass

```bash
uv run ruff check signal_engine/ tests/      # lint clean
uv run mypy signal_engine/                   # types clean
uv run pytest -q                             # ALL tests green (incl. T-THESIS, T-LIB-LOOK, T-LIB-RANGE)
```

`tests/test_m3_library.py` automatically covers every strategy you register (valid weights, real
thesis) and — once you add the parametrize row — every new primitive (no lookahead). You do **not**
need to write a bespoke test per strategy; you **do** need to add one parametrize row per new
feature primitive (§4).

Sanity-check that your strategies actually fire on real data (not all zeros):
```bash
uv run python -c "
import datetime
from signal_engine.data.store import read_ohlcv
from signal_engine.strategies import registry
registry.load_library()
df = read_ohlcv('BTC/USDT'); as_of = df['timestamp_utc'].max()
for n in registry.all_names('technical'):
    s = registry.get(n)
    print(n, s.target_position(s.features(df, as_of), s.meta.params))
"
```

---

## 8. Hard guardrails — violating any of these is a failed job

1. **Determinism boundary.** Do **not** import any LLM/agent/network client in
   `features/`, `strategies/`, `costs/`, `validation/`, `portfolio/`, `learning/`. These are pure
   deterministic code. (A CI test, `T-BND`, enforces this and will fail the build.)
2. **No lookahead.** Trailing operations only (§4). No forward shift, centred window, or `.reverse()`.
3. **Real theses.** No empty, generic, or placeholder theses (§3).
4. **Do not edit** the harness or fenced areas: `validation/`, `costs/`, `execution/`,
   `reconciliation/`, `scheduler/run_m1.py`, `signals/`, `portfolio/risk.py`,
   `learning/lifecycle.py`, `strategies/base.py`, `strategies/registry.py`. You only **add**
   strategy modules, **add** feature primitives + their test rows, and **add** import lines to
   `strategies/library/__init__.py`.
5. **Git:** never `git add -A`. Stage only the files you created/edited, explicitly.
6. **All commands run via `uv run`** (the project venv is mandatory).

If anything in this contract is ambiguous or a strategy can't be built correctly within these
rules, **stop and report** rather than guessing or working around a rule.
