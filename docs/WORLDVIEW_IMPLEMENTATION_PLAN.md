# Worldview Implementation Plan

## Diagnosis: What Exists vs. What the Spec Demands

| Spec Requirement | Current State | Gap |
|---|---|---|
| Theme + narrative_shift per symbol | `llm_sentiment` scalar only | **Major** |
| Macro regime per scope | None | **Major** |
| Rolling summary paragraph (O(1) token cost) | None | **Major** |
| Tiered models: Haiku/Flash (hourly) vs Sonnet/4o (weekly) | Single `settings.llm.model` | **Moderate** |
| Strategies react to worldview state | Strategies receive `llm_sentiment` scalar only | **Major** |
| Worldview DuckDB table (worldview_state) | None | **Major** |
| worldview_builder.py (async) | None | **Major** |
| run_forward reads worldview, never calls LLM | run_forward calls `calculate_llm_sentiment` | **Minor** |

## Proposed Architecture

### 1. DuckDB Schema: `llm_features.duckdb`

Three tables, all idempotent (INSERT OR IGNORE / last-write-wins):

```sql
-- Hourly worldview: one row per (symbol, as_of). Keyed by (symbol, as_of).
CREATE TABLE worldview_state (
    symbol       VARCHAR,
    as_of        TIMESTAMP,   -- the bar this worldview is visible at
    sentiment    DOUBLE,      -- [-1, 1]
    confidence   DOUBLE,      -- [0, 1]
    theme        VARCHAR,     -- e.g. "AI_BOOM", "REGULATORY_FEAR", "RATE_HIKE", "NONE"
    narrative_shift BOOLEAN,  -- True if this news breaks the prior historic narrative
    macro_regime VARCHAR,     -- e.g. "RISK_ON", "RISK_OFF", "NEUTRAL" (from macro builder)
    model        VARCHAR,     -- which model produced this row
    summary_dense TEXT,        -- rolling dense paragraph (updated by weekly deep synthesis)
    updated_at   TIMESTAMP,
    PRIMARY KEY (symbol, as_of)
);

-- Wide-format sentiment timeseries (keeps llm_features table, renamed for clarity)
CREATE TABLE llm_sentiment_cache (
    symbol        VARCHAR,
    timestamp_utc TIMESTAMP,
    feature_name  VARCHAR,
    as_of         TIMESTAMP,
    model         VARCHAR,
    value         DOUBLE,
    confidence    DOUBLE,
    data_hash     VARCHAR,
    ts            TIMESTAMP,
    PRIMARY KEY (symbol, timestamp_utc, feature_name, as_of)
);
```

**Design decision: two separate tables**
- `llm_sentiment_cache` = the existing `llm_features` table (symbol-level, per-bar, point-in-time)
- `worldview_state` = new macro/symbolic worldview table (symbol-level, per-bar, structured)

This keeps the numeric cache path (`calculate_llm_sentiment`) unchanged while adding the worldview layer on top.

---

### 2. Rolling Summary Paragraph

Stored as `summary_dense TEXT` in `worldview_state` for the most-recent row per symbol.

**Update logic (in worldview_builder):**
- After each hourly worldview run, append a 1-line digest of new headlines to a rolling list (max 30 items)
- After every 10 hourly runs (~once per market day), call the LLM to compress the 30-item list into a fresh dense paragraph
- On weekly deep synthesis, produce a new dense paragraph from scratch using the prior dense paragraph + latest items

**Token budget per update:**
- Rolling list: 30 headlines × ~15 tokens = ~450 tokens (storage only, no LLM context)
- Dense paragraph: ~200 tokens
- LLM call with dense paragraph + 10 new items: ~800 tokens in (O(1) per update, not O(N)))

---

### 3. `worldview_builder.py` (NEW)

```
signal_engine/agents/worldview_builder.py
```

**Class: `WorldviewBuilder`**
```python
@dataclasses.dataclass
class WorldviewState:
    symbol: str
    as_of: datetime.datetime
    sentiment: float          # [-1, 1]
    confidence: float          # [0, 1]
    theme: str                # e.g. "AI_BOOM", "REGULATORY_FEAR"
    narrative_shift: bool      # new news contradicts historic narrative
    macro_regime: str         # "RISK_ON", "RISK_OFF", "NEUTRAL"
    summary_dense: str        # rolling dense paragraph
```

**Methods:**
- `build_hourly(symbols, as_of)` — calls Haiku/Flash, extracts (sentiment, theme, narrative_shift)
- `build_daily(symbols, as_of)` — compresses rolling list → updates summary_dense
- `build_weekly(as_of)` — deep macro synthesis, updates macro_regime across all symbols

**LLM Prompt Design (hourly, Haiku):**
```
Given recent news for {symbol}: {headlines}
And the current historic narrative: {summary_dense}
Return JSON: {{
  "sentiment": float in [-1, 1],
  "confidence": float in [0, 1],
  "theme": "THEME_NAME" | "NONE",
  "narrative_shift": true | false,
  "shift_reason": "brief explanation if shift=True"
}}
Themes: AI_BOOM, REGULATORY_FEAR, RATE_HIKE, RATE_CUT, INFLATION, DEFLATION, SUPPLY_CHAIN, EARNINGS_BLOWOUT, SECTOR_ROTATION, GEOPOLITICS, NONE
```

**LLM Prompt Design (weekly, Sonnet):**
```
Synthesize the macroeconomic worldview from these recent narratives: {dense_paragraphs}
Identify the dominant macro regime: RISK_ON | RISK_OFF | NEUTRAL
Identify sector-level paradigm shifts: {list of symbol + theme + paradigm_shift bool}
Return JSON: {{
  "macro_regime": "RISK_ON" | "RISK_OFF" | "NEUTRAL",
  "sector_paradigms": [{{"symbol": "...", "theme": "...", "paradigm_shift": true|false}}]
}}
```

---

### 4. `read_worldview.py` — Zero-Cost Hot-Path Reader

```
signal_engine/features/read_worldview.py  (or part of llm_cache.py)
```

```python
def read_worldview(symbols: list[str], as_of: datetime.datetime) -> pl.DataFrame:
    """Point-in-time read of worldview state. Microsecond latency, no LLM call.

    Returns columns: symbol, as_of, sentiment, confidence, theme, narrative_shift, macro_regime.
    Joins on most-recent worldview per symbol where as_of <= query_as_of.
    """
```

This is what `run_forward.py` calls on every tick — zero cost, zero latency.

---

### 5. Strategy Interface Update

**Option A: Expand `step()` row dict (non-breaking)**
```python
# New row fields available (in addition to existing llm_sentiment):
row["wv_sentiment"]    # [-1, 1]  (alias for llm_sentiment, same data)
row["wv_confidence"]  # [0, 1]
row["wv_theme"]       # str, e.g. "AI_BOOM"
row["wv_shift"]       # bool, narrative_shift flag
row["wv_regime"]      # str, "RISK_ON" | "RISK_OFF" | "NEUTRAL"
```

This is non-breaking — existing strategies that don't read these fields keep working.

**Option B: Add optional worldview parameter to `step()`**
```python
def step(self, row, state, params, worldview=None) -> tuple[float, StateT]:
```

More explicit but requires updating all 12 strategy files + the Strategy protocol.

**Decision: Option A** — non-breaking, backward-compatible. Strategies that care about worldview read the new fields; others ignore them.

---

### 6. Strategy Integration Examples

**Short-Term (breakout.py): Narrative Momentum Sizing**
```python
def step(self, row, state, params):
    base_weight = self._compute_breakout(row, state)  # existing logic

    # If AI flagged a narrative shift AND price momentum confirms it, double size
    shift = row.get("wv_shift", False)
    momentum = self._momentum_confirmation(row)  # existing price momentum check

    if shift and momentum:
        base_weight *= 2.0

    return base_weight, state
```

**Long-Term (mean_reversion.py): Regime Filtering**
```python
def step(self, row, state, params):
    regime = row.get("wv_regime", "NEUTRAL")

    # If a paradigm shift is underway, disable mean reversion
    if regime == "PARADIGM_SHIFT":
        return 0.0, state   # stay flat, don't fight a secular trend

    return self._compute_mean_reversion(row, state), state
```

**Short-Term (ma_trend.py): Theme-Adjusted Momentum**
```python
def step(self, row, state, params):
    base_weight = self._compute_ma_trend(row, state)  # existing logic

    # If theme aligns with our signal, boost conviction
    theme = row.get("wv_theme", "NONE")
    if theme == "AI_BOOM" and base_weight > 0:
        base_weight *= 1.5  # theme confirms bullish momentum
    elif theme == "RATE_HIKE" and base_weight < 0:
        base_weight *= 1.5  # rate headwind confirms bearish trend

    return base_weight, state
```

---

### 7. Daemon Integration

```
daemon.py (existing _llm_pipeline_thread)
```

Rename to `_worldview_pipeline_thread` and call:
1. `WorldviewBuilder().build_hourly(universe_symbols)` — hourly
2. `WorldviewBuilder().build_daily(universe_symbols)` — every 10 hourly runs
3. `WorldviewBuilder().build_weekly()` — every 168 hourly runs (weekly)

Separate from the LLM sentiment cache (which is build-time / backfill only).

---

### 8. Implementation Order

| Step | File | Description |
|---|---|---|
| 1 | `signal_engine/data/ingest/worldview_state.py` | Schema + write/read for `worldview_state` table |
| 2 | `signal_engine/features/read_worldview.py` | Zero-cost point-in-time reader |
| 3 | `signal_engine/agents/worldview_builder.py` | `WorldviewBuilder` class with Haiku/Sonnet prompts |
| 4 | `daemon.py` | Rename thread + wire worldview builder |
| 5 | `run_forward.py` | Call `read_worldview()` in warmup + live tick |
| 6 | Strategy examples (ma_trend, breakout, mean_reversion) | Add worldview-aware logic |
| 7 | Regression tests |
| 8 | Agent rules update |

---

### 9. Key Design Decisions to Confirm

1. **Theme taxonomy:** Fixed enum (`AI_BOOM`, `RATE_HIKE`, etc.) or open-ended? Fixed enum is more stable for deterministic strategy logic.
2. **Macro regime scope:** Global (one regime for the whole portfolio) or per-sector? Per-sector is more flexible but more complex.
3. **Dense paragraph storage:** In `worldview_state` per-symbol, or a separate `rolling_summary` table keyed by `(scope, as_of)`? Per-symbol makes the most sense since themes are symbol-specific.
4. **Breaking vs. non-breaking step() change:** Option A (expand row dict) is non-breaking. Option B (new worldview param) is cleaner but requires updating all strategies. Go with Option A for now.
5. **Backfill:** Should `worldview_builder` backfill historical news on first run, or only process from now forward? Now-forward only (incremental, idempotent).
