# Worldview & Narrative Architecture Specification

## 1. Executive Summary
To evolve the Signal Engine from purely reactive price-action trading to a proactive, context-aware system, we must introduce a **Worldview Engine**. This engine synthesizes historic and current news events into a coherent macroeconomic and asset-specific narrative. By decoupling the heavy cognitive lifting (AI-driven narrative synthesis) from the hot trading path (deterministic strategy evaluation), we ensure the system remains ultra-low latency and highly cost-efficient, while unlocking the ability to trade based on paradigm shifts, regime changes, and narrative momentum.

## 2. Core Philosophy: The "Worldview" Engine
Trading is not just about price; it's about the narrative driving the price. A "Worldview" is a persisting, structured state of the market's current beliefs, anxieties, and expectations.
*   **Historic Context:** "Interest rates are rising, squeezing tech valuations."
*   **Current Narrative:** "AI advancements are offsetting rate anxieties for mega-cap tech."
*   **Asset Specifics:** "Company X is facing a supply chain crisis but has strong AI tailwinds."

Instead of feeding raw news directly into a strategy on every tick, the engine will maintain a **Worldview State**. Strategies will query this state deterministically.

## 3. Architecture Split: Cost & Latency Awareness
The most critical constraint is balancing the cognitive power of LLMs with the speed/cost requirements of a live trading loop. We solve this via a strict **Asynchronous Macro vs. Synchronous Micro** split.

### A. AI-Driven (High Latency, High Cost, High Cognition) - *Runs Out-of-Band*
*   **Frequency:** Hourly / Daily
*   **Tasks:**
    *   Reading long-form macro reports and daily news digests.
    *   Updating the "Worldview Graph" (extracting entities, relationships, and evolving themes).
    *   Calculating baseline macro sentiment and regime shifts (e.g., "Risk On" vs "Risk Off").
    *   Summarizing historic narrative contexts into dense, token-efficient embeddings or flags.

### B. Deterministic (Ultra-Low Latency, Zero Cost) - *Runs in the Live Tick*
*   **Frequency:** Milliseconds (Per Bar)
*   **Tasks:**
    *   Reading the cached Worldview State (DuckDB/Memory).
    *   Applying numerical multipliers based on the active regime (e.g., if Worldview = "High Inflation Fear", automatically shrink position sizes on long duration assets).
    *   Triggering momentum strategies when price action aligns with the dominant AI-identified narrative.

## 4. Component 1: Sentiment Tracking & Narrative Ingestion
We will expand the current `llm_features.duckdb` cache into a robust **Narrative Store**.

1.  **Macro Ingestion:** A daily cron job pulls global news (Bloomberg, Reuters, Fed minutes).
2.  **Asset-Specific Ingestion:** Hourly polling for symbol-specific news (Yahoo Finance, Alpaca).
3.  **LLM Sentiment & Theme Extraction:**
    *   The LLM does not just return a `[-1, 1]` sentiment score.
    *   It returns: `sentiment`, `confidence`, `dominant_theme` (e.g., "supply_chain", "ai_growth", "regulatory_scrutiny"), and `narrative_shift_flag` (True if the news contradicts the prior historic narrative).

## 5. Component 2: The Worldview Graph
The Worldview is persisted as a time-series knowledge state, accessible via DuckDB:

*   `Macro_Regime`: (e.g., Inflationary, Disinflationary, Recessionary) updated weekly.
*   `Sector_Themes`: (e.g., Crypto=Regulatory Fear, Tech=AI Boom) updated daily.
*   `Symbol_State`: (e.g., AAPL=Supply Chain Issues) updated hourly.

## 6. Strategy Integration
Strategies interact with the Worldview differently depending on their horizon:

### Short-Term Strategies (Intraday / Days)
*   **Mechanism:** Narrative Momentum & Shock Detection.
*   **Execution:** Deterministic.
*   **Logic:** If the AI flags a `narrative_shift_flag` (e.g., unexpected dovish Fed pivot) AND the deterministic price momentum confirms it, short-term breakout strategies double their sizing. They do not read the text, they read the `shift_flag` and the `sentiment_delta`.

### Long-Term Strategies (Weeks / Months)
*   **Mechanism:** Regime Filtering & Thematic Alignment.
*   **Execution:** Deterministic evaluation of AI-generated state.
*   **Logic:** A Mean Reversion strategy might be entirely disabled if the Worldview Engine declares a "Paradigm Shift" in a specific sector (e.g., AI in early 2023), preventing the strategy from stepping in front of a secular narrative trend.

## 7. Cost & Latency Optimizations: Generation vs. Moat
To process thousands of hourly news articles without burning capital or hitting rate limits, we implement a strict **Generation vs. Verification Moat** pattern.

### A. The Generation Chain (High Volume, Non-Critical)
*   **Target:** Hourly symbol-specific news summarization, sentiment scoring, and theme extraction.
*   **Philosophy:** Use ultra-cheap, highly creative models to process raw text. These models "propose" the sentiment and extract themes.
*   **The Waterfall Routing:**
    1.  **DeepSeek-chat (~$0.27/M):** Best creative divergence and extraction at rock-bottom pricing.
    2.  **MiniMax-M3 (~$0.30/M):** Flagship reasoning for complex multi-constraint extraction. (Routed via OpenAI-compatible endpoint).
    3.  **Gemini 1.5 Flash (~$0.075/M):** The ultimate fast fallback.
*   **Safety:** This chain has its own circuit breakers. If the entire chain exhausts, the engine gracefully skips the LLM update for that hour and relies on the cached deterministic state. It NEVER touches the API limits of the Moat models.

### B. The Verification Moat (Low Volume, Mission Critical)
*   **Target:** The Weekly Macro Regime Synthesis and anomaly validation.
*   **Philosophy:** Only the flagship models are trusted to declare a global "Paradigm Shift" that might disable entire trading strategies. 
*   **Routing:** Strictly **Claude 3.5 Sonnet** (~$15.00/M out). Because the heavy lifting (reading 10,000 news articles) was already compressed by the Generation chain into dense summaries, Claude only needs to read a tiny, highly concentrated prompt to make the final macro judgment.

### C. Zero-Shot Live Tick
*   The `run_forward.py` loop NEVER calls the LLM. It does a microsecond DuckDB read of the current `Worldview State` ensuring $O(1)$ latency.

## 8. Implementation Roadmap
1.  **Schema Expansion:** Expand `llm_features.duckdb` to include `theme`, `regime`, and `narrative_shift`.
2.  **Worldview Builder Job:** Create `signal_engine/agents/worldview_builder.py` to run asynchronously (daily/weekly) to synthesize macro themes.
3.  **Strategy Refactor:** Update the `StrategyLiveState` and features pipeline to ingest `regime` and `theme` tags, allowing numeric strategies to filter their signals based on the AI narrative.