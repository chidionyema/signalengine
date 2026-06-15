# Handover for Minimax Agent: Incremental Forward Mode Implementation

## Context & Progress
We are migrating the Signal Engine to an incremental architecture to support a low-latency live trading loop (`run_forward.py`) while decoupling LLM fundamental analysis into an asynchronous background job.

### Completed Work
1. **PaperVenue State Persistence:** Added `save_state` and `load_state` methods to `PaperVenue` in `signal_engine/execution/paper.py` to allow the simulation state to persist across daemon cycles.
2. **Strategy Incremental Interface (Phase 2):** 
   - Defined `StateT`, `initial_state()`, and `step()` methods in `Strategy` protocol (`signal_engine/strategies/base.py`).
   - Refactored all strategies in `signal_engine/strategies/library/*.py` and `signal_engine/strategies/ts_momentum.py` to correctly implement this stateful streaming interface using `collections.deque` buffers where necessary. Tests are passing.
3. **Architecture Plan:** Generated the absolute technical specification located at `~/.gemini/tmp/signalengine/d8b0c6b8-79f9-499f-b30e-480e33a79fbc/plans/forward_mode_incremental_llm.md`.

## Remaining Tasks for Minimax

Please proceed with implementing **Phase 1, Phase 3, and Phase 4** strictly according to the architecture plan. 

### Task 1: The Asynchronous LLM Generation Pipeline (Phase 1)
1. **News Ingestion Layer:** Create `signal_engine/data/ingest/news_ingest.py` to simulate polling an API and saving news data into `data_store/news.duckdb` (schema as defined in the plan).
2. **Async Cache Builder:** Refactor the LLM pipeline (`signal_engine/agents/llm_features.py`) to query the raw news from DuckDB, format the prompts, and write the sentiment scores into the `llm_features.duckdb` cache asynchronously.

### Task 2: The Forward Execution Loop (Phase 3)
1. **Create `run_forward.py`:** Create `signal_engine/scheduler/run_forward.py`. 
2. **Warmup Logic:** Upon invocation, load models from `FitStore`, query `read_ohlcv_many` for the trailing $N$ bars (where $N = \max(\text{train\_bars}) + \max(\text{test\_bars})$), and iterate through them using the `strat.initial_state()` and `strat.step()` methods to warm up each strategy.
3. **Live Tick Logic:** Fetch the current bar, do a point-in-time read of the LLM sentiment cache, step the strategies one final time, generate target weights, execute through the pre-trade gate to the OMS, and `save_state` to `PaperVenue`.

### Task 3: Daemon Orchestration (Phase 4)
1. **Update `daemon.py`:** Refactor the monolithic operational cycle in `signal_engine/daemon.py`.
2. Introduce a threaded/async job for the news ingestion and LLM cache building (`run_llm_pipeline()`).
3. Replace the `run_paper()` loop with invocations of `run_forward()` to process the incremental tick, followed by sleeping until the next bar.

## Execution Mandates
- **Strict Decoupling:** `run_forward.py` MUST NOT perform blocking IO for LLM generation. It only performs point-in-time DuckDB cache reads.
- **State Equivalence:** The incremental strategy state output MUST perfectly match the batch dataframes if evaluated over the same duration. 
- Refer back to the absolute specification plan for exact interface structures.