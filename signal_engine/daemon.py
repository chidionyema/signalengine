"""Daemon for Signal Engine operational loop on a schedule (Phase 4).

New segmented architecture (forward_mode_incremental_llm.md):

    CYCLE:
      1. Thread:  run_llm_pipeline()  -> poll news -> write raw_news -> LLM -> llm_features.duckdb
      2. Main:   runner.tick()        -> fetches bar -> steps state -> OMS -> persist venue state
      3. Main:   heartbeat            -> record health heartbeat
      4. Main:   sleep until next bar boundary

This replaces the old monolithic cycle (fit -> run_paper -> record metrics) with a
decoupled pipeline where LLM generation runs asynchronously and the forward loop
performs ONLY point-in-time reads against pre-built caches.
"""

from __future__ import annotations

import datetime
import logging
import threading
import time
from collections import defaultdict
from typing import Any

from signal_engine.config import get_settings
from signal_engine.data.ingest.news_ingest import (
    ingest_simulated_news,
    ingest_yfinance_news,
    read_unprocessed_news,
)
from signal_engine.obs.alerts import alert_risk_halt, send_alert
from signal_engine.obs.health import HealthMonitor
from signal_engine.obs.metrics_sink import MetricsSink
from signal_engine.scheduler.fit_universe import fit_universe
from signal_engine.scheduler.run_forward import ForwardRunner

logger = logging.getLogger("daemon")


def _universe() -> list[tuple[str, str]]:
    """Mirror of run_basket._universe(); avoids importing run_basket (yfinance/numpy)."""
    cfg = get_settings()
    out: list[tuple[str, str]] = [
        (x, cfg.universe.start_with) for x in cfg.universe.instruments
    ]
    out.extend((x, "us_equities") for x in cfg.universe.equities)
    out.extend((x, "forex") for x in cfg.universe.forex)
    out.extend((x, "commodities") for x in cfg.universe.commodities)
    return out


# ---------------------------------------------------------------------------
# LLM Pipeline (runs in a background thread)
# ---------------------------------------------------------------------------

def run_llm_pipeline(
    symbols: list[str],
    since: datetime.datetime | None = None,
    simulated: bool = False,
) -> dict[str, Any]:
    """Poll news, write to raw_news, call LLM, write to llm_features.duckdb.

    This is the ONLY function that writes to llm_features.duckdb.
    It is idempotent: re-running the same news items is a no-op.

    Args:
        symbols: universe of symbols to focus LLM processing on.
        since: only process news with as_of > since (for incremental reprocessing).
            Defaults to the last 24 hours.
        simulated: if True, use simulated news instead of polling external APIs.

    Returns a summary dict: {n_news, n_llm_written, errors}.
    """
    from signal_engine.agents.llm_features import build_llm_feature
    from signal_engine.agents.worldview_builder import WorldviewBuilder

    errors: list[str] = []
    n_news = 0
    n_llm_written = 0

    try:
        # Step 1: ingest news
        if simulated:
            n_news = ingest_simulated_news(symbols=symbols, n_items=20)
        else:
            n_news = ingest_yfinance_news(symbols=symbols)

        logger.info("news ingested: %d items", n_news)

        # Step 2: find unprocessed news (as_of <= now, not yet consumed)
        cutoff = since or (datetime.datetime.now(datetime.UTC)
                         - datetime.timedelta(hours=24))
        news_items = read_unprocessed_news(
            as_of=datetime.datetime.now(datetime.UTC),
            since=cutoff,
            symbols=symbols,
        )

        if not news_items:
            logger.info("no unprocessed news items")
            return {"n_news": n_news, "n_llm_written": 0, "errors": errors}

        # Step 3: group by symbol and call LLM
        by_symbol: defaultdict = defaultdict(list)
        for item in news_items:
            by_symbol[item["symbol"]].append(item)

        for sym, items in by_symbol.items():
            # Build a news-based prompt from the latest headlines for this symbol.
            # _llm_batch_call_with_fallback / _anthropic_call expect a plain prompt string.
            headlines = " | ".join(i["headline"] for i in items[:5])
            prompt = (
                f"Given the following news for {sym}: {headlines}. "
                "Return JSON: {'sentiment': float in [-1, 1], "
                "'confidence': float in [0, 1]}."
            )
            try:
                written = build_llm_feature(
                    symbol=sym,
                    timestamp_utc=items[0]["as_of"],
                    as_of=datetime.datetime.now(datetime.UTC),
                    feature_name="llm_sentiment",
                    prompt=prompt,
                )
                if written:
                    n_llm_written += 1
            except Exception as exc:
                errors.append(f"{sym}: {exc}")
                logger.warning("LLM call failed for %s: %s", sym, exc)

        # Step 4: Build worldview state from the same news (hourly extraction)
        # Uses Haiku model, O(1) token cost, writes to worldview_state table.
        try:
            now = datetime.datetime.now(datetime.UTC)
            wv_builder = WorldviewBuilder()
            wv_result = wv_builder.build_hourly(symbols=symbols, as_of=now)
            logger.info(
                "worldview hourly: %d processed, %d written, errors=%s",
                wv_result["n_processed"], wv_result["n_written"], wv_result["errors"],
            )
        except Exception as exc:
            logger.warning("worldview build failed: %s", exc)

    except Exception as exc:
        errors.append(str(exc))
        logger.error("LLM pipeline error: %s", exc, exc_info=True)

    return {"n_news": n_news, "n_llm_written": n_llm_written, "errors": errors}


def _llm_pipeline_thread(
    symbols: list[str],
    poll_interval_sec: int = 3600,
) -> None:
    """Background thread that periodically runs the LLM pipeline."""
    logger.info(
        "LLM pipeline thread started (poll_interval=%ds)", poll_interval_sec
    )
    while True:
        try:
            run_llm_pipeline(symbols=symbols)
        except Exception as exc:
            logger.error("LLM pipeline thread error: %s", exc, exc_info=True)
        time.sleep(poll_interval_sec)


# ---------------------------------------------------------------------------
# Main cycle
# ---------------------------------------------------------------------------

def run_cycle(runner: ForwardRunner) -> None:
    """Execute one operational cycle: forward tick + heartbeat."""
    settings = get_settings()
    now = datetime.datetime.now(datetime.UTC)

    print(f"--- Starting Operational Cycle: {now.isoformat()} ---")
    logger.info("--- Starting Operational Cycle: %s ---", now.isoformat())

    try:
        # 1. Forward tick using the persistent state runner
        print("Running forward tick...")
        logger.info("Running forward tick...")
        result = runner.tick()

        # 2. Emit heartbeat
        monitor = HealthMonitor(settings.store_path)
        monitor.heartbeat("forward_daemon", now)

        # 3. Record equity
        sink = MetricsSink(settings.store_path)
        run_id = f"daemon_{now.strftime('%Y%m%d_%H%M')}"
        sink.record(run_id, now, "equity", result.equity, strategy="portfolio")

        # 4. Alert if risk limits hit
        if result.kill_switch_tripped:
            alert_risk_halt(result.kill_switch_reason)

        logger.info(
            "Cycle complete. Equity: $%.2f  Orders: %d  KillSwitch: %s",
            result.equity, result.n_orders, result.kill_switch_tripped,
        )

    except Exception as exc:
        logger.error("Operational cycle failed: %s", exc, exc_info=True)
        send_alert(f"DAEMON ERROR: {str(exc)}")


def main() -> None:
    """Main loop: start LLM pipeline thread, warmup state, then run forward cycles."""
    settings = get_settings()
    print("Signal Engine Daemon Started. Press Ctrl+C to stop.")
    logger.info("Signal Engine Daemon starting...")

    # Extract universe symbols for LLM pipeline
    universe_symbols: list[str] = list(dict.fromkeys(s[0] for s in _universe()))

    # Start LLM pipeline in background thread (1h poll interval)
    llm_thread = threading.Thread(
        target=_llm_pipeline_thread,
        args=(universe_symbols, 3600),
        name="llm-pipeline",
        daemon=True,
    )
    llm_thread.start()
    logger.info("LLM pipeline thread started")

    # Periodic full refit (e.g. nightly) in the main thread before the forward loop.
    # This is the only place fit_universe is called in the new architecture.
    print("Running initial universe fit...")
    try:
        fit_universe()
        print("Universe fit complete.")
    except Exception as exc:
        logger.warning("initial fit_universe failed: %s (continuing anyway)", exc)

    # Initialize and warm up the ForwardRunner
    print("Initializing state and warming up trailing bars...")
    runner = ForwardRunner()
    runner.warmup()
    print("Warmup complete. Entering live loop.")

    # Main forward loop
    while True:
        run_cycle(runner)

        # Sleep until next bar boundary (1 minute for 1m bars; configurable)
        bar_seconds = getattr(settings.universe, "bar_seconds", 60)
        time.sleep(bar_seconds)


if __name__ == "__main__":
    main()
