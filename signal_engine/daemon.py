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
from signal_engine.control import read_control, write_ack, write_state
from signal_engine.data.ingest.news_ingest import (
    ingest_yfinance_news,
    read_unprocessed_news,
)
from signal_engine.data.live_feed import LiveFeedIngestor
from signal_engine.data.store import migrate_ohlcv_partitions
from signal_engine.obs.alerts import alert_risk_halt, send_alert
from signal_engine.obs.health import HealthMonitor
from signal_engine.obs.metrics_sink import MetricsSink
from signal_engine.ops.reset import reset_portfolio
from signal_engine.scheduler.fit_universe import fit_universe  # noqa: F401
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
) -> dict[str, Any]:
    """Poll news, write to raw_news, call LLM, write to llm_features.duckdb.

    This is the ONLY function that writes to llm_features.duckdb.
    It is idempotent: re-running the same news items is a no-op.

    Args:
        symbols: universe of symbols to focus LLM processing on.
        since: only process news with as_of > since (for incremental reprocessing).
            Defaults to the last 24 hours.

    Returns a summary dict: {n_news, n_llm_written, errors}.
    """
    from signal_engine.agents.llm_features import build_llm_feature
    from signal_engine.agents.worldview_builder import WorldviewBuilder

    errors: list[str] = []
    n_news = 0
    n_llm_written = 0

    try:
        # Step 1: ingest news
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

# Cached live feed ingestor (created once per daemon session)
_live_feed_ingestor: LiveFeedIngestor | None = None
_live_feed_universe: list[tuple[str, str]] | None = None
_live_feed_config: dict | None = None

def run_cycle(runner: ForwardRunner) -> None:
    """Execute one cycle: control dispatch + live ingest + forward tick + heartbeat."""
    global _live_feed_ingestor, _live_feed_universe, _live_feed_config

    settings = get_settings()
    now = datetime.datetime.now(datetime.UTC)

    print(f"--- Starting Operational Cycle: {now.isoformat()} ---")
    logger.info("--- Starting Operational Cycle: %s ---", now.isoformat())

    try:
        # ── 0. Control file — read and dispatch ─────────────────────────────
        ctrl = read_control()
        cmd = ctrl["command"]
        state = ctrl["state"]
        paused = state.get("paused", False)
        is_new = cmd["action"] != "none" and cmd["id"] != state.get("last_applied_id", "")

        if is_new:
            action = cmd["action"]
            cmd_id = cmd["id"]
            logger.info("Control: %s (id=%s)", action, cmd_id)
            error_msg = ""
            try:
                if action == "pause":
                    write_state(
                        paused=True,
                        last_warmup_at=state.get("last_warmup_at", ""),
                        last_applied_id=cmd_id,
                        equity=state.get("equity", 0.0),
                        running=state.get("running", True),
                    )
                elif action == "resume":
                    write_state(
                        paused=False,
                        last_warmup_at=state.get("last_warmup_at", ""),
                        last_applied_id=cmd_id,
                        equity=state.get("equity", 0.0),
                        running=state.get("running", True),
                    )
                elif action == "restart":
                    runner.restart()
                    write_state(
                        paused=paused,
                        last_warmup_at=now.isoformat(),
                        last_applied_id=cmd_id,
                        equity=state.get("equity", 0.0),
                        running=state.get("running", True),
                    )
                elif action == "reset":
                    reset_portfolio(settings.store_path)
                    runner.restart()
                    write_state(
                        paused=paused,
                        last_warmup_at=now.isoformat(),
                        last_applied_id=cmd_id,
                        equity=0.0,
                        running=state.get("running", True),
                    )
                else:
                    error_msg = f"unknown action: {action}"
            except Exception as exc:
                error_msg = str(exc)
                logger.error("Control %s failed: %s", action, exc)

            status = "failed" if error_msg else "applied"
            write_ack(cmd_id, action, status, error=error_msg)
            logger.info("Control ack: %s %s", action, status)
        else:
            paused = state.get("paused", False)

        # ── 1. Live feed ingest ─────────────────────────────────────────────
        current_config = settings.live_feed.dict()
        if _live_feed_config != current_config:
            _live_feed_config = current_config
            if settings.live_feed.enabled:
                _live_feed_ingestor = LiveFeedIngestor(settings.live_feed)
            else:
                _live_feed_ingestor = None
            logger.info("LiveFeed config changed, recreated ingestor")
        if settings.live_feed.enabled:
            if _live_feed_universe is None:
                _live_feed_universe = _universe()
            if _live_feed_ingestor is None:
                _live_feed_ingestor = LiveFeedIngestor(settings.live_feed)
            assert _live_feed_universe is not None
            feed_result = _live_feed_ingestor.poll(_live_feed_universe)
            if feed_result.n_failed > 0:
                logger.warning(
                    "LiveFeed: fetched=%d written=%d failed=%d (%s)",
                    feed_result.n_fetched, feed_result.n_written,
                    feed_result.n_failed,
                    [f.reason for f in feed_result.failures],
                )
            elif feed_result.n_written > 0:
                logger.info(
                    "LiveFeed: written=%d new bars", feed_result.n_written,
                )

        # ── 2. Forward tick (honours paused) ────────────────────────────────
        print(f"Running forward tick... paused={paused}")
        logger.info("Running forward tick... paused=%s", paused)
        result = runner.tick(paused=paused)

        # ── 3. Heartbeat ────────────────────────────────────────────────────
        monitor = HealthMonitor(settings.store_path)
        monitor.heartbeat("forward_daemon", now)

        # ── 4. Record equity ───────────────────────────────────────────────
        sink = MetricsSink(settings.store_path)
        run_id = f"daemon_{now.strftime('%Y%m%d_%H%M')}"
        sink.record(run_id, now, "equity", result.equity, strategy="portfolio")

        # ── 5. Risk alerts ─────────────────────────────────────────────────
        if result.kill_switch_tripped:
            alert_risk_halt(result.kill_switch_reason)

        # ── 6. Refresh state for next cycle ─────────────────────────────────
        write_state(
            paused=paused,
            last_warmup_at=state.get("last_warmup_at", ""),
            last_applied_id=state.get("last_applied_id", ""),
            equity=result.equity,
            running=True,
        )

        logger.info(
            "Cycle complete. Equity: $%.2f  Orders: %d  KillSwitch: %s",
            result.equity, result.n_orders, result.kill_switch_tripped,
        )

    except Exception as exc:
        logger.error("Operational cycle failed: %s", exc, exc_info=True)
        send_alert(f"DAEMON ERROR: {str(exc)}")
        # Mark daemon as not running so UI knows it's down
        try:
            write_state(
                paused=paused,
                last_warmup_at=state.get("last_warmup_at", ""),
                last_applied_id=state.get("last_applied_id", ""),
                equity=state.get("equity", 0.0),
                running=False,
            )
        except Exception:
            pass  # best-effort; don't crash on write failure


def main() -> None:
    """Main loop: start LLM pipeline thread, warmup state, then run forward cycles."""
    settings = get_settings()

    # Configure logging once, at the process entry point. Without this the engine
    # runs blind: every logger.info/.warning (feed poll results, per-tick signal
    # decisions, kill events) is dropped because no handler is attached, and the
    # only print()s are block-buffered to a redirected file that never flushes
    # while the daemon stays alive. A StreamHandler flushes on every record, so
    # `tail -f daemon.log` becomes a live narrative of what the engine is doing.
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

    print("Signal Engine Daemon Started. Press Ctrl+C to stop.", flush=True)
    logger.info("Signal Engine Daemon starting...")

    # Consolidate any pre-timeframe-partitioned OHLCV into the canonical
    # .../timeframe={tf}/ layout the engine reads. Idempotent (skips already-
    # migrated partitions), so it's safe to run on every startup — this removes
    # the need for the manual "Migrate OHLCV Store" dashboard button and keeps
    # one single layout the daemon writes and read_ohlcv reads.
    try:
        n_migrated = migrate_ohlcv_partitions(settings.store_path)
        if n_migrated:
            logger.info("Migrated %d legacy OHLCV file(s) to timeframe layout", n_migrated)
    except Exception as exc:
        logger.warning("OHLCV partition migration skipped: %s", exc)

    # Extract universe symbols for LLM pipeline
    universe_symbols: list[str] = list(dict.fromkeys(s[0] for s in _universe()))
    _live_feed_universe = _universe()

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
    # Skip the slow initial fit — use existing artifacts from fits.duckdb.
    # A background refit can be triggered separately (e.g. nightly).
    print("Skipping initial fit (using existing artifacts)...")

    # Initialize and warm up the ForwardRunner
    print("Initializing state and warming up trailing bars...")
    runner = ForwardRunner()
    runner.warmup()
    print("Warmup complete. Entering live loop.")

    # Main forward loop
    while True:
        run_cycle(runner)

        # Sleep until next tick interval (configurable)
        tick_interval = settings.daemon.tick_interval_sec
        time.sleep(tick_interval)


if __name__ == "__main__":
    main()
