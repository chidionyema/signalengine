"""M1 orchestration entrypoint (spec Part 14).

For M0 this is a hello-world that proves the observability scaffold: it loads settings, emits a
structured JSON log line, records a metric, and writes a heartbeat. The full M1 loop
(ingest -> features -> walk-forward + CPCV + DSR -> paper -> reconcile -> signal) is wired in
as each module lands.
"""

from __future__ import annotations

from datetime import UTC, datetime

from signal_engine.config import get_settings
from signal_engine.obs.health import HealthMonitor
from signal_engine.obs.logging import configure_logging, get_logger
from signal_engine.obs.metrics_sink import MetricsSink


def main() -> None:
    configure_logging()
    settings = get_settings()
    run_id = "m0-smoke"
    now = datetime.now(UTC)

    log = get_logger("run_m1", run_id=run_id, instruments=settings.universe.instruments)
    log.info("scaffold_alive", milestone="M0", venue=settings.paper.venue)

    sink = MetricsSink(settings.store_path)
    sink.record(run_id, now, "scaffold_alive", 1.0, milestone="M0")

    health = HealthMonitor(settings.store_path)
    health.heartbeat("run_m1", now, note="M0 smoke")

    log.info("scaffold_done", store=str(settings.store_path))


if __name__ == "__main__":
    main()
