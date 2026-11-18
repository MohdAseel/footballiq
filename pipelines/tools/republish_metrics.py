"""Push the latest metrics of every pipeline stage to the Prometheus Pushgateway again.

The Pushgateway keeps pushed metrics in memory (and, with the compose volume, on disk). A fresh
Pushgateway starts empty, so Grafana's pipeline panels would stay empty until each stage runs
again. This tool re-sends the last recorded run of every stage from
``logs/pipeline_history.jsonl``, keeping each stage's real finish time. The pipeline runner calls
it on start-up as well.

It lives outside ``pipelines/common`` on purpose: every DVC stage depends on that package, so a
change there would make DVC re-run (and retrain) the whole pipeline.

Usage (stack running)::

    docker compose run --rm --no-deps pipeline python -m pipelines.tools.republish_metrics
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from pipelines.common.config import get_paths
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import PUSH_JOB

logger = get_logger(__name__)


def finished_ts(record: dict[str, Any]) -> float:
    """Unix time the stage finished (now, for records without a valid ``finished_at``)."""
    try:
        return datetime.fromisoformat(record["finished_at"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return time.time()


def latest_records(history: Path | None = None) -> list[dict[str, Any]]:
    """Most recent record of every stage in the JSONL history (unreadable lines are skipped)."""
    path = history or get_paths().logs / "pipeline_history.jsonl"
    latest: dict[str, dict[str, Any]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("stage"):
            latest[record["stage"]] = record
    return list(latest.values())


def push_record(record: dict[str, Any]) -> bool:
    """Push one stage record with the same gauges as a live stage run; False on failure."""
    url = os.environ.get("PUSHGATEWAY_URL", "").strip()
    if not url:
        return False
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

        registry = CollectorRegistry()
        stage = record["stage"]
        Gauge("footballiq_pipeline_stage_duration_seconds", "Stage wall time", ["stage"],
              registry=registry).labels(stage).set(float(record.get("duration_s") or 0.0))
        Gauge("footballiq_pipeline_stage_success", "1 if the last run succeeded, else 0",
              ["stage"], registry=registry).labels(stage).set(
                  1.0 if record.get("status") == "success" else 0.0)
        Gauge("footballiq_pipeline_stage_last_run_timestamp_seconds", "Unix time of last run",
              ["stage"], registry=registry).labels(stage).set(finished_ts(record))
        metric_gauge = Gauge("footballiq_pipeline_stage_metric", "Numeric stage metrics",
                             ["stage", "metric"], registry=registry)
        for key, value in (record.get("metrics") or {}).items():
            if isinstance(value, int | float):
                metric_gauge.labels(stage, key).set(value)
        push_to_gateway(url, job=PUSH_JOB, grouping_key={"stage": stage}, registry=registry,
                        timeout=5)
        return True
    except Exception as exc:  # noqa: BLE001 - monitoring must never break the caller
        logger.warning("Could not re-push metrics of stage %s: %s", record.get("stage"), exc)
        return False


def republish_latest(history: Path | None = None) -> int:
    """Push the latest record of every stage again; returns how many stages were pushed."""
    return sum(push_record(record) for record in latest_records(history))


def main() -> None:
    """Entry point: ``python -m pipelines.tools.republish_metrics``."""
    count = republish_latest()
    logger.info("Re-published the latest metrics of %d pipeline stages", count)


if __name__ == "__main__":
    main()
