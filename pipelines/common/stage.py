"""Stage tracking: timing, status, throughput and errors for every pipeline stage.

Each stage body runs inside :func:`stage_run`. On exit (success or failure) one record goes to:

* ``logs/pipeline_history.jsonl`` (local, always),
* an MLflow run in experiment ``footballiq-pipeline`` (feeds the Pipeline Console),
* the Prometheus Pushgateway (feeds Grafana), when ``PUSHGATEWAY_URL`` is set.

Tracking failures are logged as warnings and never fail the stage itself.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pipelines.common.config import get_paths
from pipelines.common.git_info import git_commit
from pipelines.common.logging_utils import get_logger

logger = get_logger(__name__)

PIPELINE_EXPERIMENT = "footballiq-pipeline"
PUSH_JOB = "footballiq_pipeline"


@dataclass
class StageContext:
    """Mutable record of one stage execution; stages add metrics and artifacts to it."""

    name: str
    pipeline_run_id: str
    metrics: dict[str, float] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)

    def log_metric(self, key: str, value: float) -> None:
        """Record a numeric metric (e.g. rows processed, throughput)."""
        self.metrics[key] = float(value)

    def log_info(self, key: str, value: Any) -> None:
        """Record a non-numeric detail (stored as an MLflow tag)."""
        self.info[key] = value

    def add_artifact(self, path: Path) -> None:
        """Attach a file or directory to the stage's MLflow run."""
        self.artifacts.append(path)


def current_pipeline_run_id() -> str:
    """Return the id shared by all stages of one pipeline execution."""
    run_id = os.environ.get("PIPELINE_RUN_ID", "").strip()
    if run_id:
        return run_id
    return "adhoc-" + datetime.now(UTC).strftime("%Y%m%d-%H")


@contextmanager
def stage_run(name: str) -> Iterator[StageContext]:
    """Track one stage execution; re-raises any exception after recording the failure."""
    ctx = StageContext(name=name, pipeline_run_id=current_pipeline_run_id())
    started = datetime.now(UTC)
    start = time.perf_counter()
    status, error = "success", None
    logger.info("Stage %s started (pipeline run %s)", name, ctx.pipeline_run_id)
    try:
        yield ctx
    except BaseException as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        logger.error("Stage %s failed: %s\n%s", name, error, traceback.format_exc())
        raise
    finally:
        duration = time.perf_counter() - start
        record = {
            "stage": name,
            "status": status,
            "pipeline_run_id": ctx.pipeline_run_id,
            "started_at": started.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "duration_s": round(duration, 3),
            "git_commit": git_commit(),
            "host_os": os.environ.get("HOST_OS", "unknown"),
            "metrics": ctx.metrics,
            "info": {k: str(v) for k, v in ctx.info.items()},
            "error": error,
        }
        logger.info("Stage %s finished: %s in %.1fs", name, status, duration)
        _append_history(record)
        _log_to_mlflow(record, ctx.artifacts)
        _push_metrics(record)


def _append_history(record: dict[str, Any]) -> None:
    """Append the record to the local JSONL history file."""
    try:
        logs_dir = get_paths().logs
        logs_dir.mkdir(parents=True, exist_ok=True)
        with open(logs_dir / "pipeline_history.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not write pipeline history: %s", exc)


def _log_to_mlflow(record: dict[str, Any], artifacts: list[Path]) -> None:
    """Store the record as a run in the pipeline experiment."""
    if os.environ.get("FIQ_DISABLE_TRACKING") == "1":
        return
    try:
        import mlflow

        from pipelines.common.mlflow_utils import configure_mlflow

        configure_mlflow(PIPELINE_EXPERIMENT)
        tags = {
            "stage": record["stage"],
            "status": record["status"],
            "pipeline_run_id": record["pipeline_run_id"],
            "git_commit": record["git_commit"],
            "host_os": record["host_os"],
            "started_at": record["started_at"],
            "finished_at": record["finished_at"],
        }
        if record["error"]:
            tags["error"] = record["error"][:4000]
        tags.update({f"info.{k}": v[:4000] for k, v in record["info"].items()})
        with mlflow.start_run(run_name=record["stage"], tags=tags):
            mlflow.log_metric("duration_s", record["duration_s"])
            if record["metrics"]:
                mlflow.log_metrics(record["metrics"])
            for path in artifacts:
                if path.is_dir():
                    mlflow.log_artifacts(str(path), artifact_path=path.name)
                elif path.is_file():
                    mlflow.log_artifact(str(path))
            if record["status"] != "success":
                mlflow.end_run(status="FAILED")
    except Exception as exc:  # noqa: BLE001 - tracking must never break the stage
        logger.warning("MLflow stage tracking unavailable: %s", exc)


def _finished_ts(record: dict[str, Any]) -> float:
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


def republish_latest(history: Path | None = None) -> int:
    """Push the latest record of every stage again, e.g. after the Pushgateway restarted.

    Grafana's pipeline panels read these gauges; without a re-push they stay empty until each
    stage runs again. Returns the number of stages pushed.
    """
    records = latest_records(history)
    for record in records:
        _push_metrics(record)
    return len(records)


def _push_metrics(record: dict[str, Any]) -> None:
    """Push stage gauges to the Prometheus Pushgateway."""
    url = os.environ.get("PUSHGATEWAY_URL", "").strip()
    if not url or os.environ.get("FIQ_DISABLE_TRACKING") == "1":
        return
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

        registry = CollectorRegistry()
        labels = ["stage"]
        Gauge("footballiq_pipeline_stage_duration_seconds", "Stage wall time", labels,
              registry=registry).labels(record["stage"]).set(record["duration_s"])
        Gauge("footballiq_pipeline_stage_success", "1 if the last run succeeded, else 0", labels,
              registry=registry).labels(record["stage"]).set(
                  1.0 if record["status"] == "success" else 0.0)
        Gauge("footballiq_pipeline_stage_last_run_timestamp_seconds", "Unix time of last run",
              labels, registry=registry).labels(record["stage"]).set(_finished_ts(record))
        metric_gauge = Gauge("footballiq_pipeline_stage_metric", "Numeric stage metrics",
                             ["stage", "metric"], registry=registry)
        for key, value in record["metrics"].items():
            metric_gauge.labels(record["stage"], key).set(value)
        push_to_gateway(url, job=PUSH_JOB, grouping_key={"stage": record["stage"]},
                        registry=registry, timeout=5)
    except Exception as exc:  # noqa: BLE001 - monitoring must never break the stage
        logger.warning("Pushgateway unavailable: %s", exc)
