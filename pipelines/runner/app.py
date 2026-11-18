"""Pipeline runner: HTTP service that executes the DVC pipeline on request.

The backend forwards two kinds of trigger here: a manual "Start pipeline run" from the Pipeline
Console, and Alertmanager drift alerts (automatic retraining). Only one run executes at a time.
Automatic triggers respect a cool-down period so a drift alert that keeps firing cannot start a
retraining loop.

Run modes:
    normal   ``python -m pipelines.run`` = ``dvc repro``: re-runs only stages whose code, data or
             parameters changed (new data from ``fetch`` flows through the whole DAG).
    retrain  adds ``--force --downstream train``: retrains, evaluates and passes the registry gate
             on the current versioned data even when nothing changed.

Endpoints: ``POST /trigger`` (202 started, 409 busy, 429 cooling down), ``GET /status``,
``GET /health``, ``GET /metrics``. Start with
``uvicorn pipelines.runner.app:create_app --factory --host 0.0.0.0 --port 8100``.

Environment variables:
    RUNNER_COMMAND           base command (default ``python -m pipelines.run``)
    RUNNER_RETRAIN_ARGS      extra arguments for retrain mode
                             (default ``--force --downstream train``)
    RUNNER_COOLDOWN_SECONDS  minimum gap between automatic runs (default 1800)
    RUNNER_LOG_DIR           directory for per-run logs (default ``logs/runner``)
    ALLOW_DIRTY              ``1`` lets retrain runs start on uncommitted changes

A retrain run on a working tree with uncommitted changes is refused before DVC starts:
``dvc repro --force`` removes the train outputs first, so a refusal inside ``train`` would
leave ``models/`` empty.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from pipelines.common.git_info import dirty_files
from pipelines.common.logging_utils import get_logger
from pipelines.tools.republish_metrics import republish_latest

logger = get_logger("pipeline-runner")

TRIGGERS = Counter("footballiq_runner_triggers_total", "Trigger requests received",
                   ["source", "outcome"])
RUNS = Counter("footballiq_runner_runs_total", "Finished pipeline runs", ["status", "mode"])
RUNNING = Gauge("footballiq_runner_running", "1 while a pipeline run is executing")
LAST_DURATION = Gauge("footballiq_runner_last_duration_seconds", "Duration of the last run")
LAST_SUCCESS = Gauge("footballiq_runner_last_success", "1 if the last run succeeded, else 0")
LAST_FINISHED = Gauge("footballiq_runner_last_finished_timestamp_seconds",
                      "Unix time when the last run finished")
# No run has finished yet: NaN instead of 0, so dashboards and alerts do not report a failure.
LAST_SUCCESS.set(float("nan"))
LAST_DURATION.set(float("nan"))


class TriggerBody(BaseModel):
    """Trigger request sent by the backend."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field("manual", min_length=1, max_length=200)
    pipeline_run_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    retrain: bool = False
    source: Literal["manual", "alert"] = "manual"


@dataclass
class RunRecord:
    """One pipeline execution started by the runner."""

    pipeline_run_id: str
    reason: str
    source: str
    retrain: bool
    command: list[str]
    log_file: str
    status: str = "running"
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None
    duration_s: float | None = None
    exit_code: int | None = None


class RunnerBusyError(RuntimeError):
    """A pipeline run is already executing."""


class CoolingDownError(RuntimeError):
    """An automatic trigger arrived within the cool-down period."""

    def __init__(self, remaining: float) -> None:
        """Store the remaining cool-down in seconds."""
        super().__init__(f"cool-down active for {remaining:.0f} s")
        self.remaining = remaining


class PipelineRunner:
    """Starts pipeline runs in a background thread, one at a time."""

    def __init__(self, command: list[str], retrain_args: list[str], log_dir: Path,
                 cooldown_seconds: float, workdir: Path | None = None,
                 history_size: int = 20,
                 dirty_check: Callable[[], list[str] | None] | None = None) -> None:
        """Configure the command, log location, cool-down and the optional dirty-tree check."""
        self.command, self.retrain_args = command, retrain_args
        self.dirty_check = dirty_check
        self.log_dir, self.cooldown_seconds = log_dir, cooldown_seconds
        self.workdir = workdir
        self.current: RunRecord | None = None
        self.history: deque[RunRecord] = deque(maxlen=history_size)
        self._last_finished: float | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def build_command(self, retrain: bool) -> list[str]:
        """Command line for a normal or a retrain run."""
        return [*self.command, *(self.retrain_args if retrain else [])]

    def cooldown_remaining(self) -> float:
        """Seconds until an automatic trigger is accepted again."""
        if self._last_finished is None:
            return 0.0
        return max(0.0, self.cooldown_seconds - (time.monotonic() - self._last_finished))

    def start(self, body: TriggerBody) -> RunRecord:
        """Start a run in the background.

        Raises:
            RunnerBusyError: another run is executing.
            CoolingDownError: automatic trigger inside the cool-down period.
        """
        with self._lock:
            if self.current is not None:
                raise RunnerBusyError("a pipeline run is already executing")
            remaining = self.cooldown_remaining()
            if body.source == "alert" and remaining > 0:
                raise CoolingDownError(remaining)
            run_id = body.pipeline_run_id or "runner-" + datetime.now(UTC).strftime(
                "%Y%m%d-%H%M%S")
            self.log_dir.mkdir(parents=True, exist_ok=True)
            record = RunRecord(pipeline_run_id=run_id, reason=body.reason, source=body.source,
                               retrain=body.retrain, command=self.build_command(body.retrain),
                               log_file=str(self.log_dir / f"{run_id}.log"))
            self.current = record
            RUNNING.set(1)
        logger.info("Starting pipeline run %s (%s, retrain=%s): %s", run_id, body.reason,
                    body.retrain, " ".join(record.command))
        self._thread = threading.Thread(target=self._execute, args=(record,), daemon=True)
        self._thread.start()
        return record

    def _execute(self, record: RunRecord) -> None:
        """Run the command, write its output to the run log and record the outcome."""
        start = time.perf_counter()
        env = {**os.environ, "PIPELINE_RUN_ID": record.pipeline_run_id}
        exit_code = -1
        dirty = self.dirty_check() if record.retrain and self.dirty_check else None
        try:
            with open(record.log_file, "w", encoding="utf-8") as log:
                if dirty:
                    message = ("Retrain refused before DVC started: uncommitted changes in "
                               f"{', '.join(dirty[:10])}. Commit first or set ALLOW_DIRTY=1.")
                    log.write(message + "\n")
                    logger.warning("Pipeline run %s: %s", record.pipeline_run_id, message)
                    exit_code = 3
                else:
                    exit_code = subprocess.run(record.command, cwd=self.workdir, env=env,
                                               stdout=log, stderr=subprocess.STDOUT,
                                               check=False).returncode
        except OSError as exc:
            logger.error("Pipeline run %s could not start: %s", record.pipeline_run_id, exc)
        duration = time.perf_counter() - start
        status = "success" if exit_code == 0 else "failed"
        with self._lock:
            record.status, record.exit_code = status, exit_code
            record.duration_s = round(duration, 1)
            record.finished_at = datetime.now(UTC).isoformat()
            self.history.appendleft(record)
            self.current = None
            self._last_finished = time.monotonic()
        RUNNING.set(0)
        RUNS.labels(status, "retrain" if record.retrain else "normal").inc()
        LAST_DURATION.set(duration)
        LAST_SUCCESS.set(1 if status == "success" else 0)
        LAST_FINISHED.set(time.time())
        logger.info("Pipeline run %s finished: %s (exit %s) in %.0f s", record.pipeline_run_id,
                    status, exit_code, duration)

    def wait(self, timeout: float | None = None) -> None:
        """Block until the current run finishes (used by tests)."""
        if self._thread is not None:
            self._thread.join(timeout)

    def status(self) -> dict[str, Any]:
        """Current run, recent history and cool-down state."""
        with self._lock:
            return {
                "running": self.current is not None,
                "current": asdict(self.current) if self.current else None,
                "history": [asdict(r) for r in self.history],
                "cooldown_remaining_s": round(self.cooldown_remaining(), 1),
            }


def runner_from_env() -> PipelineRunner:
    """Build a runner from environment variables."""
    return PipelineRunner(
        command=shlex.split(os.environ.get("RUNNER_COMMAND", "python -m pipelines.run")),
        retrain_args=shlex.split(os.environ.get("RUNNER_RETRAIN_ARGS",
                                                "--force --downstream train")),
        log_dir=Path(os.environ.get("RUNNER_LOG_DIR", "logs/runner")),
        cooldown_seconds=float(os.environ.get("RUNNER_COOLDOWN_SECONDS", "1800")),
        dirty_check=None if os.environ.get("ALLOW_DIRTY") == "1" else dirty_files,
    )


def republish_when_ready(attempts: int = 12, wait_s: float = 5.0) -> int:
    """Wait for the Pushgateway, then re-push the latest metrics of every pipeline stage.

    A restarted Pushgateway may start empty; this fills Grafana's pipeline panels straight away
    instead of after the next run of each stage. Returns the number of stages pushed (0 when the
    Pushgateway is not configured or never became reachable).
    """
    url = os.environ.get("PUSHGATEWAY_URL", "").strip()
    if not url:
        return 0
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/-/ready", timeout=3):
                return republish_latest()
        except OSError:
            time.sleep(wait_s)
    logger.warning("Pushgateway at %s not reachable; pipeline metrics not re-published", url)
    return 0


def create_app(runner: PipelineRunner | None = None) -> FastAPI:
    """Application factory; ``runner`` can be injected by tests."""
    if runner is None:                         # the real service, not a test
        threading.Thread(target=republish_when_ready, name="republish-metrics",
                         daemon=True).start()
    runner = runner or runner_from_env()
    app = FastAPI(title="FootballIQ pipeline runner", version="1.0")
    app.state.runner = runner

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/status")
    def status() -> dict[str, Any]:
        """Current run, history and cool-down."""
        return runner.status()

    @app.post("/trigger", status_code=202)
    def trigger(body: TriggerBody) -> dict[str, Any]:
        """Start a pipeline run (409 when busy, 429 during the automatic cool-down)."""
        try:
            record = runner.start(body)
        except RunnerBusyError as exc:
            TRIGGERS.labels(body.source, "busy").inc()
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except CoolingDownError as exc:
            TRIGGERS.labels(body.source, "cooldown").inc()
            raise HTTPException(status_code=429, detail=str(exc),
                                headers={"Retry-After": str(int(exc.remaining))}) from exc
        TRIGGERS.labels(body.source, "started").inc()
        return {"accepted": True, "pipeline_run_id": record.pipeline_run_id,
                "command": record.command}

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        """Prometheus scrape endpoint."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
