"""Supervisor for ``mlflow models serve`` that follows the registry ``champion`` alias.

The loop polls the model registry. When the alias points to a new version (new deployment or
rollback), the running MLflow scoring server is stopped and restarted on that version. No
Docker socket is needed: deployment and rollback are just alias moves in the registry.

The supervisor also exposes Prometheus metrics for the scoring server (which has no metrics
endpoint of its own): served version, ``/ping`` health and latency, restarts, and CPU and
memory of the whole scoring process tree.

Environment variables:
    MODEL_NAME                 registered model name (default footballiq-role-classifier)
    MODEL_ALIAS                alias to serve (default champion)
    MODEL_SERVER_PORT          scoring port (default 5001)
    MODEL_SERVER_WORKERS       scoring workers (default 2)
    MODEL_SERVER_METRICS_PORT  Prometheus metrics port (default 9102, 0 disables)
    POLL_SECONDS               registry polling interval (default 30)
    HEALTH_SECONDS             scoring server health probe interval (default 5)
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from types import FrameType

import psutil
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from prometheus_client import REGISTRY, Counter, Gauge, Histogram, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import Collector

from pipelines.common.logging_utils import get_logger

logger = get_logger("model-server")

SERVED_VERSION = Gauge("footballiq_model_server_served_version",
                       "Registry version being served (0 = none)")
SERVER_UP = Gauge("footballiq_model_server_up", "1 if the scoring server answers /ping")
PING_SECONDS = Histogram("footballiq_model_server_ping_seconds",
                         "Latency of the scoring server health probe",
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
RESTARTS = Counter("footballiq_model_server_restarts_total",
                   "Scoring server (re)starts", ["reason"])


class ServerSupervisor:
    """Start, stop and restart the MLflow scoring server process."""

    def __init__(self, model_name: str, alias: str, port: int, workers: int) -> None:
        """Store serving settings; no process is started yet."""
        self.model_name, self.alias = model_name, alias
        self.port, self.workers = port, workers
        self.process: subprocess.Popen[bytes] | None = None
        self.version: str | None = None

    def command(self, version: str) -> list[str]:
        """Command line of the MLflow scoring server for ``version``."""
        return ["mlflow", "models", "serve", "-m", f"models:/{self.model_name}/{version}",
                "--host", "0.0.0.0", "--port", str(self.port), "--workers", str(self.workers),
                "--env-manager", "local"]

    def start(self, version: str, reason: str = "deploy") -> None:
        """Serve ``version`` of the registered model."""
        logger.info("Starting scoring server for %s version %s (%s)", self.model_name,
                    version, reason)
        self.process = subprocess.Popen(self.command(version))
        self.version = version
        RESTARTS.labels(reason).inc()
        SERVED_VERSION.set(float(version) if version.isdigit() else 0.0)

    def stop(self) -> None:
        """Terminate the scoring server gracefully."""
        if self.process and self.process.poll() is None:
            logger.info("Stopping scoring server (version %s)", self.version)
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def crashed(self) -> bool:
        """True when a started server process has exited."""
        return self.process is not None and self.process.poll() is not None

    def processes(self) -> list[psutil.Process]:
        """The scoring server process and all its children (uvicorn workers)."""
        if self.process is None or self.process.poll() is not None:
            return []
        try:
            root = psutil.Process(self.process.pid)
            return [root, *root.children(recursive=True)]
        except psutil.Error:
            return []


class ScoringProcessCollector(Collector):
    """Prometheus collector for CPU and memory of the scoring server process tree."""

    def __init__(self, supervisor: ServerSupervisor) -> None:
        """Collect from the processes managed by ``supervisor``."""
        self.supervisor = supervisor

    def collect(self) -> Iterator[GaugeMetricFamily | CounterMetricFamily]:
        """Sum resident memory and CPU time over the process tree."""
        rss, cpu, count = 0.0, 0.0, 0
        for proc in self.supervisor.processes():
            try:
                with proc.oneshot():
                    rss += proc.memory_info().rss
                    times = proc.cpu_times()
                    cpu += times.user + times.system
                    count += 1
            except psutil.Error:
                continue
        yield GaugeMetricFamily("footballiq_model_server_resident_memory_bytes",
                                "Resident memory of the scoring server process tree", value=rss)
        yield CounterMetricFamily("footballiq_model_server_cpu_seconds",
                                  "CPU time of the scoring server process tree", value=cpu)
        yield GaugeMetricFamily("footballiq_model_server_processes",
                                "Processes in the scoring server tree", value=count)


def ping(port: int, timeout: float = 3.0) -> float | None:
    """Probe ``/ping`` of the local scoring server; return the latency or ``None``."""
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=timeout) as resp:
            if resp.status != 200:
                return None
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return time.perf_counter() - start


def probe_health(supervisor: ServerSupervisor) -> bool:
    """Update the health metrics from one ``/ping`` probe; return True when healthy."""
    latency = ping(supervisor.port) if supervisor.process is not None else None
    SERVER_UP.set(1.0 if latency is not None else 0.0)
    if latency is not None:
        PING_SECONDS.observe(latency)
    return latency is not None


def champion_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Return the version behind ``alias`` or ``None`` when unavailable."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException as exc:
        logger.info("No '%s' alias for %s yet (%s)", alias, name, exc.error_code)
    except Exception as exc:  # noqa: BLE001 - registry may be temporarily unreachable
        logger.warning("Registry not reachable: %s", exc)
    return None


def reconcile(supervisor: ServerSupervisor, target: str | None) -> None:
    """Start, restart or keep the scoring server so that it serves ``target``."""
    if not target:
        return
    if supervisor.crashed():
        logger.error("Scoring server exited unexpectedly; restarting")
        supervisor.stop()
        supervisor.start(target, reason="crash")
    elif target != supervisor.version:
        supervisor.stop()
        supervisor.start(target, reason="deploy")


def main() -> None:
    """Supervise the scoring server until SIGTERM."""
    supervisor = ServerSupervisor(
        model_name=os.environ.get("MODEL_NAME", "footballiq-role-classifier"),
        alias=os.environ.get("MODEL_ALIAS", "champion"),
        port=int(os.environ.get("MODEL_SERVER_PORT", "5001")),
        workers=int(os.environ.get("MODEL_SERVER_WORKERS", "2")),
    )
    poll = float(os.environ.get("POLL_SECONDS", "30"))
    health_every = float(os.environ.get("HEALTH_SECONDS", "5"))
    metrics_port = int(os.environ.get("MODEL_SERVER_METRICS_PORT", "9102"))
    if metrics_port:
        REGISTRY.register(ScoringProcessCollector(supervisor))
        start_http_server(metrics_port)
        logger.info("Metrics on port %d", metrics_port)
    client = MlflowClient()
    running = True

    def _shutdown(signum: int, _frame: FrameType | None) -> None:
        nonlocal running
        logger.info("Signal %s received, shutting down", signum)
        running = False

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    next_poll = next_probe = 0.0
    while running:
        now = time.monotonic()
        if now >= next_poll:
            reconcile(supervisor, champion_version(client, supervisor.model_name,
                                                   supervisor.alias))
            next_poll = now + poll
        if now >= next_probe:
            probe_health(supervisor)
            next_probe = now + health_every
        time.sleep(1)
    supervisor.stop()
    sys.exit(0)


if __name__ == "__main__":
    main()
