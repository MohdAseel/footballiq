"""Supervisor for ``mlflow models serve`` that follows the registry ``champion`` alias.

The loop polls the model registry. When the alias points to a new version (new deployment or
rollback), the running MLflow scoring server is stopped and restarted on that version. No
Docker socket is needed: deployment and rollback are just alias moves in the registry.

Environment variables:
    MODEL_NAME            registered model name (default footballiq-role-classifier)
    MODEL_ALIAS           alias to serve (default champion)
    MODEL_SERVER_PORT     scoring port (default 5001)
    MODEL_SERVER_WORKERS  scoring workers (default 2)
    POLL_SECONDS          registry polling interval (default 30)
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from types import FrameType

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pipelines.common.logging_utils import get_logger

logger = get_logger("model-server")


class ServerSupervisor:
    """Start, stop and restart the MLflow scoring server process."""

    def __init__(self, model_name: str, alias: str, port: int, workers: int) -> None:
        """Store serving settings; no process is started yet."""
        self.model_name, self.alias = model_name, alias
        self.port, self.workers = port, workers
        self.process: subprocess.Popen[bytes] | None = None
        self.version: str | None = None

    def start(self, version: str) -> None:
        """Serve ``version`` of the registered model."""
        uri = f"models:/{self.model_name}/{version}"
        cmd = ["mlflow", "models", "serve", "-m", uri, "--host", "0.0.0.0",
               "--port", str(self.port), "--workers", str(self.workers),
               "--env-manager", "local"]
        logger.info("Starting scoring server for %s", uri)
        self.process = subprocess.Popen(cmd)
        self.version = version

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


def champion_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Return the version behind ``alias`` or ``None`` when unavailable."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException as exc:
        logger.info("No '%s' alias for %s yet (%s)", alias, name, exc.error_code)
    except Exception as exc:  # noqa: BLE001 - registry may be temporarily unreachable
        logger.warning("Registry not reachable: %s", exc)
    return None


def main() -> None:
    """Supervise the scoring server until SIGTERM."""
    supervisor = ServerSupervisor(
        model_name=os.environ.get("MODEL_NAME", "footballiq-role-classifier"),
        alias=os.environ.get("MODEL_ALIAS", "champion"),
        port=int(os.environ.get("MODEL_SERVER_PORT", "5001")),
        workers=int(os.environ.get("MODEL_SERVER_WORKERS", "2")),
    )
    poll = float(os.environ.get("POLL_SECONDS", "30"))
    client = MlflowClient()
    running = True

    def _shutdown(signum: int, _frame: FrameType | None) -> None:
        nonlocal running
        logger.info("Signal %s received, shutting down", signum)
        running = False

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    while running:
        target = champion_version(client, supervisor.model_name, supervisor.alias)
        if target and (target != supervisor.version or supervisor.crashed()):
            if supervisor.crashed():
                logger.error("Scoring server exited unexpectedly; restarting")
            supervisor.stop()
            supervisor.start(target)
        for _ in range(int(poll)):
            if not running:
                break
            time.sleep(1)
    supervisor.stop()
    sys.exit(0)


if __name__ == "__main__":
    main()
