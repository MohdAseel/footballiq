"""Pipeline status from MLflow (stage runs) and the DVC DAG from ``dvc.yaml``."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from app.core.errors import ServiceUnavailableError, UpstreamError

logger = logging.getLogger(__name__)

# Used when dvc.yaml is not mounted into the container.
FALLBACK_EDGES = [
    ("fetch", "validate_raw"), ("fetch", "preprocess"), ("validate_raw", "preprocess"),
    ("preprocess", "features"), ("features", "eda"), ("features", "split"),
    ("features", "train"), ("split", "train"), ("split", "evaluate"), ("train", "evaluate"),
    ("train", "register"), ("evaluate", "register"),
]


def _iso(value: str | None) -> datetime | None:
    """Parse an ISO timestamp tag."""
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def _paths(entries: list[Any] | None) -> list[str]:
    """Flatten DVC ``outs``/``metrics``/``deps`` entries into path strings."""
    result = []
    for entry in entries or []:
        result.append(next(iter(entry)) if isinstance(entry, dict) else str(entry))
    return result


def dag_from_dvc_yaml(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    """Build (stages, edges) from ``dvc.yaml``: an edge A->B when B depends on an output of A."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    stages = spec.get("stages", {})
    outputs = {name: _paths(s.get("outs")) + _paths(s.get("metrics")) + _paths(s.get("plots"))
               for name, s in stages.items()}
    edges: set[tuple[str, str]] = set()
    for consumer, stage in stages.items():
        for dep in _paths(stage.get("deps")):
            for producer, outs in outputs.items():
                if producer != consumer and any(
                        dep == o or dep.startswith(o + "/") for o in outs):
                    edges.add((producer, consumer))
    return list(stages), sorted(edges)


class PipelineService:
    """Reads stage executions recorded by ``pipelines.common.stage`` in MLflow."""

    def __init__(self, client: MlflowClient, experiment: str, dvc_yaml: Path,
                 runner_url: str, timeout: float) -> None:
        """Bind the service to the pipeline experiment and optional runner."""
        self.client, self.experiment = client, experiment
        self.dvc_yaml, self.runner_url, self.timeout = dvc_yaml, runner_url.rstrip("/"), timeout

    def runs(self, limit: int, status: str | None = None) -> list[dict[str, Any]]:
        """Most recent stage executions, optionally filtered by status."""
        try:
            exp = self.client.get_experiment_by_name(self.experiment)
            if exp is None:
                return []
            query = f"tags.status = '{status}'" if status else ""
            found = self.client.search_runs([exp.experiment_id], filter_string=query,
                                            order_by=["attributes.start_time DESC"],
                                            max_results=limit)
        except MlflowException as exc:
            raise UpstreamError(f"Tracking server unavailable: {exc}") from exc
        result = []
        for run in found:
            tags, metrics = run.data.tags, dict(run.data.metrics)
            result.append({
                "run_id": run.info.run_id,
                "stage": tags.get("stage", run.info.run_name or "unknown"),
                "status": tags.get("status", run.info.status.lower()),
                "pipeline_run_id": tags.get("pipeline_run_id"),
                "started_at": _iso(tags.get("started_at")),
                "finished_at": _iso(tags.get("finished_at")),
                "duration_s": metrics.pop("duration_s", None),
                "git_commit": tags.get("git_commit"),
                "host_os": tags.get("host_os"),
                "metrics": metrics,
                "error": tags.get("error"),
            })
        return result

    def stages(self) -> list[dict[str, Any]]:
        """Per-stage summary: last status, counts, last error and metrics."""
        names, _ = self.graph()
        history = self.runs(limit=500)
        summary = []
        for name in names + ["pipeline"]:
            runs = [r for r in history if r["stage"] == name]
            last = runs[0] if runs else None
            summary.append({
                "stage": name,
                "last_status": last["status"] if last else None,
                "last_run_at": last["started_at"] if last else None,
                "last_duration_s": last["duration_s"] if last else None,
                "successes": sum(r["status"] == "success" for r in runs),
                "failures": sum(r["status"] == "failed" for r in runs),
                "last_error": next((r["error"] for r in runs if r["error"]), None),
                "metrics": last["metrics"] if last else {},
            })
        return summary

    def graph(self) -> tuple[list[str], list[tuple[str, str]]]:
        """Stages and edges of the DVC DAG."""
        if self.dvc_yaml.exists():
            try:
                return dag_from_dvc_yaml(self.dvc_yaml)
            except (OSError, yaml.YAMLError) as exc:
                logger.warning("Could not parse %s: %s", self.dvc_yaml, exc)
        names = list(dict.fromkeys(s for edge in FALLBACK_EDGES for s in edge))
        return names, FALLBACK_EDGES

    def dag(self) -> dict[str, Any]:
        """DAG with the latest status of each stage."""
        names, edges = self.graph()
        try:
            latest = {s["stage"]: s["last_status"] for s in self.stages()}
        except UpstreamError:
            latest = {}
        return {
            "nodes": [{"id": n, "status": latest.get(n)} for n in names],
            "edges": [{"source": a, "target": b} for a, b in edges],
        }

    def trigger(self, reason: str, retrain: bool = False,
                source: str = "manual") -> dict[str, Any]:
        """Ask the pipeline runner to execute the DVC pipeline.

        Args:
            reason: free text stored with the run.
            retrain: force train -> evaluate -> register even if no input changed.
            source: ``manual`` (console) or ``alert`` (Alertmanager, subject to cool-down).

        Raises:
            ServiceUnavailableError: no runner configured or runner unreachable.
        """
        if not self.runner_url:
            raise ServiceUnavailableError(
                "Automatic pipeline runs are not enabled in this deployment.")
        prefix = "alert-" if source == "alert" else "api-"
        run_id = prefix + datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        try:
            response = httpx.post(f"{self.runner_url}/trigger", timeout=self.timeout,
                                  json={"reason": reason, "pipeline_run_id": run_id,
                                        "retrain": retrain, "source": source})
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError("The pipeline runner is not reachable.") from exc
        if response.status_code == 409:
            return {"accepted": False, "message": "A pipeline run is already in progress.",
                    "pipeline_run_id": None}
        if response.status_code == 429:
            minutes = int(response.headers.get("Retry-After", "0")) // 60
            return {"accepted": False,
                    "message": "Automatic retraining ran recently; the next automatic run is "
                               f"allowed in about {minutes} min.",
                    "pipeline_run_id": None}
        if response.status_code >= 400:
            raise UpstreamError(f"Pipeline runner error ({response.status_code}).")
        kind = "Retraining" if retrain else "Pipeline run"
        return {"accepted": True, "message": f"{kind} started ({run_id}).",
                "pipeline_run_id": run_id}

    def runner_status(self) -> dict[str, Any]:
        """State of the pipeline runner; never raises (the console shows the message)."""
        if not self.runner_url:
            return {"available": False,
                    "message": "Automatic pipeline runs are not enabled in this deployment."}
        try:
            response = httpx.get(f"{self.runner_url}/status", timeout=self.timeout)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Pipeline runner status unavailable: %s", exc)
            return {"available": False, "message": "The pipeline runner is not reachable."}
        return {"available": True, "message": None, **response.json()}
