"""REST client for the FootballIQ backend. The UI uses nothing else to reach the system."""

from __future__ import annotations

import time
from typing import Any

import httpx

from ui.metrics import BACKEND_LATENCY, BACKEND_REQUESTS

UNREACHABLE = ("The FootballIQ service is not reachable right now. "
               "Please check that it is running and try again in a moment.")


def _set(values: dict[str, Any]) -> dict[str, Any]:
    """Drop unset (``None`` or empty) query parameters."""
    return {k: v for k, v in values.items() if v not in (None, "")}


class ApiError(Exception):
    """User-presentable error raised for any failed backend call."""

    def __init__(self, message: str, status: int | None = None,
                 details: list[dict[str, Any]] | None = None) -> None:
        """Store the friendly message, HTTP status and optional field details."""
        super().__init__(message)
        self.message, self.status, self.details = message, status, details or []


class ApiClient:
    """Thin typed wrapper around the backend's ``/api/v1`` endpoints."""

    def __init__(self, base_url: str, timeout: float = 15.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        """Create the HTTP client (``transport`` allows tests to inject fakes)."""
        self._client = httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=timeout,
                                    transport=transport)

    def _call(self, name: str, method: str, path: str, **kwargs: Any) -> Any:
        """Perform a request and translate failures into :class:`ApiError`."""
        start = time.perf_counter()
        status = "error"
        try:
            response = self._client.request(method, path.lstrip("/"), **kwargs)
            status = str(response.status_code)
        except httpx.TimeoutException as exc:
            raise ApiError("The service took too long to answer. Please try again.") from exc
        except httpx.HTTPError as exc:
            raise ApiError(UNREACHABLE) from exc
        finally:
            BACKEND_REQUESTS.labels(name, status).inc()
            BACKEND_LATENCY.labels(name).observe(time.perf_counter() - start)
        if response.status_code >= 400:
            try:
                error = response.json().get("error", {})
            except ValueError:
                error = {}
            raise ApiError(error.get("message") or f"Request failed ({response.status_code}).",
                           response.status_code, error.get("details"))
        return response.json()

    # ----- health / players / predictions -------------------------------------------------
    def ready(self) -> dict[str, Any]:
        """Readiness of the backend and model server."""
        return self._call("ready", "GET", "ready")

    def search_players(self, query: str, limit: int = 25,
                       **filters: str | None) -> list[dict[str, Any]]:
        """Players matching ``query``; optional ``domain``, ``competition``, ``season``."""
        params = {"query": query, "limit": limit, **_set(filters)}
        return self._call("search_players", "GET", "players", params=params)["results"]

    def player_profile(self, key: str) -> dict[str, Any]:
        """Profile of one player-season."""
        return self._call("player_profile", "GET", f"players/{key}")

    def predict_player(self, key: str) -> dict[str, Any]:
        """Role prediction for an existing player."""
        return self._call("predict_player", "GET", f"players/{key}/predict")

    def predict(self, stats: dict[str, float], player_name: str | None = None) -> dict[str, Any]:
        """Role prediction for manually entered stats."""
        return self._call("predict", "POST", "predict",
                          json={"stats": stats, "player_name": player_name or None})

    def similar(self, key: str, k: int = 10, same_role: bool = False,
                **filters: str | None) -> dict[str, Any]:
        """Players most similar to ``key``; candidates optionally filtered."""
        params = {"k": k, "same_role": str(same_role).lower(), **_set(filters)}
        return self._call("similar", "GET", f"players/{key}/similar", params=params)

    def heatmap(self, key: str) -> dict[str, Any]:
        """Touch share per pitch zone of one player-season."""
        return self._call("heatmap", "GET", f"players/{key}/heatmap")

    def timeline(self, key: str) -> dict[str, Any]:
        """All seasons of the same player with role probabilities."""
        return self._call("timeline", "GET", f"players/{key}/timeline")

    def compare(self, key_a: str, key_b: str) -> dict[str, Any]:
        """Two player-seasons side by side."""
        return self._call("compare", "GET", "compare", params={"a": key_a, "b": key_b})

    def misfits(self, competition: str | None, min_confidence: float,
                limit: int) -> dict[str, Any]:
        """Players whose statistics fit another role than the listed one."""
        params = {"min_confidence": min_confidence, "limit": limit,
                  **_set({"competition": competition})}
        return self._call("misfits", "GET", "insights/misfits", params=params)

    def filters(self) -> dict[str, list[str]]:
        """Available domains, competitions and seasons."""
        return self._call("filters", "GET", "filters")

    # ----- reference data -----------------------------------------------------------------
    def features(self) -> list[dict[str, Any]]:
        """Feature labels, ranges and defaults."""
        return self._call("features", "GET", "features")

    def roles(self) -> list[dict[str, Any]]:
        """All roles."""
        return self._call("roles", "GET", "roles")

    def role_profile(self, role: str) -> dict[str, Any]:
        """Typical stat sheet of a role."""
        return self._call("role_profile", "GET", f"roles/{role}/profile")

    # ----- models / pipeline / monitoring -------------------------------------------------
    def model_info(self) -> dict[str, Any]:
        """Currently served model."""
        return self._call("model_info", "GET", "model/info")

    def model_versions(self) -> list[dict[str, Any]]:
        """Registered model versions."""
        return self._call("model_versions", "GET", "models/versions")

    def model_card(self, version: int) -> dict[str, Any]:
        """Model card of a registered version."""
        return self._call("model_card", "GET", f"models/{version}/card")

    def rollback(self, version: int | None = None) -> dict[str, Any]:
        """Serve an earlier model version."""
        return self._call("rollback", "POST", "models/rollback", json={"version": version})

    def pipeline_dag(self) -> dict[str, Any]:
        """Pipeline DAG with stage status."""
        return self._call("pipeline_dag", "GET", "pipeline/dag")

    def pipeline_runs(self, limit: int = 100, status: str | None = None) -> dict[str, Any]:
        """Recent stage executions."""
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        return self._call("pipeline_runs", "GET", "pipeline/runs", params=params)

    def pipeline_stages(self) -> list[dict[str, Any]]:
        """Per-stage summary."""
        return self._call("pipeline_stages", "GET", "pipeline/stages")

    def trigger_pipeline(self, reason: str, retrain: bool = False) -> dict[str, Any]:
        """Start a pipeline run; ``retrain`` forces training on the current data."""
        return self._call("trigger", "POST", "pipeline/trigger",
                          json={"reason": reason, "retrain": retrain})

    def runner_status(self) -> dict[str, Any]:
        """State of the pipeline runner (current and recent runs)."""
        return self._call("runner_status", "GET", "pipeline/runner")

    def drift(self) -> dict[str, Any]:
        """Input drift report."""
        return self._call("drift", "GET", "monitoring/drift")
