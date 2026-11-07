"""UI configuration from environment variables (no hard-coded URLs)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class UiConfig:
    """URLs and settings used by the UI."""

    api_base_url: str
    request_timeout: float
    grafana_url: str
    mlflow_url: str
    metrics_port: int


def load_config() -> UiConfig:
    """Read the UI configuration.

    ``API_BASE_URL`` is the backend address seen from the UI container; ``GRAFANA_URL`` and
    ``MLFLOW_URL`` are the addresses seen from the user's browser.
    """
    return UiConfig(
        api_base_url=os.environ.get("API_BASE_URL", "http://localhost:8000/api/v1").rstrip("/"),
        request_timeout=float(os.environ.get("API_TIMEOUT_SECONDS", "15")),
        grafana_url=os.environ.get("GRAFANA_URL", "http://localhost:3000").rstrip("/"),
        mlflow_url=os.environ.get("MLFLOW_URL", "http://localhost:5000").rstrip("/"),
        metrics_port=int(os.environ.get("FRONTEND_METRICS_PORT", "9101")),
    )
