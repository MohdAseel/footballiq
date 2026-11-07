"""Fixtures for integration and end-to-end tests.

These tests talk to the running services (``docker compose up -d``) and are skipped unless
``STACK_TESTS=1``. Run them from the pipeline container, which joins the compose network::

    docker compose run --rm --no-deps -e STACK_TESTS=1 pipeline pytest tests -q

Service addresses default to the compose service names and can be overridden with environment
variables (``FIQ_API_URL``, ``FIQ_MODEL_SERVER_URL``, ...).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

ENABLED = os.environ.get("STACK_TESTS") == "1"


@dataclass(frozen=True)
class Stack:
    """Base URLs of the running services."""

    api: str
    model_server: str
    model_server_metrics: str
    mlflow: str
    runner: str
    prometheus: str
    alertmanager: str
    grafana: str
    frontend: str


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip stack tests unless explicitly enabled."""
    if ENABLED:
        return
    skip = pytest.mark.skip(reason="needs the running stack: set STACK_TESTS=1")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def stack() -> Stack:
    """Service URLs (compose network names by default)."""
    env = os.environ.get
    return Stack(
        api=env("FIQ_API_URL", "http://backend:8000/api/v1"),
        model_server=env("FIQ_MODEL_SERVER_URL", "http://model-server:5001"),
        model_server_metrics=env("FIQ_MODEL_SERVER_METRICS_URL", "http://model-server:9102"),
        mlflow=env("FIQ_MLFLOW_URL", "http://mlflow:5000"),
        runner=env("FIQ_RUNNER_URL", "http://pipeline-runner:8100"),
        prometheus=env("FIQ_PROMETHEUS_URL", "http://prometheus:9090"),
        alertmanager=env("FIQ_ALERTMANAGER_URL", "http://alertmanager:9093"),
        grafana=env("FIQ_GRAFANA_URL", "http://grafana:3000"),
        frontend=env("FIQ_FRONTEND_URL", "http://frontend:8501"),
    )


@pytest.fixture(scope="session")
def http() -> Iterator[httpx.Client]:
    """Shared HTTP client."""
    with httpx.Client(timeout=30.0) as client:
        yield client


@pytest.fixture(scope="session")
def player_key(stack: Stack, http: httpx.Client) -> str:
    """Key of a well-known player in the data (N'Golo Kante, Leicester City 2015/16)."""
    results = http.get(f"{stack.api}/players", params={"query": "Kante"}).json()["results"]
    assert results, "expected N'Golo Kante in the player table"
    return results[0]["player_key"]


def wait_for(check: Callable[[], Any], timeout: float, interval: float = 2.0) -> Any:
    """Poll ``check`` until it returns a truthy value or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            value = check()
            if value:
                return value
        except (httpx.HTTPError, KeyError, ValueError, IndexError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"condition not met within {timeout:.0f} s")
        time.sleep(interval)
