"""Integration tests: each service's contract with its neighbours (live stack required)."""

from __future__ import annotations

import httpx
import pytest

from tests.conftest import Stack, wait_for

pytestmark = pytest.mark.integration

ROLES = {"CB", "FB", "DM", "CM", "AM", "W", "CF"}


def _metric(text: str, name: str) -> float | None:
    """Value of an unlabelled metric in Prometheus text format."""
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    return None


def test_mlflow_registry_has_champion(stack: Stack, http: httpx.Client) -> None:
    assert http.get(f"{stack.mlflow}/health").status_code == 200
    alias = http.get(f"{stack.mlflow}/api/2.0/mlflow/registered-models/alias",
                     params={"name": "footballiq-role-classifier", "alias": "champion"})
    assert alias.status_code == 200 and alias.json()["model_version"]["version"]
    assert "mlflow_http_request_total" in http.get(f"{stack.mlflow}/metrics").text


def test_model_server_invocation_contract(stack: Stack, http: httpx.Client,
                                          player_key: str) -> None:
    assert http.get(f"{stack.model_server}/ping").status_code == 200
    profile = http.get(f"{stack.api}/players/{player_key}").json()
    row = {f["feature"]: float(f["value"]) for f in profile["features"]}
    body = {"dataframe_split": {"columns": list(row), "data": [list(row.values())]}}
    response = http.post(f"{stack.model_server}/invocations", json=body)
    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["predicted_role"] in ROLES
    probs = [v for k, v in prediction.items() if k.startswith("prob__")]
    assert len(probs) == len(ROLES) and abs(sum(probs) - 1) < 1e-6
    assert any(k.startswith("contrib__") for k in prediction)


def test_backend_serves_the_champion_version(stack: Stack, http: httpx.Client) -> None:
    ready = http.get(f"{stack.api}/ready").json()
    assert ready["ready"] is True
    served = http.get(f"{stack.api}/model/info").json()["version"]
    metrics = http.get(f"{stack.model_server_metrics}/metrics").text
    assert float(served) == _metric(metrics, "footballiq_model_server_served_version")


def test_runner_reachable_through_backend(stack: Stack, http: httpx.Client) -> None:
    status = http.get(f"{stack.runner}/status").json()
    assert set(status) >= {"running", "history", "cooldown_remaining_s"}
    assert http.get(f"{stack.api}/pipeline/runner").json()["available"] is True


def test_prometheus_scrapes_every_target(stack: Stack, http: httpx.Client) -> None:
    def all_up() -> list[str] | None:
        active = http.get(f"{stack.prometheus}/api/v1/targets").json()["data"]["activeTargets"]
        if all(t["health"] == "up" for t in active):
            return [t["labels"]["job"] for t in active]
        return None

    jobs = wait_for(all_up, timeout=60)
    assert {"backend", "frontend", "model-server", "pipeline-runner", "mlflow",
            "pushgateway"} <= set(jobs)


def test_alert_rules_and_alertmanager_route(stack: Stack, http: httpx.Client) -> None:
    groups = http.get(f"{stack.prometheus}/api/v1/rules").json()["data"]["groups"]
    names = {r["name"] for g in groups for r in g["rules"]}
    assert {"FeatureDriftHigh", "HighErrorRate", "HighLatencyP95", "TargetDown",
            "PipelineStageFailed"} <= names
    status = http.get(f"{stack.alertmanager}/api/v2/status").json()
    config = status["config"]["original"]   # webhook URLs are masked as <secret>
    assert "receiver: backend" in config and "webhook_configs" in config


def test_grafana_dashboards_are_provisioned(stack: Stack, http: httpx.Client) -> None:
    found = http.get(f"{stack.grafana}/api/search", params={"tag": "footballiq"}).json()
    assert {d["uid"] for d in found} >= {"fiq-service-health", "fiq-model-drift",
                                         "fiq-pipeline"}


@pytest.mark.slow
def test_model_server_follows_alias_switch(stack: Stack, http: httpx.Client) -> None:
    """A rollback moves the alias; model server and backend switch over, then switch back."""
    versions = http.get(f"{stack.api}/models/versions").json()
    if len(versions) < 2:
        pytest.skip("needs at least two registered model versions")
    original = http.get(f"{stack.api}/model/info").json()["version"]
    target = next(v["version"] for v in versions if v["version"] != original)

    def serves(version: str) -> bool:
        metrics = http.get(f"{stack.model_server_metrics}/metrics").text
        healthy = _metric(metrics, "footballiq_model_server_up") == 1
        served = _metric(metrics, "footballiq_model_server_served_version") == float(version)
        return healthy and served and http.get(
            f"{stack.api}/model/info").json()["version"] == version

    assert http.post(f"{stack.api}/models/rollback",
                     json={"version": int(target)}).status_code == 200
    try:
        wait_for(lambda: serves(target), timeout=240, interval=5)
    finally:
        http.post(f"{stack.api}/models/rollback", json={"version": int(original)})
    wait_for(lambda: serves(original), timeout=240, interval=5)
