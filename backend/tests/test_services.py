"""Unit tests for backend services: bundle integrity, model client, drift, DAG parsing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from app.core.errors import (
    ModelError,
    ModelUnavailableError,
    ServiceUnavailableError,
    UpstreamError,
)
from app.services.bundle import BundleIntegrityError, load_bundle_dir
from app.services.drift import DriftMonitor, psi
from app.services.model_client import ModelClient
from app.services.pipeline import PipelineService, dag_from_dvc_yaml
from app.services.players import normalise
from app.services.registry import RegistryService

REPO = Path(__file__).resolve().parents[2]


def test_bundle_checksum_mismatch(bundle_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "bundle"
    shutil.copytree(bundle_dir, copy)
    load_bundle_dir(copy, source="test")                       # intact copy loads
    meta = json.loads((copy / "feature_meta.json").read_text())
    meta["classes"] = ["tampered"]
    (copy / "feature_meta.json").write_text(json.dumps(meta))
    with pytest.raises(BundleIntegrityError, match="feature_meta"):
        load_bundle_dir(copy, source="test")


def _client(handler) -> ModelClient:
    return ModelClient("http://model", timeout=1, transport=httpx.MockTransport(handler))


def test_model_client_success_and_payload() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"predictions": [{"predicted_role": "CB"}]})

    out = _client(handler).predict(pd.DataFrame({"a": [1]}))
    assert out.iloc[0]["predicted_role"] == "CB"
    assert seen["dataframe_split"] == {"columns": ["a"], "data": [[1.0]]}   # ints sent as doubles


def test_model_client_errors() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ModelUnavailableError):
        _client(down).predict(pd.DataFrame({"a": [1.0]}))
    with pytest.raises(ModelError):
        _client(lambda r: httpx.Response(500, text="boom")).predict(pd.DataFrame({"a": [1.0]}))
    with pytest.raises(ModelError, match="unexpected"):
        _client(lambda r: httpx.Response(200, json={"predictions": []})).predict(
            pd.DataFrame({"a": [1.0]}))
    assert _client(lambda r: httpx.Response(200)).ready() is True
    assert _client(down).ready() is False


def test_psi_values() -> None:
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.2


def test_drift_monitor_stable_vs_shifted() -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, 5000)
    edges = np.quantile(train, np.linspace(0, 1, 11))[1:-1]
    reference = {"x": {"edges": edges.tolist(), "expected": [0.1] * 10}}
    stable = DriftMonitor(reference, window=500, min_samples=50, threshold=0.2)
    shifted = DriftMonitor(reference, window=500, min_samples=50, threshold=0.2)
    for value in rng.normal(0, 1, 400):
        stable.add({"x": value})
    for value in rng.normal(2, 1, 400):
        shifted.add({"x": value})
    assert stable.report()["max_psi"] < 0.1
    assert shifted.report()["drifted_features"] == ["x"]


def test_dag_from_real_dvc_yaml() -> None:
    stages, edges = dag_from_dvc_yaml(REPO / "dvc.yaml")
    assert stages[0] == "fetch" and "register" in stages
    for edge in [("fetch", "validate_raw"), ("preprocess", "features"), ("split", "train"),
                 ("train", "evaluate"), ("evaluate", "register")]:
        assert edge in edges


def test_normalise() -> None:
    assert normalise("  Mesut Özil ") == "mesut ozil"


def test_new_bundle_resets_drift_and_publishes_model_metrics(bundle_dir: Path) -> None:
    from prometheus_client import REGISTRY

    from app.services.bundle import load_bundle_dir as load
    from backend.tests.conftest import make_services

    services = make_services(bundle_dir)
    services.refresh()
    features = services.store.feature_frame(services.store.search("", 1)[0]["player_key"])
    for _ in range(6):
        services.drift.add({f: v * 50 for f, v in features.iloc[0].to_dict().items()})
    services.evaluate_drift()
    assert REGISTRY.get_sample_value("footballiq_drift_max_psi") > 0.2
    services._install(load(bundle_dir, source="test", version="2"),
                      tags={"test_macro_f1": "0.81", "git_commit": "abc"})
    assert REGISTRY.get_sample_value("footballiq_drift_max_psi") == 0
    assert REGISTRY.get_sample_value("footballiq_model_test_metric",
                                     {"metric": "macro_f1"}) == pytest.approx(0.81)
    assert services.drift.report()["window_size"] == 0


def _pipeline_service(monkeypatch: pytest.MonkeyPatch, response: httpx.Response | Exception,
                      url: str = "http://runner:8100") -> PipelineService:
    def fake(*_args: object, **_kwargs: object) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(httpx, "post", fake)
    monkeypatch.setattr(httpx, "get", fake)
    return PipelineService(client=None,  # type: ignore[arg-type]
                           experiment="x", dvc_yaml=Path("missing.yaml"),
                           runner_url=url, timeout=1.0)


def test_trigger_maps_runner_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _pipeline_service(monkeypatch, httpx.Response(202, json={"accepted": True}))
    result = started.trigger("drift", retrain=True, source="alert")
    assert result["accepted"] and result["pipeline_run_id"].startswith("alert-")
    busy = _pipeline_service(monkeypatch, httpx.Response(409))
    assert busy.trigger("x")["accepted"] is False
    cooling = _pipeline_service(monkeypatch, httpx.Response(429, headers={"Retry-After": "600"}))
    assert "10 min" in cooling.trigger("x", source="alert")["message"]
    broken = _pipeline_service(monkeypatch, httpx.Response(500))
    with pytest.raises(UpstreamError):
        broken.trigger("x")
    down = _pipeline_service(monkeypatch, httpx.ConnectError("refused"))
    with pytest.raises(ServiceUnavailableError):
        down.trigger("x")


def test_runner_status_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    ok = _pipeline_service(monkeypatch, httpx.Response(
        200, json={"running": False, "current": None, "history": [], "cooldown_remaining_s": 0},
        request=httpx.Request("GET", "http://runner:8100/status")))
    assert ok.runner_status()["available"] is True
    down = _pipeline_service(monkeypatch, httpx.ConnectError("refused"))
    assert down.runner_status()["available"] is False
    disabled = _pipeline_service(monkeypatch, httpx.ConnectError("unused"), url="")
    assert "not enabled" in disabled.runner_status()["message"]


class _FakeMlflowClient:
    """Minimal MLflow client: two versions, aliases only on the registered model."""

    def __init__(self) -> None:
        self.aliases = {"champion": "2", "previous": "1"}

    def search_model_versions(self, _query: str) -> list[SimpleNamespace]:
        return [SimpleNamespace(version=v, aliases=[], status="READY",
                                creation_timestamp=1_700_000_000_000, run_id=f"r{v}", tags={})
                for v in ("1", "2")]

    def get_registered_model(self, _name: str) -> SimpleNamespace:
        return SimpleNamespace(aliases=dict(self.aliases))

    def get_model_version_by_alias(self, _name: str, alias: str) -> SimpleNamespace:
        return SimpleNamespace(version=self.aliases[alias], run_id="r", tags={})

    def get_model_version(self, _name: str, version: str) -> SimpleNamespace:
        return SimpleNamespace(version=version)

    def set_registered_model_alias(self, _name: str, alias: str, version: str) -> None:
        self.aliases[alias] = str(version)


def test_registry_versions_include_aliases_and_rollback() -> None:
    client = _FakeMlflowClient()
    registry = RegistryService(client, "m", "champion", "previous")  # type: ignore[arg-type]
    versions = registry.versions()
    assert [v["version"] for v in versions] == ["2", "1"]
    assert versions[0]["aliases"] == ["champion"] and versions[1]["aliases"] == ["previous"]
    result = registry.rollback(None)
    assert result["new_champion"] == "1" and client.aliases == {"champion": "1",
                                                                "previous": "2"}
