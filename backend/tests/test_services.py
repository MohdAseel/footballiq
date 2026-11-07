"""Unit tests for backend services: bundle integrity, model client, drift, DAG parsing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from app.core.errors import ModelError, ModelUnavailableError
from app.services.bundle import BundleIntegrityError, load_bundle_dir
from app.services.drift import DriftMonitor, psi
from app.services.model_client import ModelClient
from app.services.pipeline import dag_from_dvc_yaml
from app.services.players import normalise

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
