"""Tests for model building, explanations, packaging, evaluation and registry logic."""

from __future__ import annotations

import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from pipelines import evaluate, register, train
from pipelines.common import git_info
from pipelines.common.git_info import parse_dirty_files
from pipelines.feature_catalog import FEATURE_GROUPS, catalog_payload, selected_features
from pipelines.model.explain import ContributionExplainer
from pipelines.model.pyfunc import InvalidModelInputError, predict_frame, save_pyfunc

FEATURES = selected_features(list(FEATURE_GROUPS))


def _bundle(df: pd.DataFrame, family: str, hp: dict) -> dict:
    """Fit a small pipeline and wrap it like train.py does."""
    pipe = train.make_pipeline(family, hp, seed=0).fit(df[FEATURES].to_numpy(), df["role"])
    return {"pipeline": pipe, "features": FEATURES, "classes": list(pipe[-1].classes_),
            "reference_means": df[FEATURES].mean().to_numpy()}


def test_expand_grid() -> None:
    grid = train.expand_grid({"a": [1, 2], "b": ["x"]})
    assert grid == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]


def test_unknown_family() -> None:
    with pytest.raises(ValueError):
        train.make_pipeline("svm", {}, 0)


def test_selected_features_and_catalog() -> None:
    assert selected_features(["spatial"]) == ["avg_x", "avg_width", "std_x", "std_y"]
    with pytest.raises(KeyError):
        selected_features(["nope"])
    assert catalog_payload(["avg_x"])[0]["group"] == "spatial"


@pytest.mark.parametrize("family,hp", [
    ("logreg", {"C": 1.0}),
    ("random_forest", {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 1}),
])
def test_predict_frame_outputs(synthetic_features: pd.DataFrame, family: str, hp: dict) -> None:
    bundle = _bundle(synthetic_features, family, hp)
    explainer = ContributionExplainer(bundle["pipeline"], bundle["reference_means"])
    out = predict_frame(bundle, explainer, synthetic_features.head(5))
    probs = out[[f"prob__{c}" for c in bundle["classes"]]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert (out["confidence"] == probs.max(axis=1)).all()
    assert len([c for c in out.columns if c.startswith("contrib__")]) == len(FEATURES)
    assert out["explanation_method"].iloc[0] == ("linear" if family == "logreg" else "occlusion")
    assert (out["predicted_role"] == synthetic_features["role"].head(5).to_numpy()).mean() >= 0.8


def test_predict_frame_rejects_bad_input(synthetic_features: pd.DataFrame) -> None:
    bundle = _bundle(synthetic_features, "logreg", {"C": 1.0})
    explainer = ContributionExplainer(bundle["pipeline"], bundle["reference_means"])
    with pytest.raises(InvalidModelInputError, match="Missing"):
        predict_frame(bundle, explainer, synthetic_features[FEATURES[:-1]].head(1))
    bad = synthetic_features.head(1).copy()
    bad[FEATURES[0]] = np.inf
    with pytest.raises(InvalidModelInputError, match="finite"):
        predict_frame(bundle, explainer, bad)


def test_occlusion_zero_at_reference(synthetic_features: pd.DataFrame) -> None:
    bundle = _bundle(synthetic_features, "random_forest",
                     {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 1})
    explainer = ContributionExplainer(bundle["pipeline"], bundle["reference_means"])
    reference_row = bundle["reference_means"][None, :]
    contrib = explainer.contributions(reference_row, np.array([0]))
    assert np.allclose(contrib, 0.0)


@pytest.mark.slow
def test_saved_pyfunc_roundtrip(synthetic_features: pd.DataFrame, tmp_path: Path) -> None:
    bundle = _bundle(synthetic_features, "logreg", {"C": 1.0})
    save_pyfunc(bundle, tmp_path / "model", synthetic_features[FEATURES].head(3))
    loaded = mlflow.pyfunc.load_model(str(tmp_path / "model"))
    # The signature declares doubles; callers (the backend) always send floats.
    out = loaded.predict(synthetic_features[FEATURES].head(3).astype(float))
    assert list(out["predicted_role"]) == list(synthetic_features["role"].head(3))


def test_drift_reference_bins(synthetic_features: pd.DataFrame) -> None:
    ref = train.drift_reference(synthetic_features, ["avg_x", "tackles_p90"])
    assert sum(ref["tackles_p90"]["expected"]) == pytest.approx(1.0, abs=1e-4)
    assert len(ref["tackles_p90"]["expected"]) == len(ref["tackles_p90"]["edges"]) + 1


def test_role_profiles(synthetic_features: pd.DataFrame) -> None:
    profiles = train.role_profiles(synthetic_features, ["avg_x"])
    assert profiles["CB"]["label"] == "Centre-Back"
    assert profiles["CF"]["features"]["avg_x"]["median"] > profiles["CB"]["features"]["avg_x"][
        "median"]


def test_evaluation_metrics_and_acceptance() -> None:
    classes = ["A", "B", "C"]
    proba = np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.5, 0.4, 0.1], [0.1, 0.2, 0.7]])
    metrics = evaluate.compute_metrics(np.array(["A", "B", "B", "C"]), proba, classes)
    assert metrics["accuracy"] == pytest.approx(0.75, abs=1e-4)
    assert metrics["top2_accuracy"] == 1.0
    verdict = evaluate.acceptance(metrics, {"accuracy": 0.5, "top2_accuracy": 1.0})
    assert verdict["passed"]
    assert not evaluate.acceptance(metrics, {"accuracy": 0.9})["passed"]


@pytest.mark.parametrize("score,passed,champion,expected", [
    (0.70, False, None, (False, False)),
    (0.70, True, None, (True, True)),
    (0.70, True, 0.65, (True, True)),
    (0.60, True, 0.65, (True, False)),
])
def test_decide_promotion(score, passed, champion, expected) -> None:
    register_flag, promote, _ = register.decide_promotion(score, passed, champion, 0.0)
    assert (register_flag, promote) == expected


def test_parse_dirty_files_ignores_pipeline_outputs() -> None:
    porcelain = " M dvc.lock\n M pipelines/train.py\n M reports/metrics.json\nR  a.py -> b.py\n"
    assert parse_dirty_files(porcelain) == ["pipelines/train.py", "b.py"]


def test_dirty_files_keeps_leading_status_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """A leading space on the first porcelain line survives the git call, so dvc.lock is ignored."""
    porcelain = " M dvc.lock\n M pipelines/train.py\n"

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=porcelain, stderr="")

    monkeypatch.setattr(git_info.subprocess, "run", fake_run)
    assert git_info.dirty_files() == ["pipelines/train.py"]
