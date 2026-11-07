"""MLflow pyfunc wrapper: role probabilities plus per-feature explanation in one call.

Output columns (one row per input row):

* ``predicted_role``, ``confidence``, ``explanation_method``
* ``prob__<ROLE>`` for every role
* ``contrib__<feature>`` for every feature (contribution towards ``predicted_role``)
"""

from __future__ import annotations

import shutil
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from pipelines.model.explain import ContributionExplainer

BUNDLE_FILE = "model_bundle.joblib"
SERVING_PACKAGES = ("mlflow", "scikit-learn", "pandas", "numpy", "joblib")


class InvalidModelInputError(ValueError):
    """Raised when the request is missing features or contains non-finite values."""


def predict_frame(bundle: dict[str, Any], explainer: ContributionExplainer,
                  frame: pd.DataFrame) -> pd.DataFrame:
    """Score ``frame`` with the bundle's pipeline and attach explanations."""
    features: list[str] = bundle["features"]
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise InvalidModelInputError(f"Missing features: {missing}")
    X = frame[features].astype(float).to_numpy()
    if not np.isfinite(X).all():
        raise InvalidModelInputError("Features must be finite numbers")
    classes = np.asarray(bundle["classes"])
    proba = bundle["pipeline"].predict_proba(X)
    best = proba.argmax(axis=1)
    contrib = explainer.contributions(X, best)
    out = pd.DataFrame({
        "predicted_role": classes[best],
        "confidence": proba.max(axis=1),
        "explanation_method": explainer.method,
    })
    for j, role in enumerate(classes):
        out[f"prob__{role}"] = proba[:, j]
    for j, feature in enumerate(features):
        out[f"contrib__{feature}"] = contrib[:, j]
    return out


class RoleClassifierModel(mlflow.pyfunc.PythonModel):
    """Pyfunc model served by ``mlflow models serve``."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """Load the joblib bundle shipped as a model artifact."""
        self.bundle = joblib.load(context.artifacts["model_bundle"])
        self.explainer = ContributionExplainer(self.bundle["pipeline"],
                                               self.bundle["reference_means"])

    def predict(self, context, model_input, params=None):  # noqa: ANN001, ANN201
        """Return probabilities, predicted role and explanation for each input row.

        Type hints are intentionally omitted: MLflow derives a schema from hints, while this
        model uses the explicit signature saved with it.
        """
        frame = model_input if isinstance(model_input, pd.DataFrame) else pd.DataFrame(model_input)
        return predict_frame(self.bundle, self.explainer, frame)


def _code_dir(tmp: Path) -> Path:
    """Copy only ``pipelines/model`` (plus a package stub) for shipping inside the model."""
    package = tmp / "pipelines"
    (package / "model").mkdir(parents=True)
    (package / "__init__.py").write_text('"""Packaged model code."""\n', encoding="utf-8")
    source = Path(__file__).resolve().parent
    for name in ("__init__.py", "explain.py", "pyfunc.py"):
        shutil.copy2(source / name, package / "model" / name)
    return package


def _requirements() -> list[str]:
    """Pinned packages needed to load the model."""
    return [f"{pkg}=={metadata.version(pkg)}" for pkg in SERVING_PACKAGES]


def _prepare(bundle: dict[str, Any], tmp: Path, example: pd.DataFrame) -> dict[str, Any]:
    """Write the bundle and build the arguments shared by save/log calls."""
    bundle_path = tmp / BUNDLE_FILE
    joblib.dump(bundle, bundle_path)
    explainer = ContributionExplainer(bundle["pipeline"], bundle["reference_means"])
    # Every feature is declared as double so integer-looking inputs never break the schema.
    inputs = example[bundle["features"]].astype(float)
    output = predict_frame(bundle, explainer, inputs)
    return {
        "python_model": RoleClassifierModel(),
        "artifacts": {"model_bundle": str(bundle_path)},
        "code_paths": [str(_code_dir(tmp))],
        "signature": infer_signature(inputs, output),
        "input_example": inputs.head(2),
        "pip_requirements": _requirements(),
    }


def save_pyfunc(bundle: dict[str, Any], path: Path, example: pd.DataFrame) -> None:
    """Save the model as a local MLflow model directory (tracked by DVC)."""
    if path.exists():
        shutil.rmtree(path)
    with tempfile.TemporaryDirectory() as tmp:
        mlflow.pyfunc.save_model(path=str(path), **_prepare(bundle, Path(tmp), example))


def log_pyfunc(bundle: dict[str, Any], example: pd.DataFrame, name: str = "model") -> Any:
    """Log the model to the active MLflow run and return the ``ModelInfo``."""
    with tempfile.TemporaryDirectory() as tmp:
        return mlflow.pyfunc.log_model(name=name, **_prepare(bundle, Path(tmp), example))
