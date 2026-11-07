"""MLflow helpers: tracking configuration and environment metadata."""

from __future__ import annotations

import os
import platform
import sys
from importlib import metadata

TRACKED_PACKAGES = (
    "mlflow",
    "scikit-learn",
    "ray",
    "pandas",
    "numpy",
    "pyarrow",
    "shap",
    "dvc",
)


def configure_mlflow(experiment: str) -> None:
    """Point MLflow at the tracking server and select (or create) ``experiment``."""
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(experiment)


def environment_info() -> dict[str, str]:
    """Describe the runtime environment (Python, OS, key package versions)."""
    info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "host_os": os.environ.get("HOST_OS", "unknown"),
    }
    for package in TRACKED_PACKAGES:
        try:
            info[f"pkg_{package}"] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info[f"pkg_{package}"] = "not-installed"
    return info


def pip_freeze() -> str:
    """Return a ``pip freeze``-style listing of installed distributions."""
    lines = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    )
    return "\n".join(lines) + "\n"
