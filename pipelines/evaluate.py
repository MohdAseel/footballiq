"""Stage ``evaluate``: held-out test metrics, plots, explainability and acceptance check.

The packaged pyfunc model (exactly what gets served) scores the test split. Results go to
``reports/metrics.json`` (DVC metrics), ``reports/domain_metrics.json`` (one row per data
domain: full league seasons, single-club samples, tournaments), ``reports/evaluation/`` (plots,
tables, importance per feature group) and the training MLflow run (metrics prefixed ``test_``),
so one run holds the full story of a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    top_k_accuracy_score,
)

from pipelines.common.config import get_paths, load_params, n_jobs  # noqa: E402
from pipelines.common.io import read_json, write_json  # noqa: E402
from pipelines.common.logging_utils import get_logger  # noqa: E402
from pipelines.common.mlflow_utils import configure_mlflow  # noqa: E402
from pipelines.common.stage import stage_run  # noqa: E402
from pipelines.feature_catalog import feature_group_of  # noqa: E402
from pipelines.model.pyfunc import BUNDLE_FILE  # noqa: E402

logger = get_logger(__name__)


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Overall and per-class metrics on the test set."""
    labels = np.asarray(classes)
    pred = labels[proba.argmax(axis=1)]
    metrics: dict[str, Any] = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "top2_accuracy": top_k_accuracy_score(y_true, proba, k=2, labels=labels),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-9, 1), labels=labels),
    }
    per_class = f1_score(y_true, pred, average=None, labels=labels)
    metrics.update({f"f1_{c}": float(v) for c, v in zip(classes, per_class, strict=True)})
    return {k: round(float(v), 5) for k, v in metrics.items()}


def domain_metrics(test: pd.DataFrame, proba: np.ndarray,
                   classes: list[str]) -> dict[str, dict[str, Any]]:
    """Test metrics per data domain (rows, accuracy, macro-F1, top-2 accuracy)."""
    labels = np.asarray(classes)
    table: dict[str, dict[str, Any]] = {}
    if "domain" not in test.columns:
        return table
    domains = test["domain"].to_numpy()
    for domain in sorted(set(domains)):
        mask = domains == domain
        y_true, part = test["role"].to_numpy()[mask], proba[mask]
        pred = labels[part.argmax(axis=1)]
        table[str(domain)] = {
            "rows": int(mask.sum()),
            "accuracy": round(float(accuracy_score(y_true, pred)), 5),
            "macro_f1": round(float(f1_score(y_true, pred, average="macro")), 5),
            "top2_accuracy": round(float(top_k_accuracy_score(y_true, part, k=2,
                                                              labels=labels)), 5),
        }
    return table


def group_importance(perm: pd.Series) -> pd.Series:
    """Sum of permutation importance per feature group (macro-F1 drop)."""
    groups = pd.Series({f: feature_group_of(f) for f in perm.index})
    return perm.groupby(groups).sum().sort_values(ascending=False)


def acceptance(metrics: dict[str, Any], thresholds: dict[str, float]) -> dict[str, Any]:
    """Compare metrics with the acceptance thresholds from ``params.yaml``."""
    checks = {name: {"value": metrics[name], "threshold": thr, "passed": metrics[name] >= thr}
              for name, thr in thresholds.items()}
    return {"checks": checks, "passed": all(c["passed"] for c in checks.values())}


def plot_confusion(y_true: np.ndarray, pred: np.ndarray, classes: list[str], out: Path) -> None:
    """Row-normalised confusion matrix."""
    cm = confusion_matrix(y_true, pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Confusion matrix (row-normalised)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_barh(values: pd.Series, title: str, out: Path) -> None:
    """Horizontal bar chart of a sorted series."""
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(values))))
    ax.barh(values.index, values.to_numpy(), color="#2E6F9E")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def shap_summary(bundle: dict[str, Any], X: np.ndarray, out: Path, seed: int) -> bool:
    """Global SHAP summary plot; returns False when SHAP cannot explain this model type."""
    try:
        import shap

        pipe = bundle["pipeline"]
        rng = np.random.default_rng(seed)
        sample = X[rng.choice(len(X), size=min(100, len(X)), replace=False)]
        scaled = pipe[:-1].transform(sample)
        model = pipe[-1]
        if hasattr(model, "calibrated_classifiers_"):  # explain the uncalibrated base model
            model = model.calibrated_classifiers_[0].estimator
        if hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, scaled)
        else:
            explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(scaled)
        if isinstance(values, np.ndarray) and values.ndim == 3:
            values = [values[:, :, k] for k in range(values.shape[2])]
        plt.figure()
        shap.summary_plot(values, scaled, feature_names=bundle["features"],
                          class_names=bundle["classes"], plot_type="bar", show=False,
                          max_display=20)
        plt.tight_layout()
        plt.savefig(out, dpi=110)
        plt.close("all")
        return True
    except Exception as exc:  # noqa: BLE001 - SHAP support varies by model type and version
        logger.warning("SHAP summary skipped: %s", exc)
        plt.close("all")
        return False


def main() -> None:
    """Entry point: ``python -m pipelines.evaluate``."""
    paths, params = get_paths(), load_params()
    seed = int(params["seed"])
    with stage_run("evaluate") as stage:
        train_report = read_json(paths.reports / "train.json")
        test = pd.read_parquet(paths.processed / "test.parquet")
        model = mlflow.pyfunc.load_model(str(paths.model_dir))
        bundle = joblib.load(next(paths.model_dir.rglob(BUNDLE_FILE)))
        features, classes = bundle["features"], bundle["classes"]

        output = model.predict(test[features])
        proba = output[[f"prob__{c}" for c in classes]].to_numpy()
        y_true = test["role"].to_numpy()
        metrics = compute_metrics(y_true, proba, classes)
        verdict = acceptance(metrics, params["evaluate"]["acceptance"])

        out = paths.reports / "evaluation"
        out.mkdir(parents=True, exist_ok=True)
        pred = output["predicted_role"].to_numpy()
        plot_confusion(y_true, pred, classes, out / "confusion_matrix.png")
        pd.DataFrame(confusion_matrix(y_true, pred, labels=classes), index=classes,
                     columns=classes).to_csv(out / "confusion_matrix.csv")
        write_json(out / "classification_report.json",
                   classification_report(y_true, pred, labels=classes, output_dict=True,
                                         zero_division=0))
        plot_barh(pd.Series({c: metrics[f"f1_{c}"] for c in classes}), "Test F1 per role",
                  out / "per_class_f1.png")

        perm = permutation_importance(bundle["pipeline"], test[features].to_numpy(dtype=float),
                                      y_true, scoring="f1_macro", n_repeats=5,
                                      random_state=seed, n_jobs=n_jobs())
        perm_series = pd.Series(perm.importances_mean, index=features)
        perm_series.sort_values(ascending=False).to_csv(out / "permutation_importance.csv",
                                                        header=["macro_f1_drop"])
        plot_barh(perm_series, "Permutation importance (macro-F1 drop)",
                  out / "permutation_importance.png")
        by_group = group_importance(perm_series)
        write_json(out / "group_importance.json", by_group.round(5).to_dict())
        plot_barh(by_group, "Importance per feature group (macro-F1 drop)",
                  out / "group_importance.png")
        per_domain = domain_metrics(test, proba, classes)
        write_json(paths.reports / "domain_metrics.json", per_domain)
        contrib = output[[f"contrib__{f}" for f in features]].abs().mean()
        contrib.index = features
        plot_barh(contrib, "Mean |contribution| of each feature (served explanations)",
                  out / "explanation_summary.png")
        has_shap = shap_summary(bundle, test[features].to_numpy(dtype=float),
                                out / "shap_summary.png", seed)

        flat = {**metrics, "acceptance_passed": int(verdict["passed"]),
                "test_rows": len(test)}
        write_json(paths.reports / "metrics.json", flat)
        write_json(out / "acceptance.json", verdict)

        configure_mlflow("footballiq-training")
        with mlflow.start_run(run_id=train_report["run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            for domain, values in per_domain.items():
                mlflow.log_metrics({f"test_{domain}_{k}": v for k, v in values.items()})
            mlflow.log_dict(per_domain, "evaluation/domain_metrics.json")
            mlflow.log_metric("acceptance_passed", int(verdict["passed"]))
            mlflow.set_tag("shap_summary", str(has_shap).lower())
            mlflow.log_artifacts(str(out), "evaluation")

        stage.log_metric("test_macro_f1", metrics["macro_f1"])
        stage.log_metric("test_top2_accuracy", metrics["top2_accuracy"])
        stage.log_metric("acceptance_passed", int(verdict["passed"]))
        for domain, values in per_domain.items():
            stage.log_metric(f"test_{domain}_macro_f1", values["macro_f1"])
        logger.info("Test metrics: %s | acceptance passed: %s", metrics, verdict["passed"])
        logger.info("Per-domain test metrics: %s", per_domain)


if __name__ == "__main__":
    main()
