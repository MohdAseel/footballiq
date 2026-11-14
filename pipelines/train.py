"""Stage ``train``: model selection with grouped cross-validation, tracked in MLflow.

* Candidate families (logistic regression, random forest, histogram gradient boosting) and
  hyper-parameter grids come from ``params.yaml``; every combination is a nested MLflow run.
* The best combination by mean CV macro-F1 is refitted on the full training set.
* Optional sigmoid calibration of the winner is kept only when it lowers CV log loss without
  costing macro-F1 (``calibration: auto``).
* Feature-group ablation measures how much each group contributes to performance.
* The served model uses one thread per request and its explanation latency is measured.
* Out-of-fold role probabilities for every player (each player scored by a model that never
  saw that player) go into the serving bundle for the timeline and out-of-position insights.
* The training player ids are logged, so a later registry gate can re-score this model only
  on players it never saw.
* The parent run records params, CV metrics, git commit, dataset hashes, environment, plots,
  the pyfunc model and the serving bundle used by the backend.
"""

from __future__ import annotations

import itertools
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    f1_score,
    log_loss,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pipelines.common.config import Paths, get_paths, load_params, n_jobs  # noqa: E402
from pipelines.common.git_info import ensure_clean_tree, git_commit  # noqa: E402
from pipelines.common.io import file_digest, write_json  # noqa: E402
from pipelines.common.logging_utils import get_logger  # noqa: E402
from pipelines.common.mlflow_utils import (  # noqa: E402
    configure_mlflow,
    environment_info,
    pip_freeze,
)
from pipelines.common.stage import current_pipeline_run_id, stage_run  # noqa: E402
from pipelines.feature_catalog import (  # noqa: E402
    ROLE_DESCRIPTIONS,
    catalog_payload,
    selected_features,
)
from pipelines.model.explain import ContributionExplainer  # noqa: E402
from pipelines.model.pyfunc import log_pyfunc, save_pyfunc  # noqa: E402

logger = get_logger(__name__)

TRAINING_EXPERIMENT = "footballiq-training"
DRIFT_BINS = 10
CALIBRATION_MAX_F1_DROP = 0.005
LATENCY_SAMPLES = 50


def make_pipeline(family: str, hp: dict[str, Any], seed: int,
                  calibrate: bool = False) -> Pipeline:
    """Build ``StandardScaler -> classifier`` for a model family and hyper-parameters.

    With ``calibrate`` the classifier is wrapped in 3-fold sigmoid ``CalibratedClassifierCV``.
    """
    if family == "logreg":
        model: Any = LogisticRegression(C=hp["C"], max_iter=5000, class_weight="balanced",
                                        random_state=seed)
    elif family == "random_forest":
        model = RandomForestClassifier(n_estimators=hp["n_estimators"],
                                       max_depth=hp["max_depth"],
                                       min_samples_leaf=hp["min_samples_leaf"],
                                       class_weight="balanced", n_jobs=n_jobs(), random_state=seed)
    elif family == "hist_gb":
        model = HistGradientBoostingClassifier(learning_rate=hp["learning_rate"],
                                               max_depth=hp["max_depth"],
                                               max_iter=hp["max_iter"],
                                               class_weight="balanced", random_state=seed)
    else:
        raise ValueError(f"Unknown model family '{family}'")
    if calibrate:
        model = CalibratedClassifierCV(model, method="sigmoid", cv=3)
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def base_estimators(model: Any) -> list[Any]:
    """The fitted classifier(s) inside ``model`` (unwraps ``CalibratedClassifierCV``)."""
    if isinstance(model, CalibratedClassifierCV):
        return [c.estimator for c in model.calibrated_classifiers_]
    return [model]


def set_serving_threads(pipe: Pipeline) -> None:
    """Use one thread per prediction: thread start-up dominates small requests."""
    for estimator in base_estimators(pipe[-1]):
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1


def explanation_latency_ms(pipe: Pipeline, X: np.ndarray, reference: np.ndarray) -> float:
    """Median milliseconds to score and explain one player, as the model server does."""
    explainer = ContributionExplainer(pipe, reference)
    timings = []
    for row in X[:LATENCY_SAMPLES]:
        t0 = time.perf_counter()
        proba = pipe.predict_proba(row[None, :])
        explainer.contributions(row[None, :], proba.argmax(axis=1))
        timings.append((time.perf_counter() - t0) * 1000)
    return float(np.median(timings))


def expand_grid(spec: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of a ``{param: [values]}`` grid."""
    keys = list(spec)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*spec.values())]


def score(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Classification metrics from predicted probabilities."""
    pred = classes[proba.argmax(axis=1)]
    return {
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "accuracy": accuracy_score(y_true, pred),
        "top2_accuracy": top_k_accuracy_score(y_true, proba, k=2, labels=classes),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-9, 1), labels=classes),
    }


def cross_validate(family: str, hp: dict[str, Any], X: np.ndarray, y: np.ndarray,
                   groups: np.ndarray, folds: int, seed: int,
                   calibrate: bool = False) -> dict[str, float]:
    """Mean and std of metrics over stratified, player-grouped folds."""
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    per_fold: list[dict[str, float]] = []
    for train_idx, valid_idx in splitter.split(X, y, groups):
        pipe = make_pipeline(family, hp, seed, calibrate).fit(X[train_idx], y[train_idx])
        per_fold.append(score(y[valid_idx], pipe.predict_proba(X[valid_idx]),
                              pipe[-1].classes_))
    frame = pd.DataFrame(per_fold)
    result = {f"cv_{k}": float(v) for k, v in frame.mean().items()}
    result.update({f"cv_{k}_std": float(v) for k, v in frame.std().items()})
    return result


def oof_predictions(family: str, hp: dict[str, Any], seed: int, calibrate: bool,
                    players: pd.DataFrame, features: list[str], folds: int) -> pd.DataFrame:
    """Out-of-fold role probabilities for every player-season (player-grouped folds).

    Returns columns ``prob_<ROLE>``, ``predicted_role`` and ``predicted_confidence`` aligned
    with ``players``.
    """
    X = players[features].to_numpy(dtype=float)
    y = players["role"].to_numpy()
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, valid_idx in splitter.split(X, y, players["player_id"].to_numpy()):
        pipe = make_pipeline(family, hp, seed, calibrate).fit(X[train_idx], y[train_idx])
        fold_proba = pipe.predict_proba(X[valid_idx])
        for j, role in enumerate(pipe[-1].classes_):
            proba[valid_idx, int(np.searchsorted(classes, role))] = fold_proba[:, j]
    out = pd.DataFrame(proba, columns=[f"prob_{c}" for c in classes], index=players.index)
    out["predicted_role"] = classes[proba.argmax(axis=1)]
    out["predicted_confidence"] = proba.max(axis=1)
    return out


def drift_reference(train: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """Quantile bins and expected proportions per feature, used for PSI drift detection."""
    reference: dict[str, Any] = {}
    for feature in features:
        values = train[feature].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, DRIFT_BINS + 1)))
        inner = edges[1:-1]
        counts = np.bincount(np.searchsorted(inner, values, side="right"),
                             minlength=len(inner) + 1)
        reference[feature] = {
            "edges": inner.round(6).tolist(),
            "expected": (counts / counts.sum()).round(6).tolist(),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
    return reference


def role_profiles(df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """Typical stat sheet per role: median and inter-quartile range of each feature."""
    profiles: dict[str, Any] = {}
    for role, group in df.groupby("role"):
        label, description = ROLE_DESCRIPTIONS.get(str(role), (str(role), ""))
        profiles[str(role)] = {
            "label": label,
            "description": description,
            "count": len(group),
            "features": {
                f: {"median": float(group[f].median()), "p25": float(group[f].quantile(0.25)),
                    "p75": float(group[f].quantile(0.75))}
                for f in features
            },
        }
    return profiles


def write_serving_bundle(out_dir: Path, players: pd.DataFrame, train: pd.DataFrame,
                         features: list[str], classes: list[str],
                         meta: dict[str, Any]) -> None:
    """Write everything the backend needs next to the model, with SHA-256 checksums."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    players.to_parquet(out_dir / "players.parquet", index=False)
    write_json(out_dir / "role_profiles.json", role_profiles(players, features))
    write_json(out_dir / "drift_reference.json", drift_reference(train, features))
    ranges = {f: {"min": float(players[f].min()), "p01": float(players[f].quantile(0.01)),
                  "p99": float(players[f].quantile(0.99)), "max": float(players[f].max()),
                  "mean": float(train[f].mean()), "std": float(train[f].std())}
              for f in features}
    write_json(out_dir / "feature_meta.json", {
        "features": catalog_payload(features),
        "ranges": ranges,
        "classes": classes,
        "roles": {r: {"label": ROLE_DESCRIPTIONS[r][0], "description": ROLE_DESCRIPTIONS[r][1]}
                  for r in classes},
        **meta,
    })
    checksums = {p.name: file_digest(p, "sha256") for p in sorted(out_dir.iterdir())}
    write_json(out_dir / "checksums.json", checksums)


def plot_bars(values: dict[str, float], title: str, out: Path, xlabel: str) -> None:
    """Horizontal bar chart helper."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(items))))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#2E6F9E")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def model_importance(pipe: Pipeline, features: list[str]) -> dict[str, float] | None:
    """Model-intrinsic importance when available (permutation importance is in evaluate)."""
    model = base_estimators(pipe[-1])[0]
    if hasattr(model, "feature_importances_"):
        return dict(zip(features, map(float, model.feature_importances_), strict=True))
    if hasattr(model, "coef_"):
        return dict(zip(features, map(float, np.abs(model.coef_).mean(axis=0)), strict=True))
    return None


def run(paths: Paths, params: dict[str, Any], dirty: bool) -> dict[str, Any]:
    """Execute model selection, refit, logging and packaging; return the train report."""
    cfg, seed = params["train"], int(params["seed"])
    np.random.seed(seed)
    train = pd.read_parquet(paths.processed / "train.parquet")
    players = pd.read_parquet(paths.processed / "player_features.parquet")
    features = selected_features(cfg["feature_groups"])
    X, y = train[features].to_numpy(dtype=float), train["role"].to_numpy()
    groups = train["player_id"].to_numpy()
    folds = int(cfg["cv_folds"])
    commit = git_commit()

    configure_mlflow(TRAINING_EXPERIMENT)
    tags = {
        "git_commit": commit,
        "git_dirty": str(dirty).lower(),
        "pipeline_run_id": current_pipeline_run_id(),
        "data_train_md5": file_digest(paths.processed / "train.parquet"),
        "data_test_md5": file_digest(paths.processed / "test.parquet"),
        "data_features_md5": file_digest(paths.processed / "player_features.parquet"),
        **environment_info(),
    }
    lock = paths.root / "dvc.lock"
    if lock.exists():
        tags["dvc_lock_md5"] = file_digest(lock)

    with mlflow.start_run(run_name=f"train-{commit[:8]}", tags=tags) as parent:
        mlflow.log_params({"seed": seed, "cv_folds": folds, "n_features": len(features),
                           "feature_groups": ",".join(cfg["feature_groups"]),
                           "train_rows": len(train), "classes": ",".join(sorted(set(y)))})
        mlflow.log_text(pip_freeze(), "environment/pip_freeze.txt")
        mlflow.log_dict({"player_ids": sorted(int(p) for p in set(groups))},
                        "split/train_player_ids.json")

        results: list[dict[str, Any]] = []
        for family, spec in cfg["models"].items():
            for i, hp in enumerate(expand_grid(spec)):
                t0 = time.perf_counter()
                with mlflow.start_run(run_name=f"{family}-{i}", nested=True,
                                      tags={"git_commit": commit, "family": family}):
                    metrics = cross_validate(family, hp, X, y, groups, folds, seed)
                    metrics["fit_seconds"] = time.perf_counter() - t0
                    mlflow.log_params({"family": family, **{k: str(v) for k, v in hp.items()}})
                    mlflow.log_metrics(metrics)
                results.append({"family": family, "hp": hp, **metrics})
                logger.info("%s %s -> CV macro-F1 %.4f", family, hp, metrics["cv_macro_f1"])

        selection = f"cv_{cfg['selection_metric']}"
        best = max(results, key=lambda r: r[selection])
        cv_table = pd.DataFrame([{**{k: v for k, v in r.items() if k != "hp"},
                                  "hp": str(r["hp"])} for r in results])
        mlflow.log_text(cv_table.to_csv(index=False), "selection/cv_results.csv")
        mlflow.log_params({"best_family": best["family"],
                           **{f"best_{k}": str(v) for k, v in best["hp"].items()}})
        best_metrics = {k: v for k, v in best.items() if k.startswith("cv_")}
        mlflow.log_metrics(best_metrics)

        calibrated = False
        if cfg.get("calibration", "none") == "auto":
            cal = cross_validate(best["family"], best["hp"], X, y, groups, folds, seed,
                                 calibrate=True)
            calibrated = (cal["cv_log_loss"] < best["cv_log_loss"]
                          and cal["cv_macro_f1"] >= best["cv_macro_f1"] - CALIBRATION_MAX_F1_DROP)
            mlflow.log_metrics({"calibrated_cv_log_loss": cal["cv_log_loss"],
                                "calibrated_cv_macro_f1": cal["cv_macro_f1"]})
            logger.info("Calibration: log loss %.4f -> %.4f, macro-F1 %.4f -> %.4f (%s)",
                        best["cv_log_loss"], cal["cv_log_loss"], best["cv_macro_f1"],
                        cal["cv_macro_f1"], "kept" if calibrated else "not kept")
            if calibrated:
                best_metrics = {k: v for k, v in cal.items() if k.startswith("cv_")}
        mlflow.log_param("calibrated", calibrated)

        ablation: dict[str, float] = {}
        if cfg.get("ablation"):
            for group in cfg["feature_groups"]:
                kept = [f for f in features
                        if f not in selected_features([group])]
                idx = [features.index(f) for f in kept]
                m = cross_validate(best["family"], best["hp"], X[:, idx], y, groups, folds, seed)
                ablation[group] = m["cv_macro_f1"]
                mlflow.log_metric(f"ablation_without_{group}_macro_f1", m["cv_macro_f1"])
                mlflow.log_metric(f"ablation_without_{group}_delta",
                                  m["cv_macro_f1"] - best["cv_macro_f1"])
            out = paths.reports / "train_plots"
            out.mkdir(parents=True, exist_ok=True)
            plot_bars({g: best["cv_macro_f1"] - v for g, v in ablation.items()},
                      "Macro-F1 lost when a feature group is removed",
                      out / "ablation.png", "macro-F1 drop")
            mlflow.log_artifact(str(out / "ablation.png"), "selection")

        t0 = time.perf_counter()
        pipe = make_pipeline(best["family"], best["hp"], seed, calibrated).fit(X, y)
        fit_seconds = time.perf_counter() - t0
        set_serving_threads(pipe)
        reference = train[features].mean().to_numpy(dtype=float)
        latency_ms = explanation_latency_ms(pipe, X, reference)
        mlflow.log_metrics({"final_fit_seconds": fit_seconds,
                            "explanation_latency_ms": latency_ms})
        importance = model_importance(pipe, features)
        if importance:
            out = paths.reports / "train_plots"
            out.mkdir(parents=True, exist_ok=True)
            plot_bars(importance, "Model feature importance", out / "model_importance.png",
                      "importance")
            mlflow.log_artifact(str(out / "model_importance.png"), "importance")
            mlflow.log_dict(importance, "importance/model_importance.json")

        classes = [str(c) for c in pipe[-1].classes_]
        bundle = {
            "pipeline": pipe,
            "features": features,
            "classes": classes,
            "reference_means": reference,
            "family": best["family"],
            "calibrated": calibrated,
            "hyperparameters": best["hp"],
            "git_commit": commit,
            "train_run_id": parent.info.run_id,
        }
        oof = oof_predictions(best["family"], best["hp"], seed, calibrated, players, features,
                              folds)
        oof_f1 = float(f1_score(players["role"], oof["predicted_role"], average="macro"))
        mlflow.log_metric("oof_macro_f1_all_players", oof_f1)
        players = players.join(oof)
        example = train[features].head(5)
        save_pyfunc(bundle, paths.model_dir, example)
        model_info = log_pyfunc(bundle, example)
        write_serving_bundle(paths.serving_bundle, players, train, features, classes, {
            "model_family": best["family"], "git_commit": commit,
            "train_run_id": parent.info.run_id,
        })
        mlflow.log_artifacts(str(paths.serving_bundle), "serving_bundle")

        report = {
            "run_id": parent.info.run_id,
            "experiment_id": parent.info.experiment_id,
            "model_uri": model_info.model_uri,
            "best_family": best["family"],
            "best_hyperparameters": best["hp"],
            "git_commit": commit,
            "git_dirty": dirty,
            "n_features": len(features),
            "train_rows": len(train),
            "candidates": len(results),
            "final_fit_seconds": round(fit_seconds, 3),
            "calibrated": calibrated,
            "explanation_latency_ms": round(latency_ms, 2),
            "feature_groups": cfg["feature_groups"],
            **{k: round(v, 5) for k, v in best_metrics.items()},
            "ablation_macro_f1": {k: round(v, 5) for k, v in ablation.items()},
        }
    return report


def main() -> None:
    """Entry point: ``python -m pipelines.train``."""
    paths, params = get_paths(), load_params()
    with stage_run("train") as stage:
        dirty = ensure_clean_tree("train")
        report = run(paths, params, dirty)
        write_json(paths.reports / "train.json", report)
        stage.log_metric("cv_macro_f1", report["cv_macro_f1"])
        stage.log_metric("candidates", report["candidates"])
        stage.log_info("train_run_id", report["run_id"])
        logger.info("Best model %s %s, CV macro-F1 %.4f (run %s)", report["best_family"],
                    report["best_hyperparameters"], report["cv_macro_f1"], report["run_id"])


if __name__ == "__main__":
    main()
