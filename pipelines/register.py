"""Stage ``register``: deployment gate and MLflow model registry update.

A model is registered only if it passes the acceptance criteria. It becomes ``champion`` only
if it is at least as good as the current champion (plus ``min_improvement``); the previous
champion keeps the ``previous`` alias, which is what rollback switches back to.

The comparison is fair: the champion is re-scored on the candidate's test set before comparing,
because its stored score may come from an older, different test split. If the champion cannot
be re-scored (for example a feature it needs is missing), its stored score is used and the
report says so.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import f1_score

from pipelines.common.config import get_paths, load_params
from pipelines.common.io import read_json, write_json
from pipelines.common.logging_utils import get_logger
from pipelines.common.mlflow_utils import configure_mlflow
from pipelines.common.stage import stage_run

logger = get_logger(__name__)


def decide_promotion(new_score: float, acceptance_passed: bool, champion_score: float | None,
                     min_improvement: float,
                     already_champion: bool = False) -> tuple[bool, bool, str]:
    """Decide whether to register and whether to promote a candidate model.

    ``already_champion`` is True when the candidate training run is the one the champion was
    registered from (e.g. ``register`` re-ran because only its inputs' metadata changed); the
    same model is then not registered a second time.

    Returns:
        ``(register, promote, reason)``.
    """
    if already_champion:
        return False, False, "candidate run is already the champion"
    if not acceptance_passed:
        return False, False, "acceptance criteria not met"
    if champion_score is None:
        return True, True, "no current champion"
    if new_score >= champion_score + min_improvement:
        return True, True, f"macro-F1 {new_score:.4f} >= champion {champion_score:.4f}"
    return True, False, f"macro-F1 {new_score:.4f} below champion {champion_score:.4f}"


def rescore_champion(model: Any, test: pd.DataFrame) -> float:
    """Macro-F1 of an already-loaded champion pyfunc model on ``test``.

    The model receives only the columns of its own input schema, so a champion trained on an
    older feature list still works as long as the test table contains those features.

    Raises:
        KeyError: if a feature required by the champion is missing from ``test``.
    """
    schema = model.metadata.get_input_schema()
    columns = schema.input_names() if schema is not None else list(test.columns)
    missing = [c for c in columns if c not in test.columns]
    if missing:
        raise KeyError(f"test set lacks champion features: {missing}")
    output = model.predict(test[columns].astype(float))
    return float(f1_score(test["role"], output["predicted_role"], average="macro"))


def champion_score_on(test: pd.DataFrame, name: str, alias: str,
                      stored: float | None) -> tuple[float | None, str]:
    """Champion macro-F1 on the current test set, falling back to the stored score."""
    try:
        model = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
        return rescore_champion(model, test), "re-scored on the current test set"
    except (MlflowException, KeyError, OSError, ValueError) as exc:
        logger.warning("Champion could not be re-scored (%s); using its stored score", exc)
        return stored, f"stored score (re-scoring failed: {type(exc).__name__})"


def current_champion(client: MlflowClient, name: str, alias: str) -> Any | None:
    """Return the model version holding ``alias`` or ``None``."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def main() -> None:
    """Entry point: ``python -m pipelines.register``."""
    paths, params = get_paths(), load_params()
    cfg = params["register"]
    name, champ_alias, prev_alias = cfg["model_name"], cfg["champion_alias"], cfg["previous_alias"]
    with stage_run("register") as stage:
        train_report = read_json(paths.reports / "train.json")
        metrics = read_json(paths.reports / "metrics.json")
        configure_mlflow("footballiq-training")
        client = MlflowClient()

        champion = current_champion(client, name, champ_alias)
        champion_score, score_source = None, "no champion"
        stored_score = None
        if champion is not None:
            stored_score = float(champion.tags.get("test_macro_f1", "nan"))
            test = pd.read_parquet(paths.processed / "test.parquet")
            champion_score, score_source = champion_score_on(test, name, champ_alias,
                                                             stored_score)
        same_run = (champion is not None
                    and champion.tags.get("train_run_id") == train_report["run_id"])
        register, promote, reason = decide_promotion(
            metrics["macro_f1"], bool(metrics["acceptance_passed"]), champion_score,
            float(cfg["min_improvement"]), already_champion=same_run)

        report: dict[str, Any] = {
            "decided_at": datetime.now(UTC).isoformat(),
            "model_name": name,
            "candidate_run_id": train_report["run_id"],
            "candidate_macro_f1": metrics["macro_f1"],
            "champion_before": champion.version if champion is not None else None,
            "champion_before_macro_f1": champion_score,
            "champion_stored_macro_f1": stored_score,
            "champion_score_source": score_source,
            "registered": register,
            "promoted": promote,
            "reason": reason,
            "version": None,
        }
        if register:
            version = mlflow.register_model(train_report["model_uri"], name)
            tags = {"test_macro_f1": str(metrics["macro_f1"]),
                    "test_top2_accuracy": str(metrics["top2_accuracy"]),
                    "git_commit": train_report["git_commit"],
                    "train_run_id": train_report["run_id"],
                    "model_family": train_report["best_family"]}
            for key, value in tags.items():
                client.set_model_version_tag(name, version.version, key, value)
            report["version"] = version.version
            if promote:
                if champion is not None:
                    client.set_registered_model_alias(name, prev_alias, champion.version)
                client.set_registered_model_alias(name, champ_alias, version.version)
        report["champion_after"] = (current_champion(client, name, champ_alias).version
                                    if register or champion is not None else None)
        write_json(paths.reports / "register.json", report)
        stage.log_metric("registered", int(register))
        stage.log_metric("promoted", int(promote))
        stage.log_info("reason", reason)
        logger.info("Registry decision: %s (version %s)", reason, report["version"])


if __name__ == "__main__":
    main()
