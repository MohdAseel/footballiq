"""Model rollback from the command line: move the registry alias ``champion``.

Usage (inside the pipeline container)::

    python -m pipelines.rollback                 # serve the version holding the 'previous' alias
    python -m pipelines.rollback --to-version 1  # serve version 1
    python -m pipelines.rollback --list          # show versions, aliases and test scores

The model server and the backend follow the alias within one polling interval, so no container
restarts are needed. The replaced champion keeps the ``previous`` alias, which makes a rollback
reversible. Application images roll back separately: set ``IMAGE_TAG`` in ``.env`` to an earlier
image tag and run ``docker compose up -d``. Every rollback is recorded as a ``rollback`` run in the
pipeline experiment (visible in the Pipeline Console).
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pipelines.common.config import load_params
from pipelines.common.logging_utils import get_logger
from pipelines.common.mlflow_utils import configure_mlflow
from pipelines.common.stage import stage_run

logger = get_logger(__name__)


class RollbackError(RuntimeError):
    """The requested rollback is not possible."""


def version_by_alias(client: Any, name: str, alias: str) -> Any | None:
    """Model version holding ``alias`` or ``None``."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def rollback(client: Any, name: str, champion_alias: str, previous_alias: str,
             to_version: int | None) -> tuple[str | None, str]:
    """Point ``champion_alias`` at ``to_version`` (default: the ``previous_alias`` version).

    Returns:
        ``(old_champion_version, new_champion_version)``.

    Raises:
        RollbackError: no previous version, unknown version, or already served.
    """
    current = version_by_alias(client, name, champion_alias)
    if to_version is None:
        target = version_by_alias(client, name, previous_alias)
        if target is None:
            raise RollbackError(f"No version holds the '{previous_alias}' alias.")
        target_version = str(target.version)
    else:
        target_version = str(to_version)
        try:
            client.get_model_version(name, target_version)
        except MlflowException as exc:
            raise RollbackError(f"Version {target_version} of {name} does not exist.") from exc
    old = str(current.version) if current is not None else None
    if old == target_version:
        raise RollbackError(f"Version {target_version} is already the {champion_alias}.")
    if current is not None:
        client.set_registered_model_alias(name, previous_alias, current.version)
    client.set_registered_model_alias(name, champion_alias, target_version)
    return old, target_version


def list_versions(client: Any, name: str) -> list[dict[str, Any]]:
    """Versions with aliases and test macro-F1, newest first."""
    versions = client.search_model_versions(f"name='{name}'")
    # search_model_versions does not fill in aliases; the registered model has them.
    alias_map = dict(getattr(client.get_registered_model(name), "aliases", None) or {})
    rows = [{"version": int(v.version),
             "aliases": sorted(a for a, ver in alias_map.items() if str(ver) == str(v.version)),
             "test_macro_f1": (v.tags or {}).get("test_macro_f1"),
             "git_commit": (v.tags or {}).get("git_commit", "")[:8]} for v in versions]
    return sorted(rows, key=lambda r: r["version"], reverse=True)


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``python -m pipelines.rollback``."""
    parser = argparse.ArgumentParser(description="Serve an earlier registered model version.")
    parser.add_argument("--to-version", type=int, help="version to serve (default: previous)")
    parser.add_argument("--list", action="store_true", help="only list versions")
    args = parser.parse_args(argv)
    cfg = load_params()["register"]
    name = cfg["model_name"]
    configure_mlflow("footballiq-training")
    client = MlflowClient()

    if args.list:
        for row in list_versions(client, name):
            logger.info("version %-3s aliases=%-22s test_macro_f1=%s commit=%s", row["version"],
                        ",".join(row["aliases"]) or "-", row["test_macro_f1"], row["git_commit"])
        return 0
    try:
        with stage_run("rollback") as stage:
            old, new = rollback(client, name, cfg["champion_alias"], cfg["previous_alias"],
                                args.to_version)
            stage.log_metric("from_version", float(old) if old else 0.0)
            stage.log_metric("to_version", float(new))
            stage.log_info("change", f"{old} -> {new}")
    except RollbackError as exc:
        logger.error("Rollback refused: %s", exc)
        return 1
    logger.info("Champion moved from version %s to %s; serving switches within one polling "
                "interval.", old, new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
