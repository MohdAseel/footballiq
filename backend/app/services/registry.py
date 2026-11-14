"""MLflow model registry access: served version, version list and rollback."""

from __future__ import annotations

import json
import logging
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from app.core.errors import BadRequestError, NotFoundError, UpstreamError

logger = logging.getLogger(__name__)


def _ts(millis: int | None) -> datetime | None:
    """MLflow millisecond timestamp -> aware datetime."""
    return datetime.fromtimestamp(millis / 1000, tz=UTC) if millis else None


class RegistryService:
    """Wraps the MLflow client for model-version operations."""

    def __init__(self, client: MlflowClient, model_name: str, alias: str,
                 previous_alias: str) -> None:
        """Bind the service to one registered model and its aliases."""
        self.client, self.model_name = client, model_name
        self.alias, self.previous_alias = alias, previous_alias

    def version_by_alias(self, alias: str) -> Any | None:
        """Model version holding ``alias`` or ``None``."""
        try:
            return self.client.get_model_version_by_alias(self.model_name, alias)
        except MlflowException:
            return None

    def champion(self) -> Any | None:
        """Model version currently served."""
        return self.version_by_alias(self.alias)

    def versions(self) -> list[dict[str, Any]]:
        """All versions of the registered model, newest first."""
        try:
            found = self.client.search_model_versions(f"name='{self.model_name}'")
            # search_model_versions does not fill in aliases; the registered model has them.
            alias_map = dict(getattr(self.client.get_registered_model(self.model_name),
                                     "aliases", None) or {})
        except MlflowException as exc:
            raise UpstreamError(f"Model registry unavailable: {exc}") from exc
        by_version: dict[str, list[str]] = {}
        for alias, version in alias_map.items():
            by_version.setdefault(str(version), []).append(alias)
        result = [{
            "version": str(v.version),
            "aliases": sorted(set(getattr(v, "aliases", None) or [])
                              | set(by_version.get(str(v.version), []))),
            "status": str(v.status),
            "created_at": _ts(v.creation_timestamp),
            "run_id": v.run_id,
            "tags": dict(v.tags or {}),
        } for v in found]
        return sorted(result, key=lambda v: int(v["version"]), reverse=True)

    def model_card(self, version: int) -> dict[str, Any]:
        """Model card logged by the ``register`` stage for ``version``.

        Raises:
            NotFoundError: unknown version, or a version trained before model cards existed.
        """
        try:
            found = self.client.get_model_version(self.model_name, str(version))
        except MlflowException as exc:
            raise NotFoundError(f"Model version {version} does not exist.") from exc
        run_id = found.run_id or (found.tags or {}).get("train_run_id")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = self.client.download_artifacts(run_id, "model_card/model_card.json", tmp)
                card = json.loads(Path(path).read_text(encoding="utf-8"))
        except (MlflowException, OSError, ValueError, TypeError) as exc:
            raise NotFoundError(f"Model version {version} has no model card (it was trained "
                                "before model cards were added).") from exc
        return {**card, "version": str(version)}

    def rollback(self, version: int | None) -> dict[str, Any]:
        """Point ``champion`` at ``version`` (default: the ``previous`` alias).

        Raises:
            BadRequestError: nothing to roll back to.
            NotFoundError: the requested version does not exist.
        """
        current = self.champion()
        if version is None:
            target = self.version_by_alias(self.previous_alias)
            if target is None:
                raise BadRequestError("No previous model version is available for rollback.")
            target_version = str(target.version)
        else:
            target_version = str(version)
            try:
                self.client.get_model_version(self.model_name, target_version)
            except MlflowException as exc:
                raise NotFoundError(f"Model version {version} does not exist.") from exc
        if current is not None and str(current.version) == target_version:
            raise BadRequestError(f"Version {target_version} is already being served.")
        if current is not None:
            self.client.set_registered_model_alias(self.model_name, self.previous_alias,
                                                   current.version)
        self.client.set_registered_model_alias(self.model_name, self.alias, target_version)
        logger.warning("Rollback: champion %s -> %s",
                       current.version if current else None, target_version)
        return {
            "previous_champion": str(current.version) if current else None,
            "new_champion": target_version,
            "message": f"Version {target_version} is now served. The model server and the "
                       "backend switch over within one polling interval.",
        }
