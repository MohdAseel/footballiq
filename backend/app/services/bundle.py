"""Serving bundle: player table, role profiles, feature metadata and drift reference.

The bundle is produced by the training stage and logged to the champion model's MLflow run, so
the data shown in the UI always matches the served model version. Every file is verified
against SHA-256 checksums before use.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

BUNDLE_FILES = ("players.parquet", "role_profiles.json", "drift_reference.json",
                "feature_meta.json")


class BundleIntegrityError(RuntimeError):
    """Raised when a bundle file is missing or its checksum does not match."""


def _sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(directory: Path) -> None:
    """Check every bundle file against ``checksums.json``.

    Raises:
        BundleIntegrityError: on a missing file or a checksum mismatch.
    """
    manifest_path = directory / "checksums.json"
    if not manifest_path.exists():
        raise BundleIntegrityError(f"{manifest_path} is missing")
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in BUNDLE_FILES:
        path = directory / name
        if not path.exists():
            raise BundleIntegrityError(f"Bundle file {name} is missing")
        if expected.get(name) != _sha256(path):
            raise BundleIntegrityError(f"Checksum mismatch for {name}")


@dataclass
class ServingBundle:
    """In-memory serving bundle."""

    players: pd.DataFrame
    role_profiles: dict[str, Any]
    drift_reference: dict[str, Any]
    meta: dict[str, Any]
    source: str
    version: str | None = None
    run_id: str | None = None
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def features(self) -> list[str]:
        """Model feature names, in model order."""
        return [f["name"] for f in self.meta["features"]]

    @property
    def catalog(self) -> dict[str, dict[str, Any]]:
        """Feature name -> {label, group, description}."""
        return {f["name"]: f for f in self.meta["features"]}

    @property
    def roles(self) -> dict[str, dict[str, str]]:
        """Role code -> {label, description}."""
        return self.meta["roles"]

    def role_label(self, role: str) -> str:
        """Human-readable role name."""
        return self.roles.get(role, {}).get("label", role)


def load_bundle_dir(directory: Path, source: str, version: str | None = None,
                    run_id: str | None = None, verify: bool = True) -> ServingBundle:
    """Load a bundle from a local directory."""
    if verify:
        verify_checksums(directory)

    def read(name: str) -> Any:
        return json.loads((directory / name).read_text(encoding="utf-8"))

    bundle = ServingBundle(
        players=pd.read_parquet(directory / "players.parquet"),
        role_profiles=read("role_profiles.json"),
        drift_reference=read("drift_reference.json"),
        meta=read("feature_meta.json"),
        source=source,
        version=version,
        run_id=run_id,
    )
    logger.info("Serving bundle loaded from %s (%d players, version %s)", source,
                len(bundle.players), version)
    return bundle


def download_bundle(tracking_uri: str, run_id: str, cache_dir: Path) -> Path:
    """Download the ``serving_bundle`` artifacts of ``run_id`` and return the local folder."""
    import mlflow

    target = cache_dir / run_id
    target.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="serving_bundle",
                                                dst_path=str(target),
                                                tracking_uri=tracking_uri)
    return Path(local)
