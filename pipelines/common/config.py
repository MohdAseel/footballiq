"""Configuration access: repository paths and the central ``params.yaml`` file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Return the repository root.

    The ``FIQ_ROOT`` environment variable wins; otherwise the current working directory is used,
    because DVC always runs stage commands from the repository root.
    """
    return Path(os.environ.get("FIQ_ROOT", os.getcwd())).resolve()


@dataclass(frozen=True)
class Paths:
    """All file-system locations used by the pipeline, relative to one repository root."""

    root: Path

    @property
    def raw(self) -> Path:
        """Raw StatsBomb downloads (gzip JSON)."""
        return self.root / "data" / "raw"

    @property
    def raw_events(self) -> Path:
        """Raw event files, one per match."""
        return self.raw / "events"

    @property
    def raw_lineups(self) -> Path:
        """Raw lineup files, one per match."""
        return self.raw / "lineups"

    @property
    def raw_matches(self) -> Path:
        """Raw match lists, one per competition-season."""
        return self.raw / "matches"

    @property
    def manifest(self) -> Path:
        """List of matches selected by the current configuration."""
        return self.raw / "manifest.json"

    @property
    def interim(self) -> Path:
        """Per player-match tables produced by the Ray preprocessing stage."""
        return self.root / "data" / "interim"

    @property
    def processed(self) -> Path:
        """Model-ready feature tables and splits."""
        return self.root / "data" / "processed"

    @property
    def model_dir(self) -> Path:
        """Local MLflow pyfunc model directory (DVC-tracked)."""
        return self.root / "models" / "model"

    @property
    def serving_bundle(self) -> Path:
        """Data the backend needs next to the model (players, role profiles, drift reference)."""
        return self.root / "models" / "serving_bundle"

    @property
    def reports(self) -> Path:
        """Stage reports, metrics and plots."""
        return self.root / "reports"

    @property
    def logs(self) -> Path:
        """Local, untracked logs (pipeline history)."""
        return self.root / "logs"


def get_paths(root: Path | None = None) -> Paths:
    """Build a :class:`Paths` object for ``root`` (defaults to :func:`repo_root`)."""
    return Paths(root=(root or repo_root()))


def load_params(path: Path | None = None) -> dict[str, Any]:
    """Load ``params.yaml`` as a dictionary.

    Raises:
        FileNotFoundError: if the parameters file does not exist.
        ValueError: if the file does not contain a mapping.
    """
    params_path = path or (repo_root() / "params.yaml")
    with open(params_path, encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    if not isinstance(params, dict):
        raise ValueError(f"{params_path} must contain a YAML mapping")
    return params


def env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to ``default`` when unset or invalid."""
    value = os.environ.get(name, "").strip()
    try:
        return int(value) if value else default
    except ValueError:
        return default


def n_jobs() -> int:
    """CPU cores scikit-learn may use (``FIQ_N_JOBS``, default 4, at least 1).

    All-core load overheats thin laptops, so parallelism is capped instead of ``n_jobs=-1``.
    """
    return max(1, env_int("FIQ_N_JOBS", 4))


def domain_lookup(params: dict[str, Any]) -> dict[tuple[str, str], str]:
    """Map ``(competition_name, season_name)`` to its data domain from ``params.yaml``.

    Domains: ``club_full`` (complete league seasons), ``club_team`` (one club's matches only)
    and ``tournament`` (national-team tournaments). Unlisted pairs are not expected; callers
    fall back to ``"unknown"``.
    """
    return {(c["competition_name"], c["season_name"]): c.get("domain", "unknown")
            for c in params["data"]["competitions"]}
