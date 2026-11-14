"""Fixtures: a synthetic serving bundle and fake model/registry/pipeline services."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import BadRequestError, NotFoundError, ServiceUnavailableError
from app.main import create_app
from app.services.container import Services
from pipelines.feature_catalog import FEATURE_GROUPS
from pipelines.train import write_serving_bundle

ROLES = ["CB", "FB", "DM", "CM", "AM", "W", "CF"]
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


def _players() -> pd.DataFrame:
    """Synthetic player-seasons, 12 per role, with role-dependent feature levels.

    Players 7000-7001 (CF) also have a tournament season, so timelines have two points.
    Out-of-fold predictions say CF for every advanced player; CB player 1000 is listed as CB
    but predicted DM (an out-of-position example).
    """
    rng = np.random.default_rng(1)
    rows = []
    for r, role in enumerate(ROLES):
        for i in range(12):
            values = {f: float(abs(rng.normal(1 + r * 0.3, 0.2))) for f in FEATURES}
            values.update(pass_completion=0.8, dribble_success=0.5, avg_x=15.0 + r * 12,
                          avg_width=5.0 + (r % 3) * 8, std_x=15.0, std_y=10.0,
                          pass_share=0.05 + r * 0.01, receive_share=0.06, betweenness=0.1,
                          zone_entropy=0.6, def_third_share=0.5 - r * 0.06,
                          att_third_share=0.1 + r * 0.05, central_share=0.4,
                          avg_shot_distance=30.0 - r * 2, xa_p90=0.05 + r * 0.04)
            pid = 1000 * (r + 1) + i
            zones = {f"zone_share_{z:02d}": 1 / 18 for z in range(18)}
            probs = {f"prob_{c}": (0.7 if c == role else 0.3 / 6) for c in ROLES}
            predicted = "DM" if pid == 1000 else role
            if pid == 1000:
                probs.update(prob_CB=0.1, prob_DM=0.8)
            extra = {**zones, **probs, "predicted_role": predicted,
                     "predicted_confidence": max(probs.values()), "domain": "club_full"}
            rows.append({**extra, "player_key": f"{pid}-2-27", "player_id": pid,
                         "player_name": f"Player Ö{role}{i}", "team_name": f"Team {i % 4}",
                         "competition_id": 2, "season_id": 27,
                         "competition_name": "Premier League", "season_name": "2015/2016",
                         "minutes": 900.0 + i * 10, "matches": 12, "role": role,
                         "role_share": 0.9, "primary_position": "Center Back",
                         f"minutes_{role}": 900.0, **values})
    frame = pd.DataFrame(rows)
    extra_seasons = frame[frame["player_id"].isin([7000, 7001])].copy()
    extra_seasons["player_key"] = extra_seasons["player_id"].astype(str) + "-43-106"
    extra_seasons["competition_id"], extra_seasons["season_id"] = 43, 106
    extra_seasons["competition_name"], extra_seasons["season_name"] = "FIFA World Cup", "2022"
    extra_seasons["domain"] = "tournament"
    return pd.concat([frame, extra_seasons], ignore_index=True)


@pytest.fixture(scope="session")
def bundle_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Bundle written with the same function the training stage uses."""
    directory = tmp_path_factory.mktemp("bundle")
    players = _players()
    write_serving_bundle(directory, players, players, FEATURES, sorted(ROLES),
                         {"model_family": "logreg", "git_commit": "abc123",
                          "train_run_id": "run1"})
    return directory


class FakeModelClient:
    """Predicts CF for advanced players and CB otherwise; records calls."""

    def __init__(self, available: bool = True) -> None:
        self.available, self.calls = available, 0

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        from app.core.errors import ModelUnavailableError

        if not self.available:
            raise ModelUnavailableError("The prediction service is not reachable.")
        self.calls += 1
        rows = []
        for _, x in frame.iterrows():
            role = "CF" if x["avg_x"] > 60 else "CB"
            row: dict[str, Any] = {"predicted_role": role, "confidence": 0.7,
                                   "explanation_method": "linear"}
            row.update({f"prob__{r}": (0.7 if r == role else 0.05) for r in ROLES})
            row.update({f"contrib__{f}": float(x[f]) / 100 - 0.01 for f in frame.columns})
            rows.append(row)
        return pd.DataFrame(rows)

    def ready(self) -> bool:
        return self.available


class FakeRegistry:
    """In-memory registry with versions 1 and 2 (2 is champion)."""

    def __init__(self) -> None:
        self.champion_version = "2"

    def champion(self) -> None:
        return None

    def versions(self) -> list[dict[str, Any]]:
        return [{"version": v, "aliases": ["champion"] if v == self.champion_version else [],
                 "status": "READY", "created_at": None, "run_id": f"r{v}",
                 "tags": {"test_macro_f1": "0.8"}} for v in ("2", "1")]

    def model_card(self, version: int) -> dict[str, Any]:
        if str(version) != "2":
            raise NotFoundError(f"Model version {version} has no model card.")
        return {"version": "2", "model": {"family": "logreg"}, "data": {"player_seasons": 84},
                "metrics": {"test_macro_f1": 0.8, "per_domain": {}},
                "limitations": ["synthetic"], "biases": []}

    def rollback(self, version: int | None) -> dict[str, Any]:
        target = str(version or 1)
        if target == self.champion_version:
            raise BadRequestError(f"Version {target} is already being served.")
        previous, self.champion_version = self.champion_version, target
        return {"previous_champion": previous, "new_champion": target, "message": "ok"}


class FakePipeline:
    """Pipeline service with one success and one failure; trigger is configurable."""

    def __init__(self, runner: bool = False) -> None:
        self.runner, self.triggered = runner, []

    def runs(self, limit: int, status: str | None = None) -> list[dict[str, Any]]:
        runs = [
            {"run_id": "a", "stage": "train", "status": "success", "pipeline_run_id": "p1",
             "started_at": None, "finished_at": None, "duration_s": 12.0, "git_commit": "c",
             "host_os": "linux", "metrics": {"cv_macro_f1": 0.8}, "error": None},
            {"run_id": "b", "stage": "fetch", "status": "failed", "pipeline_run_id": "p1",
             "started_at": None, "finished_at": None, "duration_s": 1.0, "git_commit": "c",
             "host_os": "linux", "metrics": {}, "error": "RuntimeError: network"},
        ]
        return [r for r in runs if status is None or r["status"] == status][:limit]

    def stages(self) -> list[dict[str, Any]]:
        return [{"stage": "train", "last_status": "success", "last_run_at": None,
                 "last_duration_s": 12.0, "successes": 1, "failures": 0, "last_error": None,
                 "metrics": {}}]

    def dag(self) -> dict[str, Any]:
        return {"nodes": [{"id": "split", "status": "success"},
                          {"id": "train", "status": None}],
                "edges": [{"source": "split", "target": "train"}]}

    def trigger(self, reason: str, retrain: bool = False,
                source: str = "manual") -> dict[str, Any]:
        if not self.runner:
            raise ServiceUnavailableError("Automatic pipeline runs are not enabled.")
        self.triggered.append((reason, retrain, source))
        return {"accepted": True, "message": "Pipeline run started.", "pipeline_run_id": "x"}

    def runner_status(self) -> dict[str, Any]:
        if not self.runner:
            return {"available": False, "message": "Automatic pipeline runs are not enabled."}
        return {"available": True, "message": None, "running": True,
                "cooldown_remaining_s": 0.0,
                "current": {"pipeline_run_id": "x", "reason": "manual", "source": "manual",
                            "retrain": False, "status": "running",
                            "started_at": "2026-01-01T00:00:00+00:00"},
                "history": []}


def make_services(bundle_dir: Path, **kwargs: Any) -> Services:
    """Services wired to fakes and the local bundle."""
    settings = Settings(bundle_dir=str(bundle_dir), drift_min_samples=5, drift_window=50,
                        dvc_yaml_path="does-not-exist.yaml")
    return Services(settings, model_client=kwargs.get("model", FakeModelClient()),
                    registry=kwargs.get("registry", FakeRegistry()),
                    pipeline=kwargs.get("pipeline", FakePipeline()))


@pytest.fixture
def services(bundle_dir: Path) -> Services:
    """Default fake services."""
    return make_services(bundle_dir)


@pytest.fixture
def client(services: Services) -> TestClient:
    """TestClient running the full app (lifespan loads the bundle)."""
    app = create_app(services.settings, services)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_stats(bundle_dir: Path) -> dict[str, float]:
    """A valid manual-input payload (a forward-like player)."""
    players = _players()
    row = players[players["role"] == "CF"].iloc[0]
    return {f: float(row[f]) for f in FEATURES}
