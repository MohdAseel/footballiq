"""All ``/api/v1`` endpoints. Route handlers are synchronous so blocking I/O runs in a thread pool.

Endpoint contract (paths, methods, schemas, status codes) is documented in the Low-Level Design
(``docs/report/body/lld.tex``, built to ``docs/pdf/3_Low_Level_Design.pdf``).
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Query

from app import __version__
from app.api.deps import get_services
from app.core.errors import ApiError, NotFoundError
from app.core.metrics import ALERTS_RECEIVED, KNOWN_PLAYER, RETRAIN_TRIGGERS
from app.schemas import (
    FEATURE_BOUNDS,
    AlertAck,
    AlertmanagerWebhook,
    CompareResponse,
    DriftReport,
    FeatureInfo,
    FilterOptions,
    HealthResponse,
    HeatmapResponse,
    MisfitsResponse,
    ModelCard,
    ModelInfo,
    ModelVersionInfo,
    PipelineDag,
    PipelineRunsResponse,
    PlayerProfile,
    PlayerSearchResponse,
    PredictionResponse,
    PredictRequest,
    ReadyResponse,
    RoleInfo,
    RoleProfile,
    RollbackRequest,
    RollbackResponse,
    RunnerStatus,
    SimilarPlayersResponse,
    StageSummary,
    TimelineResponse,
    TriggerRequest,
    TriggerResponse,
)
from app.services.container import Services

router = APIRouter(prefix="/api/v1")
Svc = Annotated[Services, Depends(get_services)]
KEY_PATTERN = r"^[0-9]+-[0-9]+-[0-9]+$"
PlayerKey = Annotated[str, Path(min_length=3, max_length=64, pattern=KEY_PATTERN,
                                 description="player_id-competition_id-season_id")]
Domain = Annotated[str | None, Query(max_length=40, description="Data domain filter")]
Competition = Annotated[str | None, Query(max_length=100, description="Competition filter")]
Season = Annotated[str | None, Query(max_length=20, description="Season filter")]


# ----- health ------------------------------------------------------------------------------
@router.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> dict:
    """Liveness probe: the process is up."""
    return {"status": "ok", "version": __version__}


@router.get("/ready", response_model=ReadyResponse, tags=["health"])
def ready(services: Svc) -> dict:
    """Readiness: bundle loaded and model server reachable."""
    checks = {
        "bundle_loaded": services._bundle is not None,
        "model_server": services.model_client.ready(),
    }
    detail = {"bundle_error": services.last_refresh_error,
              "model_version": services._bundle.version if services._bundle else None}
    return {"ready": all(checks.values()), "checks": checks, "detail": detail}


# ----- players -----------------------------------------------------------------------------
@router.get("/players", response_model=PlayerSearchResponse, tags=["players"])
def search_players(
    services: Svc,
    query: Annotated[str, Query(max_length=100, description="Part of a name or team")] = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    domain: Domain = None,
    competition: Competition = None,
    season: Season = None,
) -> dict:
    """Search players by name or team (accent-insensitive), optionally filtered."""
    results = services.store.search(query, limit, domain, competition, season)
    return {"query": query, "count": len(results), "results": results}


@router.get("/players/{player_key}", response_model=PlayerProfile, tags=["players"])
def player_profile(services: Svc, player_key: PlayerKey) -> dict:
    """Player profile with feature percentiles."""
    return services.store.profile(player_key)


@router.get("/players/{player_key}/predict", response_model=PredictionResponse,
            tags=["predictions"])
def predict_player(services: Svc, player_key: PlayerKey) -> dict:
    """Predict the role of an existing player and compare with the actual role."""
    store = services.store
    row = store.get(player_key)
    features = store.feature_frame(player_key).iloc[0].to_dict()
    payload = services.predict(features, source="player")
    payload.update(player_key=player_key, player_name=row["player_name"],
                   actual_role=row["role"])
    KNOWN_PLAYER.labels(str(payload["predicted_role"] == row["role"]).lower()).inc()
    return payload


@router.get("/players/{player_key}/similar", response_model=SimilarPlayersResponse,
            tags=["players"])
def similar_players(
    services: Svc,
    player_key: PlayerKey,
    k: Annotated[int, Query(ge=1, le=50)] = 10,
    same_role: bool = False,
    domain: Domain = None,
    competition: Competition = None,
    season: Season = None,
) -> dict:
    """Most similar players by statistical profile (candidates optionally filtered)."""
    return {"player_key": player_key, "same_role": same_role,
            "results": services.store.similar(player_key, k, same_role, domain, competition,
                                              season)}


@router.get("/players/{player_key}/heatmap", response_model=HeatmapResponse, tags=["players"])
def player_heatmap(services: Svc, player_key: PlayerKey) -> dict:
    """Where on the pitch the player touches the ball (share per zone)."""
    return services.store.heatmap(player_key)


@router.get("/players/{player_key}/timeline", response_model=TimelineResponse,
            tags=["players"])
def player_timeline(services: Svc, player_key: PlayerKey) -> dict:
    """All seasons of the same player with role probabilities, oldest first."""
    return services.store.timeline(player_key)


@router.get("/compare", response_model=CompareResponse, tags=["players"])
def compare_players(
    services: Svc,
    a: Annotated[str, Query(min_length=3, max_length=64, pattern=KEY_PATTERN,
                            description="First player key")],
    b: Annotated[str, Query(min_length=3, max_length=64, pattern=KEY_PATTERN,
                            description="Second player key")],
) -> dict:
    """Two players side by side: profiles, role probabilities and biggest differences."""
    return services.store.compare(a, b)


@router.get("/filters", response_model=FilterOptions, tags=["players"])
def filter_options(services: Svc) -> dict:
    """Domains, competitions and seasons available for filtering."""
    return services.store.filters()


@router.get("/insights/misfits", response_model=MisfitsResponse, tags=["insights"])
def misfits(
    services: Svc,
    competition: Annotated[str | None, Query(max_length=100)] = None,
    min_confidence: Annotated[float, Query(ge=0.0, le=1.0)] = 0.6,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict:
    """Players whose statistics point to a different role than the one they were listed in."""
    results = services.store.misfits(competition, min_confidence, limit)
    return {"competition": competition, "min_confidence": min_confidence,
            "count": len(results), "results": results}


@router.get("/models/{version}/card", response_model=ModelCard, tags=["models"])
def model_card(services: Svc, version: Annotated[int, Path(ge=1)]) -> dict:
    """Model card of a registered version: data, metrics per domain, limitations and bias."""
    return services.registry.model_card(version)

# ----- predictions -------------------------------------------------------------------------
@router.post("/predict", response_model=PredictionResponse, tags=["predictions"])
def predict(services: Svc, request: PredictRequest) -> dict:
    """Predict the role from manually entered statistics."""
    payload = services.predict(request.stats.model_dump(), source="manual")
    payload["player_name"] = request.player_name
    return payload


# ----- features and roles ------------------------------------------------------------------
@router.get("/features", response_model=list[FeatureInfo], tags=["roles"])
def features(services: Svc) -> list[dict]:
    """Model features with labels, allowed ranges and defaults (average player)."""
    bundle = services.bundle
    ranges = bundle.meta["ranges"]
    return [{
        "feature": f, "label": info["label"], "group": info["group"],
        "description": info["description"],
        "min": FEATURE_BOUNDS[f][0], "max": FEATURE_BOUNDS[f][1],
        "default": round(ranges[f]["mean"], 3),
        "typical_low": round(ranges[f]["p01"], 3), "typical_high": round(ranges[f]["p99"], 3),
    } for f, info in bundle.catalog.items()]


@router.get("/roles", response_model=list[RoleInfo], tags=["roles"])
def roles(services: Svc) -> list[dict]:
    """All roles the model can predict."""
    bundle = services.bundle
    return [{"role": r, "label": info["label"], "description": info["description"],
             "count": bundle.role_profiles.get(r, {}).get("count", 0)}
            for r, info in bundle.roles.items()]


@router.get("/roles/{role}/profile", response_model=RoleProfile, tags=["roles"])
def role_profile(services: Svc,
                 role: Annotated[str, Path(min_length=1, max_length=4)]) -> dict:
    """Typical stat sheet of a role (median and inter-quartile range)."""
    bundle = services.bundle
    profile = bundle.role_profiles.get(role.upper())
    if profile is None:
        raise NotFoundError(f"Role '{role}' does not exist.")
    catalog = bundle.catalog
    return {
        "role": role.upper(), "label": profile["label"], "description": profile["description"],
        "count": profile["count"],
        "features": [{"feature": f, "label": catalog[f]["label"], "group": catalog[f]["group"],
                      "description": catalog[f]["description"], **stats}
                     for f, stats in profile["features"].items()],
    }


# ----- models ------------------------------------------------------------------------------
@router.get("/model/info", response_model=ModelInfo, tags=["models"])
def model_info(services: Svc) -> dict:
    """The model version currently served by this backend."""
    bundle = services._bundle
    champion = services.registry.champion() if not services.settings.bundle_dir else None
    tags = dict(champion.tags or {}) if champion is not None else {}
    metrics = {k.removeprefix("test_"): float(v) for k, v in tags.items()
               if k.startswith("test_")}
    return {
        "model_name": services.settings.model_name,
        "alias": services.settings.model_alias,
        "version": bundle.version if bundle else None,
        "run_id": bundle.run_id if bundle else None,
        "family": bundle.meta.get("model_family") if bundle else None,
        "git_commit": bundle.meta.get("git_commit") if bundle else None,
        "metrics": metrics,
        "loaded_at": bundle.loaded_at if bundle else None,
        "bundle_source": bundle.source if bundle else None,
    }


@router.get("/models/versions", response_model=list[ModelVersionInfo], tags=["models"])
def model_versions(services: Svc) -> list[dict]:
    """All registered model versions with aliases and tags."""
    return services.registry.versions()


@router.post("/models/rollback", response_model=RollbackResponse, tags=["models"])
def rollback(services: Svc, request: RollbackRequest) -> dict:
    """Serve an earlier model version (default: the ``previous`` alias)."""
    result = services.registry.rollback(request.version)
    services.refresh()
    return result


# ----- pipeline ----------------------------------------------------------------------------
@router.get("/pipeline/dag", response_model=PipelineDag, tags=["pipeline"])
def pipeline_dag(services: Svc) -> dict:
    """DVC pipeline graph with the latest status of each stage."""
    return services.pipeline.dag()


@router.get("/pipeline/runs", response_model=PipelineRunsResponse, tags=["pipeline"])
def pipeline_runs(
    services: Svc,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    status: Literal["success", "failed"] | None = None,
) -> dict:
    """Recent stage executions, newest first."""
    runs = services.pipeline.runs(limit, status)
    return {"count": len(runs), "runs": runs}


@router.get("/pipeline/stages", response_model=list[StageSummary], tags=["pipeline"])
def pipeline_stages(services: Svc) -> list[dict]:
    """Per-stage success/failure counts, durations and last error."""
    return services.pipeline.stages()


@router.post("/pipeline/trigger", response_model=TriggerResponse, status_code=202,
             tags=["pipeline"])
def pipeline_trigger(services: Svc, request: TriggerRequest) -> dict:
    """Start a pipeline run (or a forced retraining) through the pipeline runner."""
    try:
        result = services.pipeline.trigger(request.reason, retrain=request.retrain,
                                           source="manual")
    except ApiError:
        RETRAIN_TRIGGERS.labels("manual", "error").inc()
        raise
    RETRAIN_TRIGGERS.labels("manual", "started" if result["accepted"] else "rejected").inc()
    return result


@router.get("/pipeline/runner", response_model=RunnerStatus, tags=["pipeline"])
def pipeline_runner(services: Svc) -> dict:
    """State of the pipeline runner: current run, recent runs and retraining cool-down."""
    return services.pipeline.runner_status()


@router.post("/alerts", response_model=AlertAck, tags=["monitoring"])
def alerts(services: Svc, payload: AlertmanagerWebhook) -> dict:
    """Alertmanager webhook. Firing alerts labelled ``action=retrain`` start a retraining run.

    Runner problems are reported in the acknowledgement instead of an error status, so
    Alertmanager does not resend the notification in a tight loop.
    """
    names = []
    for alert in payload.alerts:
        name = alert.labels.get("alertname", "unknown")
        ALERTS_RECEIVED.labels(name, alert.status).inc()
        if alert.status == "firing" and alert.labels.get("action") == "retrain":
            names.append(name)
    message, retrain = "Alerts recorded.", False
    if names:
        reason = "alert: " + ", ".join(sorted(set(names)))
        try:
            result = services.pipeline.trigger(reason, retrain=True, source="alert")
            message, retrain = result["message"], result["accepted"]
            RETRAIN_TRIGGERS.labels("alert", "started" if retrain else "rejected").inc()
        except ApiError as exc:
            RETRAIN_TRIGGERS.labels("alert", "error").inc()
            message = exc.message
    return {"received": len(payload.alerts), "retrain_triggered": retrain, "message": message}


# ----- monitoring --------------------------------------------------------------------------
@router.get("/monitoring/drift", response_model=DriftReport, tags=["monitoring"])
def drift(services: Svc) -> dict:
    """PSI of recent prediction inputs against the training distribution."""
    return services.drift.report()
