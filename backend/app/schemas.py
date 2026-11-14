"""Pydantic request/response models. These are the API contract documented in the LLD."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

# Allowed range of every model feature: (minimum, maximum).
# Bounds are generous enough for any real player and reject impossible values.
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "goals_p90": (0, 5), "npxg_p90": (0, 5), "shots_p90": (0, 20),
    "shots_on_target_p90": (0, 10), "touches_in_box_p90": (0, 40), "key_passes_p90": (0, 15),
    "assists_p90": (0, 5), "passes_att_p90": (0, 200), "pass_completion": (0, 1),
    "progressive_passes_p90": (0, 50), "long_passes_p90": (0, 60), "crosses_p90": (0, 30),
    "through_balls_p90": (0, 10), "passes_into_box_p90": (0, 20), "receipts_p90": (0, 200),
    "carries_p90": (0, 150), "progressive_carries_p90": (0, 40), "dribbles_att_p90": (0, 30),
    "dribble_success": (0, 1), "ball_losses_p90": (0, 30), "tackles_p90": (0, 20),
    "interceptions_p90": (0, 20), "clearances_p90": (0, 40), "blocks_p90": (0, 20),
    "pressures_p90": (0, 80), "ball_recoveries_p90": (0, 40), "aerials_won_p90": (0, 30),
    "fouls_committed_p90": (0, 10), "avg_x": (0, 120), "avg_width": (0, 40),
    "std_x": (0, 60), "std_y": (0, 40),
    "final_third_entries_p90": (0, 60), "box_entries_p90": (0, 40), "xt_added_p90": (-2, 3),
    "pass_share": (0, 1), "receive_share": (0, 1), "betweenness": (0, 1),
    "zone_entropy": (0, 1), "def_third_share": (0, 1), "att_third_share": (0, 1),
    "central_share": (0, 1), "counterpressures_p90": (0, 40), "high_regains_p90": (0, 30),
    "xa_p90": (0, 3), "avg_shot_distance": (0, 130),
}

PlayerStats = create_model(  # type: ignore[call-overload]
    "PlayerStats",
    __config__=ConfigDict(extra="forbid"),
    **{name: (float, Field(..., ge=lo, le=hi, description=f"{name} (allowed {lo}-{hi})"))
       for name, (lo, hi) in FEATURE_BOUNDS.items()},
)
PlayerStats.__doc__ = "All model features of one player. Per-90 rates, ratios 0-1, pitch units."


class PredictRequest(BaseModel):
    """Manual prediction request."""

    model_config = ConfigDict(extra="forbid")

    stats: PlayerStats  # type: ignore[valid-type]
    player_name: str | None = Field(None, max_length=100, description="Optional display name")


class RoleProbability(BaseModel):
    """Probability of one role."""

    role: str
    label: str
    probability: float = Field(..., ge=0, le=1)


class FeatureContribution(BaseModel):
    """How one feature influenced the predicted role."""

    feature: str
    label: str
    group: str
    value: float
    contribution: float
    direction: Literal["supports", "opposes"]
    role_median: float | None
    description: str


class PredictionResponse(BaseModel):
    """Role prediction with confidence, alternatives and explanation."""

    predicted_role: str
    role_label: str
    role_description: str
    confidence: float = Field(..., ge=0, le=1)
    alternatives: list[RoleProbability]
    probabilities: list[RoleProbability]
    explanation: list[FeatureContribution]
    explanation_method: str
    model_version: str | None
    player_key: str | None = None
    player_name: str | None = None
    actual_role: str | None = None


class PlayerSummary(BaseModel):
    """Identity and headline facts of one player-season."""

    player_key: str
    player_name: str
    team_name: str | None
    competition_name: str | None
    season_name: str | None
    minutes: float
    matches: int
    role: str
    role_label: str


class PlayerSearchResponse(BaseModel):
    """Result of a player search."""

    query: str
    count: int
    results: list[PlayerSummary]


class FeatureValue(BaseModel):
    """A feature value with its percentile among all players and among same-role players."""

    feature: str
    label: str
    group: str
    value: float
    percentile_all: float = Field(..., ge=0, le=100)
    percentile_role: float = Field(..., ge=0, le=100)
    role_median: float | None
    description: str


class PlayerProfile(BaseModel):
    """Full profile of a player-season."""

    player: PlayerSummary
    primary_position: str | None
    role_share: float
    role_minutes: dict[str, float]
    features: list[FeatureValue]


class SimilarPlayer(PlayerSummary):
    """A player similar to the reference player."""

    similarity: float = Field(..., ge=0, le=100)


class SimilarPlayersResponse(BaseModel):
    """Most similar players to ``player_key``."""

    player_key: str
    same_role: bool
    results: list[SimilarPlayer]


class FilterOptions(BaseModel):
    """Values accepted by the domain, competition and season filters."""

    domains: list[str]
    competitions: list[str]
    seasons: list[str]


class HeatmapResponse(BaseModel):
    """Share of a player's touches in each pitch zone (rows = bands from the own goal)."""

    player: PlayerSummary
    bands: int
    lanes: int
    band_length_yards: float
    lane_width_yards: float
    shares: list[list[float]] = Field(..., description="bands x lanes, values sum to 1")


class TimelinePoint(PlayerSummary):
    """One season of a player with the model's out-of-fold role probabilities."""

    predicted_role: str | None
    probabilities: list[RoleProbability]


class TimelineResponse(BaseModel):
    """All seasons of one player in chronological order."""

    player_id: int
    player_name: str
    seasons: list[TimelinePoint]


class StatDifference(BaseModel):
    """A statistic on which two players differ, in standard deviations."""

    feature: str
    label: str
    group: str
    value_a: float
    value_b: float
    difference_sd: float


class CompareResponse(BaseModel):
    """Two player profiles side by side."""

    a: PlayerProfile
    b: PlayerProfile
    probabilities_a: list[RoleProbability]
    probabilities_b: list[RoleProbability]
    differences: list[StatDifference]
    similarity: float = Field(..., ge=0, le=100)


class Misfit(PlayerSummary):
    """A player whose statistics point to a different role than the listed one."""

    predicted_role: str
    predicted_label: str
    confidence: float = Field(..., ge=0, le=1)


class MisfitsResponse(BaseModel):
    """Out-of-position insights."""

    competition: str | None
    min_confidence: float
    count: int
    results: list[Misfit]


class ModelCard(BaseModel):
    """Model card of one registered version (data, metrics, limitations, bias)."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    version: str
    created_at: str | None = None
    model: dict[str, Any]
    data: dict[str, Any]
    metrics: dict[str, Any]
    registry: dict[str, Any] = Field(default_factory=dict)
    intended_use: str = ""
    limitations: list[str] = Field(default_factory=list)
    biases: list[str] = Field(default_factory=list)


class FeatureInfo(BaseModel):
    """Description, allowed range and default value of one model feature (for input forms)."""

    feature: str
    label: str
    group: str
    description: str
    min: float
    max: float
    default: float
    typical_low: float
    typical_high: float


class RoleInfo(BaseModel):
    """A tactical role."""

    role: str
    label: str
    description: str
    count: int


class RoleProfileFeature(BaseModel):
    """Typical value range of one feature for a role."""

    feature: str
    label: str
    group: str
    median: float
    p25: float
    p75: float
    description: str


class RoleProfile(BaseModel):
    """Typical stat sheet of a role."""

    role: str
    label: str
    description: str
    count: int
    features: list[RoleProfileFeature]


class ModelInfo(BaseModel):
    """The model currently served."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    alias: str
    version: str | None
    run_id: str | None
    family: str | None
    git_commit: str | None
    metrics: dict[str, float]
    loaded_at: datetime | None
    bundle_source: str | None


class ModelVersionInfo(BaseModel):
    """One registered model version."""

    version: str
    aliases: list[str]
    status: str
    created_at: datetime | None
    run_id: str | None
    tags: dict[str, str]


class RollbackRequest(BaseModel):
    """Rollback target; ``None`` means the version holding the ``previous`` alias."""

    model_config = ConfigDict(extra="forbid")

    version: int | None = Field(None, ge=1)


class RollbackResponse(BaseModel):
    """Result of a rollback."""

    previous_champion: str | None
    new_champion: str
    message: str


class PipelineRun(BaseModel):
    """One recorded pipeline stage execution."""

    run_id: str
    stage: str
    status: str
    pipeline_run_id: str | None
    started_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None
    git_commit: str | None
    host_os: str | None
    metrics: dict[str, float]
    error: str | None


class PipelineRunsResponse(BaseModel):
    """List of pipeline stage executions, newest first."""

    count: int
    runs: list[PipelineRun]


class StageSummary(BaseModel):
    """Aggregated history of one stage."""

    stage: str
    last_status: str | None
    last_run_at: datetime | None
    last_duration_s: float | None
    successes: int
    failures: int
    last_error: str | None
    metrics: dict[str, float]


class DagNode(BaseModel):
    """Pipeline stage node."""

    id: str
    status: str | None


class DagEdge(BaseModel):
    """Data dependency between two stages."""

    source: str
    target: str


class PipelineDag(BaseModel):
    """The DVC pipeline graph with the latest status per stage."""

    nodes: list[DagNode]
    edges: list[DagEdge]


class TriggerRequest(BaseModel):
    """Manual pipeline trigger."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field("manual", min_length=1, max_length=200)
    retrain: bool = Field(False, description="Force training, evaluation and registration on "
                                             "the current data even if nothing changed")


class TriggerResponse(BaseModel):
    """Result of a trigger request."""

    accepted: bool
    message: str
    pipeline_run_id: str | None = None


class RunnerRun(BaseModel):
    """One pipeline execution started by the pipeline runner."""

    pipeline_run_id: str
    reason: str
    source: str
    retrain: bool
    status: str
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_s: float | None = None
    exit_code: int | None = None


class RunnerStatus(BaseModel):
    """State of the pipeline runner (automatic and manual pipeline runs)."""

    available: bool
    message: str | None = None
    running: bool = False
    cooldown_remaining_s: float = 0.0
    current: RunnerRun | None = None
    history: list[RunnerRun] = Field(default_factory=list)


class AlertmanagerAlert(BaseModel):
    """One alert in an Alertmanager webhook payload."""

    model_config = ConfigDict(extra="allow")

    status: str
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)


class AlertmanagerWebhook(BaseModel):
    """Alertmanager webhook payload (version 4)."""

    model_config = ConfigDict(extra="allow")

    status: str
    alerts: list[AlertmanagerAlert]


class AlertAck(BaseModel):
    """Acknowledgement returned to Alertmanager."""

    received: int
    retrain_triggered: bool
    message: str


class DriftReport(BaseModel):
    """Population stability index of recent inputs vs. training data."""

    window_size: int
    min_samples: int
    threshold: float
    ready: bool
    max_psi: float | None
    drifted_features: list[str]
    psi: dict[str, float]


class HealthResponse(BaseModel):
    """Liveness."""

    status: Literal["ok"]
    version: str


class ReadyResponse(BaseModel):
    """Readiness with per-dependency checks."""

    ready: bool
    checks: dict[str, bool]
    detail: dict[str, Any]
