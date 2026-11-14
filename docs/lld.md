# FootballIQ — Low-Level Design: API Specification

This document specifies every REST endpoint of the FootballIQ backend and the two internal
services it calls. Sections 3 to 5 are generated from the live OpenAPI schema of the backend
(`GET /openapi.json`), so paths, parameters and models match the code. The interactive version
of the same specification is served at <http://localhost:8000/docs>.

## 1. Conventions

| Item | Value |
|---|---|
| Base URL (from the UI container) | `http://backend:8000/api/v1`, set by the `API_BASE_URL` environment variable |
| Base URL (from the host) | `http://localhost:8000/api/v1` |
| Format | JSON (`application/json`, UTF-8) for requests and responses |
| Validation | Every request and response is a Pydantic model (`backend/app/schemas.py`) |
| Authentication | None (local deployment); CORS restricted to the configured UI origin |
| Player key | `<player_id>-<competition_id>-<season_id>`, for example `3961-2-27` (one player-season-competition) |
| Monitoring | `GET /metrics` (Prometheus text format, outside `/api/v1`) |

## 2. Errors

Every error uses one body shape:

```json
{"error": {"code": "not_found", "message": "Player '1-2-3' was not found.", "details": null}}
```

| Status | `code` | Meaning |
|---|---|---|
| 400 | `bad_request` | The request is valid but cannot be carried out (for example rolling back to the version already served, or comparing a player with itself) |
| 404 | `not_found` | Unknown player, role or model version, or a feature the served model bundle does not provide |
| 422 | `validation_error` | Input failed validation; `details` lists each field and the reason |
| 500 | `internal_error` | Unexpected failure (logged with a stack trace) |
| 502 | `model_error` / `upstream_error` | The model server, MLflow registry or pipeline runner answered with an error |
| 503 | `model_unavailable` / `service_unavailable` | The model server, serving bundle or pipeline runner is not reachable |

A pipeline trigger that cannot start because a run is in progress or the automatic-retraining
cool-down is active is not an error: it returns `202` with `accepted: false` and a message.

## 3. Endpoint summary

| # | Method | Path | Purpose | Success |
|---|---|---|---|---|
| 1 | `GET` | `/api/v1/health` | Health | 200 |
| 2 | `GET` | `/api/v1/ready` | Ready | 200 |
| 3 | `GET` | `/api/v1/players` | Search Players | 200 |
| 4 | `GET` | `/api/v1/players/{player_key}` | Player Profile | 200 |
| 5 | `GET` | `/api/v1/players/{player_key}/predict` | Predict Player | 200 |
| 6 | `GET` | `/api/v1/players/{player_key}/similar` | Similar Players | 200 |
| 7 | `GET` | `/api/v1/players/{player_key}/heatmap` | Player Heatmap | 200 |
| 8 | `GET` | `/api/v1/players/{player_key}/timeline` | Player Timeline | 200 |
| 9 | `GET` | `/api/v1/compare` | Compare Players | 200 |
| 10 | `GET` | `/api/v1/filters` | Filter Options | 200 |
| 11 | `GET` | `/api/v1/insights/misfits` | Misfits | 200 |
| 12 | `GET` | `/api/v1/models/{version}/card` | Model Card | 200 |
| 13 | `POST` | `/api/v1/predict` | Predict | 200 |
| 14 | `GET` | `/api/v1/features` | Features | 200 |
| 15 | `GET` | `/api/v1/roles` | Roles | 200 |
| 16 | `GET` | `/api/v1/roles/{role}/profile` | Role Profile | 200 |
| 17 | `GET` | `/api/v1/model/info` | Model Info | 200 |
| 18 | `GET` | `/api/v1/models/versions` | Model Versions | 200 |
| 19 | `POST` | `/api/v1/models/rollback` | Rollback | 200 |
| 20 | `GET` | `/api/v1/pipeline/dag` | Pipeline Dag | 200 |
| 21 | `GET` | `/api/v1/pipeline/runs` | Pipeline Runs | 200 |
| 22 | `GET` | `/api/v1/pipeline/stages` | Pipeline Stages | 200 |
| 23 | `POST` | `/api/v1/pipeline/trigger` | Pipeline Trigger | 202 |
| 24 | `GET` | `/api/v1/pipeline/runner` | Pipeline Runner | 200 |
| 25 | `POST` | `/api/v1/alerts` | Alerts | 200 |
| 26 | `GET` | `/api/v1/monitoring/drift` | Drift | 200 |

## 4. Endpoint details

### 4.1 `GET /api/v1/health`

Liveness probe: the process is up.

**Response 200:** [HealthResponse](#healthresponse)

### 4.2 `GET /api/v1/ready`

Readiness: bundle loaded and model server reachable.

**Response 200:** [ReadyResponse](#readyresponse)

### 4.3 `GET /api/v1/players`

Search players by name or team (accent-insensitive), optionally filtered.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `query` | query | string | no | max length 100, default `` | Part of a name or team |
| `limit` | query | integer | no | ≥ 1, ≤ 100, default `20` |  |
| `domain` | query | string \| null | no | max length 40 | Data domain filter |
| `competition` | query | string \| null | no | max length 100 | Competition filter |
| `season` | query | string \| null | no | max length 20 | Season filter |

**Response 200:** [PlayerSearchResponse](#playersearchresponse)

**Errors:** `422` input failed validation (details list each field)

### 4.4 `GET /api/v1/players/{player_key}`

Player profile with feature percentiles.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `player_key` | path | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | player_id-competition_id-season_id |

**Response 200:** [PlayerProfile](#playerprofile)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.5 `GET /api/v1/players/{player_key}/predict`

Predict the role of an existing player and compare with the actual role.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `player_key` | path | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | player_id-competition_id-season_id |

**Response 200:** [PredictionResponse](#predictionresponse)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `502` model server, registry or runner returned an error; `503` model server, model bundle or runner not available

### 4.6 `GET /api/v1/players/{player_key}/similar`

Most similar players by statistical profile (candidates optionally filtered).

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `player_key` | path | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | player_id-competition_id-season_id |
| `k` | query | integer | no | ≥ 1, ≤ 50, default `10` |  |
| `same_role` | query | boolean | no | default `False` |  |
| `domain` | query | string \| null | no | max length 40 | Data domain filter |
| `competition` | query | string \| null | no | max length 100 | Competition filter |
| `season` | query | string \| null | no | max length 20 | Season filter |

**Response 200:** [SimilarPlayersResponse](#similarplayersresponse)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.7 `GET /api/v1/players/{player_key}/heatmap`

Where on the pitch the player touches the ball (share per zone).

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `player_key` | path | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | player_id-competition_id-season_id |

**Response 200:** [HeatmapResponse](#heatmapresponse)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.8 `GET /api/v1/players/{player_key}/timeline`

All seasons of the same player with role probabilities, oldest first.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `player_key` | path | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | player_id-competition_id-season_id |

**Response 200:** [TimelineResponse](#timelineresponse)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.9 `GET /api/v1/compare`

Two players side by side: profiles, role probabilities and biggest differences.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `a` | query | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | First player key |
| `b` | query | string | yes | min length 3, max length 64, pattern `^[0-9]+-[0-9]+-[0-9]+$` | Second player key |

**Response 200:** [CompareResponse](#compareresponse)

**Errors:** `400` request is valid but cannot be carried out (see message); `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.10 `GET /api/v1/filters`

Domains, competitions and seasons available for filtering.

**Response 200:** [FilterOptions](#filteroptions)

**Errors:** `503` model server, model bundle or runner not available

### 4.11 `GET /api/v1/insights/misfits`

Players whose statistics point to a different role than the one they were listed in.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `competition` | query | string \| null | no | max length 100 |  |
| `min_confidence` | query | number | no | ≥ 0.0, ≤ 1.0, default `0.6` |  |
| `limit` | query | integer | no | ≥ 1, ≤ 200, default `50` |  |

**Response 200:** [MisfitsResponse](#misfitsresponse)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.12 `GET /api/v1/models/{version}/card`

Model card of a registered version: data, metrics per domain, limitations and bias.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `version` | path | integer | yes | ≥ 1 |  |

**Response 200:** [ModelCard](#modelcard)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `502` model server, registry or runner returned an error

### 4.13 `POST /api/v1/predict`

Predict the role from manually entered statistics.

**Request body:** [PredictRequest](#predictrequest)

**Response 200:** [PredictionResponse](#predictionresponse)

**Errors:** `422` input failed validation (details list each field); `502` model server, registry or runner returned an error; `503` model server, model bundle or runner not available

### 4.14 `GET /api/v1/features`

Model features with labels, allowed ranges and defaults (average player).

**Response 200:** array of [FeatureInfo](#featureinfo)

**Errors:** `503` model server, model bundle or runner not available

### 4.15 `GET /api/v1/roles`

All roles the model can predict.

**Response 200:** array of [RoleInfo](#roleinfo)

**Errors:** `503` model server, model bundle or runner not available

### 4.16 `GET /api/v1/roles/{role}/profile`

Typical stat sheet of a role (median and inter-quartile range).

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `role` | path | string | yes | min length 1, max length 4 |  |

**Response 200:** [RoleProfile](#roleprofile)

**Errors:** `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `503` model server, model bundle or runner not available

### 4.17 `GET /api/v1/model/info`

The model version currently served by this backend.

**Response 200:** [ModelInfo](#modelinfo)

**Errors:** `503` model server, model bundle or runner not available

### 4.18 `GET /api/v1/models/versions`

All registered model versions with aliases and tags.

**Response 200:** array of [ModelVersionInfo](#modelversioninfo)

**Errors:** `502` model server, registry or runner returned an error

### 4.19 `POST /api/v1/models/rollback`

Serve an earlier model version (default: the ``previous`` alias).

**Request body:** [RollbackRequest](#rollbackrequest)

**Response 200:** [RollbackResponse](#rollbackresponse)

**Errors:** `400` request is valid but cannot be carried out (see message); `404` player, role, model version or bundle feature not found; `422` input failed validation (details list each field); `502` model server, registry or runner returned an error

### 4.20 `GET /api/v1/pipeline/dag`

DVC pipeline graph with the latest status of each stage.

**Response 200:** [PipelineDag](#pipelinedag)

### 4.21 `GET /api/v1/pipeline/runs`

Recent stage executions, newest first.

| Parameter | In | Type | Required | Constraints | Description |
|---|---|---|---|---|---|
| `limit` | query | integer | no | ≥ 1, ≤ 500, default `50` |  |
| `status` | query | `success` \| `failed` \| null | no |  |  |

**Response 200:** [PipelineRunsResponse](#pipelinerunsresponse)

**Errors:** `422` input failed validation (details list each field); `502` model server, registry or runner returned an error

### 4.22 `GET /api/v1/pipeline/stages`

Per-stage success/failure counts, durations and last error.

**Response 200:** array of [StageSummary](#stagesummary)

**Errors:** `502` model server, registry or runner returned an error

### 4.23 `POST /api/v1/pipeline/trigger`

Start a pipeline run (or a forced retraining) through the pipeline runner.

**Request body:** [TriggerRequest](#triggerrequest)

**Response 202:** [TriggerResponse](#triggerresponse)

**Errors:** `422` input failed validation (details list each field); `502` model server, registry or runner returned an error; `503` model server, model bundle or runner not available

### 4.24 `GET /api/v1/pipeline/runner`

State of the pipeline runner: current run, recent runs and retraining cool-down.

**Response 200:** [RunnerStatus](#runnerstatus)

**Errors:** `503` model server, model bundle or runner not available

### 4.25 `POST /api/v1/alerts`

Alertmanager webhook. Firing alerts labelled ``action=retrain`` start a retraining run.

**Request body:** [AlertmanagerWebhook](#alertmanagerwebhook)

**Response 200:** [AlertAck](#alertack)

**Errors:** `422` input failed validation (details list each field)

### 4.26 `GET /api/v1/monitoring/drift`

PSI of recent prediction inputs against the training distribution.

**Response 200:** [DriftReport](#driftreport)

## 5. Data models

Generated from the Pydantic models in `backend/app/schemas.py`.

### AlertAck

Acknowledgement returned to Alertmanager.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `received` | integer | yes |  |  |
| `retrain_triggered` | boolean | yes |  |  |
| `message` | string | yes |  |  |

### AlertmanagerAlert

One alert in an Alertmanager webhook payload.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `status` | string | yes |  |  |
| `labels` | map of string | no |  |  |
| `annotations` | map of string | no |  |  |

### AlertmanagerWebhook

Alertmanager webhook payload (version 4).

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `status` | string | yes |  |  |
| `alerts` | array of [AlertmanagerAlert](#alertmanageralert) | yes |  |  |

### CompareResponse

Two player profiles side by side.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `a` | [PlayerProfile](#playerprofile) | yes |  |  |
| `b` | [PlayerProfile](#playerprofile) | yes |  |  |
| `probabilities_a` | array of [RoleProbability](#roleprobability) | yes |  |  |
| `probabilities_b` | array of [RoleProbability](#roleprobability) | yes |  |  |
| `differences` | array of [StatDifference](#statdifference) | yes |  |  |
| `similarity` | number | yes | ≥ 0.0, ≤ 100.0 |  |

### DagEdge

Data dependency between two stages.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `source` | string | yes |  |  |
| `target` | string | yes |  |  |

### DagNode

Pipeline stage node.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `id` | string | yes |  |  |
| `status` | string \| null | yes |  |  |

### DriftReport

Population stability index of recent inputs vs. training data.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `window_size` | integer | yes |  |  |
| `min_samples` | integer | yes |  |  |
| `threshold` | number | yes |  |  |
| `ready` | boolean | yes |  |  |
| `max_psi` | number \| null | yes |  |  |
| `drifted_features` | array of string | yes |  |  |
| `psi` | map of number | yes |  |  |

### FeatureContribution

How one feature influenced the predicted role.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `feature` | string | yes |  |  |
| `label` | string | yes |  |  |
| `group` | string | yes |  |  |
| `value` | number | yes |  |  |
| `contribution` | number | yes |  |  |
| `direction` | `supports` \| `opposes` | yes |  |  |
| `role_median` | number \| null | yes |  |  |
| `description` | string | yes |  |  |

### FeatureInfo

Description, allowed range and default value of one model feature (for input forms).

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `feature` | string | yes |  |  |
| `label` | string | yes |  |  |
| `group` | string | yes |  |  |
| `description` | string | yes |  |  |
| `min` | number | yes |  |  |
| `max` | number | yes |  |  |
| `default` | number | yes |  |  |
| `typical_low` | number | yes |  |  |
| `typical_high` | number | yes |  |  |

### FeatureValue

A feature value with its percentile among all players and among same-role players.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `feature` | string | yes |  |  |
| `label` | string | yes |  |  |
| `group` | string | yes |  |  |
| `value` | number | yes |  |  |
| `percentile_all` | number | yes | ≥ 0.0, ≤ 100.0 |  |
| `percentile_role` | number | yes | ≥ 0.0, ≤ 100.0 |  |
| `role_median` | number \| null | yes |  |  |
| `description` | string | yes |  |  |

### FilterOptions

Values accepted by the domain, competition and season filters.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `domains` | array of string | yes |  |  |
| `competitions` | array of string | yes |  |  |
| `seasons` | array of string | yes |  |  |

### HealthResponse

Liveness.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `status` | `ok` | yes |  |  |
| `version` | string | yes |  |  |

### HeatmapResponse

Share of a player's touches in each pitch zone (rows = bands from the own goal).

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player` | [PlayerSummary](#playersummary) | yes |  |  |
| `bands` | integer | yes |  |  |
| `lanes` | integer | yes |  |  |
| `band_length_yards` | number | yes |  |  |
| `lane_width_yards` | number | yes |  |  |
| `shares` | array of array of number | yes |  | bands x lanes, values sum to 1 |

### Misfit

A player whose statistics point to a different role than the listed one.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player_key` | string | yes |  |  |
| `player_name` | string | yes |  |  |
| `team_name` | string \| null | yes |  |  |
| `competition_name` | string \| null | yes |  |  |
| `season_name` | string \| null | yes |  |  |
| `minutes` | number | yes |  |  |
| `matches` | integer | yes |  |  |
| `role` | string | yes |  |  |
| `role_label` | string | yes |  |  |
| `predicted_role` | string | yes |  |  |
| `predicted_label` | string | yes |  |  |
| `confidence` | number | yes | ≥ 0.0, ≤ 1.0 |  |

### MisfitsResponse

Out-of-position insights.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `competition` | string \| null | yes |  |  |
| `min_confidence` | number | yes |  |  |
| `count` | integer | yes |  |  |
| `results` | array of [Misfit](#misfit) | yes |  |  |

### ModelCard

Model card of one registered version (data, metrics, limitations, bias).

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `version` | string | yes |  |  |
| `created_at` | string \| null | no |  |  |
| `model` | map of any | yes |  |  |
| `data` | map of any | yes |  |  |
| `metrics` | map of any | yes |  |  |
| `registry` | map of any | no |  |  |
| `intended_use` | string | no | default `` |  |
| `limitations` | array of string | no |  |  |
| `biases` | array of string | no |  |  |

### ModelInfo

The model currently served.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `model_name` | string | yes |  |  |
| `alias` | string | yes |  |  |
| `version` | string \| null | yes |  |  |
| `run_id` | string \| null | yes |  |  |
| `family` | string \| null | yes |  |  |
| `git_commit` | string \| null | yes |  |  |
| `metrics` | map of number | yes |  |  |
| `loaded_at` | string \| null | yes |  |  |
| `bundle_source` | string \| null | yes |  |  |

### ModelVersionInfo

One registered model version.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `version` | string | yes |  |  |
| `aliases` | array of string | yes |  |  |
| `status` | string | yes |  |  |
| `created_at` | string \| null | yes |  |  |
| `run_id` | string \| null | yes |  |  |
| `tags` | map of string | yes |  |  |

### PipelineDag

The DVC pipeline graph with the latest status per stage.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `nodes` | array of [DagNode](#dagnode) | yes |  |  |
| `edges` | array of [DagEdge](#dagedge) | yes |  |  |

### PipelineRun

One recorded pipeline stage execution.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `run_id` | string | yes |  |  |
| `stage` | string | yes |  |  |
| `status` | string | yes |  |  |
| `pipeline_run_id` | string \| null | yes |  |  |
| `started_at` | string \| null | yes |  |  |
| `finished_at` | string \| null | yes |  |  |
| `duration_s` | number \| null | yes |  |  |
| `git_commit` | string \| null | yes |  |  |
| `host_os` | string \| null | yes |  |  |
| `metrics` | map of number | yes |  |  |
| `error` | string \| null | yes |  |  |

### PipelineRunsResponse

List of pipeline stage executions, newest first.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `count` | integer | yes |  |  |
| `runs` | array of [PipelineRun](#pipelinerun) | yes |  |  |

### PlayerProfile

Full profile of a player-season.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player` | [PlayerSummary](#playersummary) | yes |  |  |
| `primary_position` | string \| null | yes |  |  |
| `role_share` | number | yes |  |  |
| `role_minutes` | map of number | yes |  |  |
| `features` | array of [FeatureValue](#featurevalue) | yes |  |  |

### PlayerSearchResponse

Result of a player search.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `query` | string | yes |  |  |
| `count` | integer | yes |  |  |
| `results` | array of [PlayerSummary](#playersummary) | yes |  |  |

### PlayerStats

All model features of one player. Per-90 rates, ratios 0-1, pitch units.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `goals_p90` | number | yes | ≥ 0.0, ≤ 5.0 | goals_p90 (allowed 0-5) |
| `npxg_p90` | number | yes | ≥ 0.0, ≤ 5.0 | npxg_p90 (allowed 0-5) |
| `shots_p90` | number | yes | ≥ 0.0, ≤ 20.0 | shots_p90 (allowed 0-20) |
| `shots_on_target_p90` | number | yes | ≥ 0.0, ≤ 10.0 | shots_on_target_p90 (allowed 0-10) |
| `touches_in_box_p90` | number | yes | ≥ 0.0, ≤ 40.0 | touches_in_box_p90 (allowed 0-40) |
| `key_passes_p90` | number | yes | ≥ 0.0, ≤ 15.0 | key_passes_p90 (allowed 0-15) |
| `assists_p90` | number | yes | ≥ 0.0, ≤ 5.0 | assists_p90 (allowed 0-5) |
| `passes_att_p90` | number | yes | ≥ 0.0, ≤ 200.0 | passes_att_p90 (allowed 0-200) |
| `pass_completion` | number | yes | ≥ 0.0, ≤ 1.0 | pass_completion (allowed 0-1) |
| `progressive_passes_p90` | number | yes | ≥ 0.0, ≤ 50.0 | progressive_passes_p90 (allowed 0-50) |
| `long_passes_p90` | number | yes | ≥ 0.0, ≤ 60.0 | long_passes_p90 (allowed 0-60) |
| `crosses_p90` | number | yes | ≥ 0.0, ≤ 30.0 | crosses_p90 (allowed 0-30) |
| `through_balls_p90` | number | yes | ≥ 0.0, ≤ 10.0 | through_balls_p90 (allowed 0-10) |
| `passes_into_box_p90` | number | yes | ≥ 0.0, ≤ 20.0 | passes_into_box_p90 (allowed 0-20) |
| `receipts_p90` | number | yes | ≥ 0.0, ≤ 200.0 | receipts_p90 (allowed 0-200) |
| `carries_p90` | number | yes | ≥ 0.0, ≤ 150.0 | carries_p90 (allowed 0-150) |
| `progressive_carries_p90` | number | yes | ≥ 0.0, ≤ 40.0 | progressive_carries_p90 (allowed 0-40) |
| `dribbles_att_p90` | number | yes | ≥ 0.0, ≤ 30.0 | dribbles_att_p90 (allowed 0-30) |
| `dribble_success` | number | yes | ≥ 0.0, ≤ 1.0 | dribble_success (allowed 0-1) |
| `ball_losses_p90` | number | yes | ≥ 0.0, ≤ 30.0 | ball_losses_p90 (allowed 0-30) |
| `tackles_p90` | number | yes | ≥ 0.0, ≤ 20.0 | tackles_p90 (allowed 0-20) |
| `interceptions_p90` | number | yes | ≥ 0.0, ≤ 20.0 | interceptions_p90 (allowed 0-20) |
| `clearances_p90` | number | yes | ≥ 0.0, ≤ 40.0 | clearances_p90 (allowed 0-40) |
| `blocks_p90` | number | yes | ≥ 0.0, ≤ 20.0 | blocks_p90 (allowed 0-20) |
| `pressures_p90` | number | yes | ≥ 0.0, ≤ 80.0 | pressures_p90 (allowed 0-80) |
| `ball_recoveries_p90` | number | yes | ≥ 0.0, ≤ 40.0 | ball_recoveries_p90 (allowed 0-40) |
| `aerials_won_p90` | number | yes | ≥ 0.0, ≤ 30.0 | aerials_won_p90 (allowed 0-30) |
| `fouls_committed_p90` | number | yes | ≥ 0.0, ≤ 10.0 | fouls_committed_p90 (allowed 0-10) |
| `avg_x` | number | yes | ≥ 0.0, ≤ 120.0 | avg_x (allowed 0-120) |
| `avg_width` | number | yes | ≥ 0.0, ≤ 40.0 | avg_width (allowed 0-40) |
| `std_x` | number | yes | ≥ 0.0, ≤ 60.0 | std_x (allowed 0-60) |
| `std_y` | number | yes | ≥ 0.0, ≤ 40.0 | std_y (allowed 0-40) |
| `final_third_entries_p90` | number | yes | ≥ 0.0, ≤ 60.0 | final_third_entries_p90 (allowed 0-60) |
| `box_entries_p90` | number | yes | ≥ 0.0, ≤ 40.0 | box_entries_p90 (allowed 0-40) |
| `xt_added_p90` | number | yes | ≥ -2.0, ≤ 3.0 | xt_added_p90 (allowed -2-3) |
| `pass_share` | number | yes | ≥ 0.0, ≤ 1.0 | pass_share (allowed 0-1) |
| `receive_share` | number | yes | ≥ 0.0, ≤ 1.0 | receive_share (allowed 0-1) |
| `betweenness` | number | yes | ≥ 0.0, ≤ 1.0 | betweenness (allowed 0-1) |
| `zone_entropy` | number | yes | ≥ 0.0, ≤ 1.0 | zone_entropy (allowed 0-1) |
| `def_third_share` | number | yes | ≥ 0.0, ≤ 1.0 | def_third_share (allowed 0-1) |
| `att_third_share` | number | yes | ≥ 0.0, ≤ 1.0 | att_third_share (allowed 0-1) |
| `central_share` | number | yes | ≥ 0.0, ≤ 1.0 | central_share (allowed 0-1) |
| `counterpressures_p90` | number | yes | ≥ 0.0, ≤ 40.0 | counterpressures_p90 (allowed 0-40) |
| `high_regains_p90` | number | yes | ≥ 0.0, ≤ 30.0 | high_regains_p90 (allowed 0-30) |
| `xa_p90` | number | yes | ≥ 0.0, ≤ 3.0 | xa_p90 (allowed 0-3) |
| `avg_shot_distance` | number | yes | ≥ 0.0, ≤ 130.0 | avg_shot_distance (allowed 0-130) |

### PlayerSummary

Identity and headline facts of one player-season.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player_key` | string | yes |  |  |
| `player_name` | string | yes |  |  |
| `team_name` | string \| null | yes |  |  |
| `competition_name` | string \| null | yes |  |  |
| `season_name` | string \| null | yes |  |  |
| `minutes` | number | yes |  |  |
| `matches` | integer | yes |  |  |
| `role` | string | yes |  |  |
| `role_label` | string | yes |  |  |

### PredictRequest

Manual prediction request.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `stats` | [PlayerStats](#playerstats) | yes |  |  |
| `player_name` | string \| null | no | max length 100 | Optional display name |

### PredictionResponse

Role prediction with confidence, alternatives and explanation.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `predicted_role` | string | yes |  |  |
| `role_label` | string | yes |  |  |
| `role_description` | string | yes |  |  |
| `confidence` | number | yes | ≥ 0.0, ≤ 1.0 |  |
| `alternatives` | array of [RoleProbability](#roleprobability) | yes |  |  |
| `probabilities` | array of [RoleProbability](#roleprobability) | yes |  |  |
| `explanation` | array of [FeatureContribution](#featurecontribution) | yes |  |  |
| `explanation_method` | string | yes |  |  |
| `model_version` | string \| null | yes |  |  |
| `player_key` | string \| null | no |  |  |
| `player_name` | string \| null | no |  |  |
| `actual_role` | string \| null | no |  |  |

### ReadyResponse

Readiness with per-dependency checks.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `ready` | boolean | yes |  |  |
| `checks` | map of boolean | yes |  |  |
| `detail` | map of any | yes |  |  |

### RoleInfo

A tactical role.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `role` | string | yes |  |  |
| `label` | string | yes |  |  |
| `description` | string | yes |  |  |
| `count` | integer | yes |  |  |

### RoleProbability

Probability of one role.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `role` | string | yes |  |  |
| `label` | string | yes |  |  |
| `probability` | number | yes | ≥ 0.0, ≤ 1.0 |  |

### RoleProfile

Typical stat sheet of a role.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `role` | string | yes |  |  |
| `label` | string | yes |  |  |
| `description` | string | yes |  |  |
| `count` | integer | yes |  |  |
| `features` | array of [RoleProfileFeature](#roleprofilefeature) | yes |  |  |

### RoleProfileFeature

Typical value range of one feature for a role.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `feature` | string | yes |  |  |
| `label` | string | yes |  |  |
| `group` | string | yes |  |  |
| `median` | number | yes |  |  |
| `p25` | number | yes |  |  |
| `p75` | number | yes |  |  |
| `description` | string | yes |  |  |

### RollbackRequest

Rollback target; ``None`` means the version holding the ``previous`` alias.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `version` | integer \| null | no | ≥ 1.0 |  |

### RollbackResponse

Result of a rollback.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `previous_champion` | string \| null | yes |  |  |
| `new_champion` | string | yes |  |  |
| `message` | string | yes |  |  |

### RunnerRun

One pipeline execution started by the pipeline runner.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `pipeline_run_id` | string | yes |  |  |
| `reason` | string | yes |  |  |
| `source` | string | yes |  |  |
| `retrain` | boolean | yes |  |  |
| `status` | string | yes |  |  |
| `started_at` | string \| null | no |  |  |
| `finished_at` | string \| null | no |  |  |
| `duration_s` | number \| null | no |  |  |
| `exit_code` | integer \| null | no |  |  |

### RunnerStatus

State of the pipeline runner (automatic and manual pipeline runs).

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `available` | boolean | yes |  |  |
| `message` | string \| null | no |  |  |
| `running` | boolean | no | default `False` |  |
| `cooldown_remaining_s` | number | no | default `0.0` |  |
| `current` | [RunnerRun](#runnerrun) \| null | no |  |  |
| `history` | array of [RunnerRun](#runnerrun) | no |  |  |

### SimilarPlayer

A player similar to the reference player.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player_key` | string | yes |  |  |
| `player_name` | string | yes |  |  |
| `team_name` | string \| null | yes |  |  |
| `competition_name` | string \| null | yes |  |  |
| `season_name` | string \| null | yes |  |  |
| `minutes` | number | yes |  |  |
| `matches` | integer | yes |  |  |
| `role` | string | yes |  |  |
| `role_label` | string | yes |  |  |
| `similarity` | number | yes | ≥ 0.0, ≤ 100.0 |  |

### SimilarPlayersResponse

Most similar players to ``player_key``.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player_key` | string | yes |  |  |
| `same_role` | boolean | yes |  |  |
| `results` | array of [SimilarPlayer](#similarplayer) | yes |  |  |

### StageSummary

Aggregated history of one stage.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `stage` | string | yes |  |  |
| `last_status` | string \| null | yes |  |  |
| `last_run_at` | string \| null | yes |  |  |
| `last_duration_s` | number \| null | yes |  |  |
| `successes` | integer | yes |  |  |
| `failures` | integer | yes |  |  |
| `last_error` | string \| null | yes |  |  |
| `metrics` | map of number | yes |  |  |

### StatDifference

A statistic on which two players differ, in standard deviations.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `feature` | string | yes |  |  |
| `label` | string | yes |  |  |
| `group` | string | yes |  |  |
| `value_a` | number | yes |  |  |
| `value_b` | number | yes |  |  |
| `difference_sd` | number | yes |  |  |

### TimelinePoint

One season of a player with the model's out-of-fold role probabilities.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player_key` | string | yes |  |  |
| `player_name` | string | yes |  |  |
| `team_name` | string \| null | yes |  |  |
| `competition_name` | string \| null | yes |  |  |
| `season_name` | string \| null | yes |  |  |
| `minutes` | number | yes |  |  |
| `matches` | integer | yes |  |  |
| `role` | string | yes |  |  |
| `role_label` | string | yes |  |  |
| `predicted_role` | string \| null | yes |  |  |
| `probabilities` | array of [RoleProbability](#roleprobability) | yes |  |  |

### TimelineResponse

All seasons of one player in chronological order.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `player_id` | integer | yes |  |  |
| `player_name` | string | yes |  |  |
| `seasons` | array of [TimelinePoint](#timelinepoint) | yes |  |  |

### TriggerRequest

Manual pipeline trigger.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `reason` | string | no | min length 1, max length 200, default `manual` |  |
| `retrain` | boolean | no | default `False` | Force training, evaluation and registration on the current data even if nothing changed |

### TriggerResponse

Result of a trigger request.

| Field | Type | Required | Constraints | Description |
|---|---|---|---|---|
| `accepted` | boolean | yes |  |  |
| `message` | string | yes |  |  |
| `pipeline_run_id` | string \| null | no |  |  |

## 6. Internal services

These services are not published on the host; only the backend (and Prometheus) call them.

### 6.1 Model server — MLflow scoring server

| Item | Value |
|---|---|
| Address | `http://model-server:5001` (supervisor metrics on `:9102/metrics`) |
| Model | registry alias `models:/footballiq-role-classifier@champion` (custom pyfunc) |
| Health | `GET /ping` → `200` when the scoring process is ready |

`POST /invocations` (called by `backend/app/services/model_client.py`):

```json
{"dataframe_split": {"columns": ["goals_p90", "npxg_p90", "..."], "data": [[0.42, 0.31, "..."]]}}
```

Every model feature listed by `GET /api/v1/features` must be present, as floating-point numbers
(MLflow schema enforcement rejects integers). The response has one object per input row:

| Field | Type | Meaning |
|---|---|---|
| `predicted_role` | string | Role code with the highest probability (CB, FB, DM, CM, AM, W, CF) |
| `confidence` | number 0–1 | Probability of `predicted_role` |
| `explanation_method` | string | `linear` (coefficient × standardised value) or `shap` (tree models) |
| `prob__<ROLE>` | number 0–1 | Probability of each role |
| `contrib__<feature>` | number | Contribution of each feature towards `predicted_role` |

```json
{"predictions": [{"predicted_role": "DM", "confidence": 0.87, "explanation_method": "linear",
                  "prob__CB": 0.0, "prob__DM": 0.87, "...": "...", "contrib__tackles_p90": 0.31}]}
```

When the `champion` alias moves, the supervisor restarts the scoring process; requests during the
switch (about 5 s) fail and the backend answers `503`.

### 6.2 Pipeline runner

| Method | Path | Body | Responses |
|---|---|---|---|
| `GET` | `/health` | — | `200 {"status": "ok"}` |
| `GET` | `/status` | — | `200` current run (if any), last runs, cool-down state |
| `POST` | `/trigger` | `{"reason": str (1–200), "pipeline_run_id": str \| null, "retrain": bool, "source": "manual" \| "alert"}` | `202 {"accepted": true, "pipeline_run_id": ...}`; `409` a run is in progress; `429` alert-triggered run inside the cool-down (`Retry-After` header) |

`retrain: true` runs `dvc repro --force --downstream train` (train → evaluate → register on the
current data); otherwise `dvc repro`. One run executes at a time and each run writes
`logs/runner/<run_id>.log`.

### 6.3 Alertmanager webhook

Alertmanager posts its standard webhook payload (`version`, `status`, `alerts[]` with `labels`,
`annotations`, `startsAt`) to `POST /api/v1/alerts` (section 4.25). A firing `FeatureDriftHigh`
alert makes the backend call the runner with `retrain: true` and `source: "alert"`.

### 6.4 Metrics endpoints

| Service | Endpoint | Main metrics |
|---|---|---|
| backend | `backend:8000/metrics` | `footballiq_http_requests_total`, `footballiq_http_request_duration_seconds`, `footballiq_http_requests_in_progress`, `footballiq_exceptions_total`, `footballiq_model_inference_seconds`, `footballiq_predictions_total`, `footballiq_prediction_confidence`, `footballiq_known_player_predictions_total` (live accuracy), `footballiq_feature_psi`, `footballiq_drift_max_psi`, `footballiq_drift_window_size`, `footballiq_model_version_info`, `footballiq_model_test_metric`, `footballiq_bundle_loaded`, `footballiq_alerts_received_total`, `footballiq_retrain_triggers_total` |
| frontend | `frontend:9101/metrics` | page views, backend call latency and errors |
| model server | `model-server:9102/metrics` | served version, `/ping` health and latency, restarts, CPU and memory of the scoring process |
| pipeline runner | `pipeline-runner:8100/metrics` | runs started, last success, run duration |
| pipeline stages | `pushgateway:9091/metrics` | stage duration, status, throughput (pushed by every DVC stage) |
| MLflow | `mlflow:5000/metrics` | tracking server requests |
