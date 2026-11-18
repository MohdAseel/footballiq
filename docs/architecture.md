# FootballIQ — Architecture

This document shows how FootballIQ is assembled and explains every block. Design choices and
their rationale are in [hld.md](hld.md); endpoint contracts are in [lld.md](lld.md).

## 1. Overview diagram

![FootballIQ architecture](images/architecture.png)

The same diagram as Mermaid source (rendered by GitHub):

```mermaid
flowchart LR
    user([User browser])

    subgraph app["Application (always on)"]
        ui["Streamlit UI<br/>frontend :8501<br/>metrics :9101"]
        be["FastAPI backend<br/>backend :8000"]
        ms["Model server<br/>mlflow models serve :5001<br/>supervisor metrics :9102"]
    end

    subgraph ml["ML lifecycle"]
        mlf["MLflow tracking + registry<br/>mlflow :5000"]
        run["Pipeline runner<br/>pipeline-runner :8100"]
        dvc["DVC pipeline<br/>Ray · scikit-learn · SHAP<br/>pipeline image, on demand"]
        store[("DVC remote<br/>FIQ_STORE/dvc-remote")]
        sb[("StatsBomb Open Data")]
    end

    subgraph mon["Monitoring"]
        prom["Prometheus :9090<br/>(host 19090)"]
        pg["Pushgateway :9091<br/>(host 19091)"]
        am["Alertmanager :9093<br/>(host 19093)"]
        gf["Grafana :3000"]
    end

    user -->|HTTP| ui
    ui -->|REST, API_BASE_URL| be
    be -->|POST /invocations| ms
    be -->|registry + serving bundle| mlf
    ms -->|load models:/…@champion| mlf
    be -->|POST /trigger| run
    run -->|dvc repro| dvc
    dvc -->|fetch| sb
    dvc -->|runs, artefacts, register| mlf
    dvc <-->|dvc push / pull| store
    dvc -->|stage metrics| pg
    prom -.->|scrape| ui & be & ms & mlf & run & pg & am & gf
    prom -->|firing alerts| am
    am -->|webhook POST /api/v1/alerts| be
    gf -->|PromQL| prom
    ui -.->|embedded dashboards| gf
```

Every box is a separate container defined in `docker-compose.yml`. `docker compose up -d` starts
the nine long-running services; the `pipeline` service belongs to the `tools` profile and runs on
demand (`docker compose run --rm pipeline …`) or is executed by the pipeline runner.

## 2. Blocks

### 2.1 Streamlit UI (`frontend/`)
- **Role:** the only part a user sees. Pages: Role Finder (home), Player Profile, Similar
  Players, Compare Players, Out of Position, Role Explorer, Pipeline Console, Help.
- **Interfaces:** calls the backend REST API only (`frontend/ui/api_client.py`). The base URL is
  the `API_BASE_URL` environment variable, so the UI never imports backend or model code. Fonts
  are bundled in `frontend/ui/static/fonts`, so the UI makes no external requests.
- **Monitoring:** page views, backend call latency and errors on `:9101/metrics`.
- **Image:** `footballiq-frontend`.

### 2.2 FastAPI backend (`backend/`)
- **Role:** the API the UI needs: player search and profiles, prediction and explanation, similar
  players, comparison, heat maps, role timelines, out-of-position insights, role profiles, model
  information, model cards, registry versions and rollback, pipeline status and trigger, drift
  report and the Alertmanager webhook (26 operations, see [lld.md](lld.md)).
- **Interfaces:** REST under `/api/v1`; calls the model server over HTTP; reads the MLflow
  registry; downloads the `serving_bundle/` artefact of the champion run (player table, role
  profiles, zone grids, out-of-fold probabilities, drift reference bins, similarity scaler) and
  verifies its SHA-256 before use.
- **Monitoring:** request count, latency histogram, errors, inference time, predictions per role,
  confidence, live accuracy on known players, PSI drift per feature, model version.
- **Image:** `footballiq-backend`. One uvicorn worker on purpose: the drift window and the
  metrics are in-process state.

### 2.3 Model server (`pipelines/serve/watch_and_serve.py`)
- **Role:** MLflow model serving of the custom pyfunc registered under the `champion` alias. The
  pyfunc returns role probabilities and per-feature contributions in one call.
- **Behaviour:** a supervisor polls the alias; when it moves (new model or rollback) it stops the
  old scoring process and starts `mlflow models serve` for the new version.
- **Monitoring:** served version, `/ping` health and latency, restarts, CPU and memory of the
  scoring process tree on `:9102/metrics`.
- **Image:** `footballiq-ml`.

### 2.4 MLflow tracking and registry (`infra/mlflow/`)
- **Role:** experiment tracking (every training configuration and every pipeline stage is a run)
  and the model registry (numbered versions with `champion` and `previous` aliases).
- **Storage:** SQLite backend and artefact store under `${FIQ_STORE}/mlflow`.
- **Monitoring:** `/metrics` through `--expose-prometheus`.
- **Image:** `footballiq-mlflow`.

### 2.5 DVC pipeline (`pipelines/`, `dvc.yaml`)
- **Role:** the complete ML lifecycle as a DAG, which is also the continuous-integration
  pipeline: `fetch → validate_raw → preprocess (Ray) → features → eda → split → train → evaluate
  → register`, with `lint_test` (ruff + unit tests) gating `register`.
- **Tracking:** every stage runs inside `stage_run()`, which logs duration, status, throughput and
  errors to MLflow (experiment `footballiq-pipeline`) and pushes metrics to the Pushgateway.
- **Resources:** Ray workers (`RAY_NUM_CPUS`) and scikit-learn threads (`FIQ_N_JOBS`) are
  configurable; both default to 4.
- **Data:** inputs and outputs are versioned by DVC and stored in the DVC remote.
- **Image:** `footballiq-ml` (also used by `MLproject` and the test suite).

### 2.6 Pipeline runner (`pipelines/runner/app.py`)
- **Role:** a small FastAPI service that runs the pipeline on request: a manual trigger from the
  Pipeline Console or automatic retraining after a drift alert.
- **Rules:** one run at a time (HTTP 409 when busy), 30-minute cool-down for alert-triggered runs
  (HTTP 429), one log file per run.
- **Image:** `footballiq-ml`.

### 2.7 DVC remote
- **Role:** stores raw match files, processed tables and trained models outside Git.
- **Location:** a local folder, `${FIQ_STORE}/dvc-remote`, mounted into containers as
  `/dvc-remote`. No cloud service is used.

### 2.8 Prometheus, Pushgateway, Alertmanager, Grafana (`monitoring/`)
- **Prometheus** scrapes nine targets and evaluates the rules in
  `monitoring/prometheus/alerts.yml`: TargetDown, HighErrorRate, HighLatencyP95 (p95 above 1 s),
  ModelServerUnhealthy, ModelNotLoaded, FeatureDriftHigh (PSI above 0.2), LowLiveAccuracy,
  PipelineStageFailed, PipelineRunFailed.
- **Pushgateway** holds metrics from short-lived pipeline stages so Prometheus can scrape them.
  It saves them to the `pushgateway-data` volume, and the pipeline runner re-pushes the latest
  record of every stage when it starts, so the Pipeline dashboard is never empty after a restart.
- **Alertmanager** forwards alerts to the backend webhook; a drift alert triggers retraining.
- **Grafana** shows three provisioned dashboards (service health, model and drift, pipeline),
  built by `pipelines/tools/grafana_dashboards.py` and committed as JSON. The Pipeline Console
  embeds them.

## 3. Main flows

**Prediction.** UI → `GET /api/v1/players/{key}/predict` or `POST /api/v1/predict` → backend
validates the input and builds the 46-feature vector → model server `/invocations` →
probabilities and contributions → backend adds alternatives, records metrics and the drift
window → UI shows the role card, the formation, the role odds and the explanation.

**Training and deployment.** `dvc repro` → stages run in order → `train` logs every candidate to
MLflow and picks the best by grouped cross-validated macro-F1 → `evaluate` checks the acceptance
criteria and per-domain quality → `lint_test` passes → `register` creates a new version and moves
`champion` only if it passes acceptance and beats the current champion re-scored on test players
it never trained on → the model server reloads → the backend reloads the serving bundle.

**Drift-triggered retraining.** The backend computes PSI per feature every 15 s → Prometheus fires
`FeatureDriftHigh` when PSI stays above 0.2 → Alertmanager → backend `/api/v1/alerts` → runner
`/trigger` with `retrain: true` → new champion only if it passes the gate.

**Rollback.** `python -m pipelines.rollback --to-version N` or the Pipeline Console moves
`champion` to an earlier version; the model server reloads it within seconds. Container images
are tagged, so `IMAGE_TAG` selects an earlier build.

## 4. Deployment view

| Service | Image | Host port | Depends on |
|---|---|---|---|
| frontend | footballiq-frontend | 8501 | backend |
| backend | footballiq-backend | 8000 | model-server, mlflow |
| model-server | footballiq-ml | internal | mlflow |
| mlflow | footballiq-mlflow | 5000 | — |
| pipeline-runner | footballiq-ml | internal | mlflow, pushgateway |
| prometheus | prom/prometheus | 19090 | — |
| pushgateway | prom/pushgateway | 19091 | — |
| alertmanager | prom/alertmanager | 19093 | backend |
| grafana | grafana/grafana | 3000 | prometheus |
| pipeline (on demand) | footballiq-ml | — | mlflow, pushgateway |

All services have health checks, and `depends_on` waits for healthy dependencies. No container
mounts the Docker socket. The four FootballIQ images are published on Docker Hub as
`mohdaseel/footballiq-*` (see the README).
