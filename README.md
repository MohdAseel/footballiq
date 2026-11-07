# FootballIQ — The Ball Knowledge

FootballIQ identifies a football player's tactical role (centre-back, full-back, defensive
midfielder, central midfielder, attacking midfielder, winger, centre-forward) from match
statistics. A web dashboard lets a user pick a player or enter stats and shows the most likely
role, a confidence score, alternative roles, an explanation, a visual profile, similar players
and the typical stat sheet of each role.

The system follows an AIOps lifecycle: Git + DVC versioning, a Ray data pipeline, MLflow
experiment tracking and model registry, MLflow model serving, FastAPI, Docker Compose,
Prometheus, Alertmanager and Grafana monitoring, drift detection with automatic retraining and
registry-based rollback.

> Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under the
> StatsBomb public data licence with attribution.

## Requirements

- Git, Git LFS, Docker with Docker Compose v2.
- Nothing else on the host: Python, DVC, Ray and MLflow run inside containers.

## Setup

1. Clone the repository and copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Edit `.env`:
   - `FIQ_STORE`: folder holding the DVC remote and MLflow state, without spaces
     (Windows example `C:/footballiq-store`, Linux example `/mnt/win/footballiq-store`).
   - `HOST_OS`: `windows` or `linux`.
   - Linux only: `FIQ_UID` / `FIQ_GID` = output of `id -u` / `id -g`.
   - `GRAFANA_ADMIN_PASSWORD`: choose a password (dashboards are also readable without login).
   - Windows: keep the monitoring host ports outside 9080-9179, a range Hyper-V often reserves
     (check with `netsh interface ipv4 show excludedportrange protocol=tcp`).
3. Create `${FIQ_STORE}/dvc-remote` and `${FIQ_STORE}/mlflow`.
4. Build the images and fetch the versioned data and models:
   ```bash
   docker compose --profile tools build
   docker compose run --rm pipeline dvc pull
   ```

## Running the application

```bash
docker compose up -d        # start all services
docker compose ps           # all services should be healthy within about a minute
docker compose down         # stop (data in named volumes and FIQ_STORE is kept)
```

| Service | URL | Purpose |
|---|---|---|
| UI (Streamlit) | <http://localhost:8501> | Role Finder, profiles, similar players, Pipeline Console |
| API (FastAPI) | <http://localhost:8000/docs> | REST API used by the UI (OpenAPI documentation) |
| MLflow | <http://localhost:5000> | Experiments, runs, model registry |
| Grafana | <http://localhost:3000> | Dashboards: service health, model and drift, pipeline |
| Prometheus | <http://localhost:19090> | Metrics, targets and alert rules |
| Alertmanager | <http://localhost:19093> | Active alerts and notifications |
| Pushgateway | <http://localhost:19091> | Metrics pushed by pipeline stages |

Internal services (not published on the host): `model-server` (MLflow scoring server for the
`champion` model, metrics on 9102) and `pipeline-runner` (executes the DVC pipeline on request).

## Running the pipeline (continuous integration with DVC)

All commands run from the repository root and are identical on Windows and Linux.

| Task | Command |
|---|---|
| Run the full pipeline | `docker compose run --rm pipeline python -m pipelines.run` |
| Show the DAG | `docker compose run --rm pipeline dvc dag` |
| Show metrics | `docker compose run --rm pipeline dvc metrics show` |
| Download versioned data/models | `docker compose run --rm pipeline dvc pull` |
| Upload data/models to the remote | `docker compose run --rm pipeline dvc push` |
| Unit tests and lint | `docker compose run --rm --no-deps pipeline sh -c "ruff check . && pytest -q"` |
| Integration and end-to-end tests (stack running) | `docker compose run --rm --no-deps -e STACK_TESTS=1 pipeline pytest tests -q` |
| Load test (p95 latency) | `docker compose run --rm --no-deps pipeline python -m pipelines.tools.load_test --out reports/load_test.json` |

Pipeline stages (`dvc.yaml`):

```
fetch -> validate_raw -> preprocess (Ray) -> features -> eda
                                                     \-> split -> train -> evaluate -> register
lint_test (ruff + unit tests) ----------------------------------------------------^
```

| Stage | Purpose |
|---|---|
| `fetch` | Download competitions, matches, events and lineups (incremental, gzip). |
| `validate_raw` | Completeness and schema checks on the raw files. |
| `preprocess` | Ray tasks parse every match into player-match rows; throughput is recorded. |
| `features` | Player-season per-90 and spatial features, role labels, data-quality checks. |
| `eda` | Exploratory plots and summary statistics. |
| `split` | Stratified train/test split grouped by player (no identity leakage). |
| `train` | Grouped cross-validated model selection, ablation, MLflow logging, model packaging. |
| `evaluate` | Test metrics, confusion matrix, permutation importance, SHAP, acceptance check. |
| `lint_test` | Quality gate: ruff and the unit-test suite; a failure stops the pipeline. |
| `register` | Registers accepted models and moves the `champion` alias when the model is better. |

Training refuses to run on uncommitted source changes (set `ALLOW_DIRTY=1` to override with a
warning); every run is tagged with the git commit and dataset hashes.

## Monitoring, drift and retraining

- Every service exposes Prometheus metrics (requests, latency, errors, inference time,
  predictions, confidence, live accuracy, drift, pipeline stage status, CPU and memory).
  Grafana dashboards are provisioned from `monitoring/grafana/dashboards` and also embedded in
  the UI's Pipeline Console.
- The backend computes the population stability index (PSI) of recent inputs against the
  training data. When the largest PSI stays above 0.2 for a minute, Prometheus fires
  `FeatureDriftHigh`; Alertmanager calls the backend, which asks the pipeline runner to retrain
  (`dvc repro --force --downstream train`). The registry gate promotes the new model only if it
  is at least as good as the current one; the model server then switches automatically.
  Automatic retraining is limited to one run per `RUNNER_COOLDOWN_SECONDS` (default 30 min).
- Drift demonstration:
  ```bash
  docker compose run --rm --no-deps pipeline python -m pipelines.tools.simulate_drift --mode drift
  ```
- Dashboards as code: edit `pipelines/tools/grafana_dashboards.py`, then run
  `docker compose run --rm --no-deps pipeline python -m pipelines.tools.grafana_dashboards`.

## Rollback

- Model: Pipeline Console → Models → Roll back, `POST /api/v1/models/rollback`, or
  ```bash
  docker compose run --rm pipeline python -m pipelines.rollback                 # previous version
  docker compose run --rm pipeline python -m pipelines.rollback --to-version 1  # a given version
  docker compose run --rm pipeline python -m pipelines.rollback --list          # versions, aliases
  ```
  The `champion` alias moves; the model server and backend follow within one polling interval.
- Application images: set `IMAGE_TAG` in `.env` to an earlier image tag and run
  `docker compose up -d`.

## Repository structure

```
pipelines/       data engineering, training, packaging, serving supervisor, pipeline runner,
                 rollback and operational tools (drift simulation, load test, dashboards)
backend/         FastAPI REST API (+ tests)
frontend/        Streamlit UI, talks to the backend only over REST (+ tests)
monitoring/      Prometheus scrape config and alert rules, Alertmanager, Grafana provisioning
tests/           integration and end-to-end tests against the running stack
infra/mlflow/    MLflow tracking server image
data/            DVC-managed datasets (raw, interim, processed)
models/          DVC-managed model and serving bundle
reports/         stage reports, metrics, test results and plots
dvc.yaml         pipeline definition; params.yaml holds all parameters
MLproject        MLflow Project entry points (same Docker image as the pipeline)
```
