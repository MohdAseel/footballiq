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

- Source code: <https://github.com/MohdAseel/footballiq>
- Video demonstration: [Google Drive](https://drive.google.com/file/d/1soEAzQnlvK0ipQ4f8SywJJ2lGNWxC-xU/view?usp=sharing)

## Results at a glance

| Item | Value |
|---|---|
| Data | 47 men's competition-seasons since 2003, 2,616 matches, 9.29 M events, 3,075 player-seasons |
| Features | 46 per-90 and spatial features in 11 groups |
| Model | Logistic regression (best of 3 families in grouped cross-validation), registry version 5 |
| Test quality | macro-F1 0.808, top-2 accuracy 0.964, accuracy 0.870 |
| Ray preprocessing | 341,819 events/s with 4 workers, 3.0× faster than one worker |
| Serving | p95 latency 103.5 ms at concurrency 4 (300 requests), 0 errors |
| Tests | 137 unit tests and 15 integration/API-flow tests pass |

Documentation (PDF): [1 Architecture](docs/pdf/1_Architecture.pdf) ·
[2 High-Level Design](docs/pdf/2_High_Level_Design.pdf) ·
[3 Low-Level Design / API](docs/pdf/3_Low_Level_Design.pdf) ·
[4 Test Plan and Report](docs/pdf/4_Test_Plan_and_Report.pdf) ·
[5 User Manual](docs/pdf/5_User_Manual.pdf) ·
[complete project report](docs/pdf/FootballIQ_Project_Report.pdf).
The reports are written in LaTeX (`docs/report`); rebuild the PDFs with
`docker compose --profile docs run --rm docs`.

## Requirements

- Git and Docker with Docker Compose v2 (Git LFS is not needed).
- Nothing else on the host: Python, DVC, Ray and MLflow run inside containers.

## Setup

1. Clone the repository and copy the environment template:
   ```bash
   git clone https://github.com/MohdAseel/footballiq.git
   cd footballiq
   cp .env.example .env
   ```
2. Edit `.env`:
   - `FIQ_STORE`: folder holding the DVC remote and MLflow state, without spaces
     (Windows example `C:/footballiq-store`; Linux examples `/home/<user>/footballiq-store`, or
     `/mnt/win/footballiq-store` on a dual-boot machine sharing the Windows drive).
   - `RAY_NUM_CPUS` and `FIQ_N_JOBS`: CPU cores used by Ray and scikit-learn (default 4; keep
     them low on laptops that throttle or overheat).
   - `HOST_OS`: `windows` or `linux`.
   - Linux only: `FIQ_UID` / `FIQ_GID` = output of `id -u` / `id -g`.
   - `GRAFANA_ADMIN_PASSWORD`: choose a password (dashboards are also readable without login).
   - Windows: keep the monitoring host ports outside 9080-9179, a range Hyper-V often reserves
     (check with `netsh interface ipv4 show excludedportrange protocol=tcp`).
3. Create `${FIQ_STORE}/dvc-remote` and `${FIQ_STORE}/mlflow`.
4. Build the images, then get the data and models in one of two ways:
   ```bash
   docker compose --profile tools build
   docker compose run --rm pipeline dvc pull               # from an existing DVC remote, or
   docker compose run --rm pipeline python -m pipelines.run  # first run: downloads the data and trains (about 30 min)
   ```

### Using the published images

Pre-built images are on Docker Hub as `mohdaseel/footballiq-ml`, `mohdaseel/footballiq-backend`,
`mohdaseel/footballiq-frontend` and `mohdaseel/footballiq-mlflow` (tags: `latest` and the git
short SHA). Set `IMAGE_PREFIX=mohdaseel/` in `.env` and run `docker compose --profile tools pull`
instead of building.

## Running the application

```bash
docker compose up -d        # start all services
docker compose ps           # all services should be healthy within about a minute
docker compose down         # stop (data in named volumes and FIQ_STORE is kept)
```

| Service | URL | Purpose |
|---|---|---|
| UI (Streamlit) | <http://localhost:8501> | Role Finder, Player Profile, Similar Players, Compare Players, Out of Position, Role Explorer, Pipeline Console, Help |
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
| `features` | 46 player-season features in 11 groups (per-90 counts, spatial, progression, xT, pass network, zones, pressing, chance), role labels, data-quality checks. |
| `eda` | Exploratory plots and summary statistics. |
| `split` | Train/test split grouped by player, asserting that no player is in both (no identity leakage). |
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
  (`dvc repro --force --downstream train`). The runner refuses a retrain while project files are
  uncommitted (checked before DVC starts, so no output is removed). The registry gate promotes the
  new model only if it beats the current one by at least `min_improvement` (0.005 macro-F1, so a
  tie is not promoted); the model server then switches automatically. Drift is computed on every
  prediction, including lookups of known players, so it reflects how the app is used; see the
  limitations in the High-Level Design.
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
docs/            reports: LaTeX sources in docs/report, PDFs in docs/pdf, screenshots in docs/images
dvc.yaml         pipeline definition; params.yaml holds all parameters
MLproject        MLflow Project entry points (same Docker image as the pipeline)
```
