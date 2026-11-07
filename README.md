# FootballIQ — The Ball Knowledge

FootballIQ identifies a football player's tactical role (centre-back, full-back, defensive
midfielder, central midfielder, attacking midfielder, winger, centre-forward) from match
statistics. A web dashboard lets a user pick a player or enter stats and shows the most likely
role, a confidence score, alternative roles, an explanation, a visual profile, similar players
and the typical stat sheet of each role.

The system follows an AIOps lifecycle: Git + DVC versioning, a Ray data pipeline, MLflow
experiment tracking and model registry, MLflow model serving, FastAPI, Docker Compose,
Prometheus and Grafana monitoring.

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
3. Create `${FIQ_STORE}/dvc-remote` and `${FIQ_STORE}/mlflow`.
4. Build the images:
   ```bash
   docker compose --profile tools build
   ```

## Running the pipeline (continuous integration with DVC)

All commands run from the repository root and are identical on Windows and Linux.

| Task | Command |
|---|---|
| Run the full pipeline | `docker compose run --rm pipeline python -m pipelines.run` |
| Show the DAG | `docker compose run --rm pipeline dvc dag` |
| Show metrics | `docker compose run --rm pipeline dvc metrics show` |
| Download versioned data/models | `docker compose run --rm pipeline dvc pull` |
| Upload data/models to the remote | `docker compose run --rm pipeline dvc push` |
| Unit tests and lint | `docker compose run --rm pipeline sh -c "ruff check . && pytest -q"` |

MLflow UI: <http://localhost:5000>.

Pipeline stages (`dvc.yaml`):

```
fetch -> validate_raw -> preprocess (Ray) -> features -> eda
                                                     \-> split -> train -> evaluate -> register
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
| `register` | Registers accepted models and moves the `champion` alias when the model is better. |

Training refuses to run on uncommitted source changes (set `ALLOW_DIRTY=1` to override with a
warning); every run is tagged with the git commit and dataset hashes.

## Repository structure

```
pipelines/     data engineering, training and packaging code (+ tests)
infra/mlflow/  MLflow tracking server image
data/          DVC-managed datasets (raw, interim, processed)
models/        DVC-managed model and serving bundle
reports/       stage reports, metrics and plots
dvc.yaml       pipeline definition; params.yaml holds all parameters
MLproject      MLflow Project entry points (same Docker image as the pipeline)
```
