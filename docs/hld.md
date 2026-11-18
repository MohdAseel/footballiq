# FootballIQ — High-Level Design

## 1. Problem and goals

Coarse positions (DF, MF, FW) hide what a footballer actually does on the pitch. FootballIQ
predicts a player's tactical role from match statistics and explains the prediction so that
scouts and fans can use it.

**Roles (7 outfield classes):** CB centre-back, FB full-back or wing-back, DM defensive
midfielder, CM central midfielder, AM attacking midfielder or second striker, W winger or wide
midfielder, CF centre-forward. Goalkeepers are excluded.

**Product features:** pick an existing player or enter statistics by hand; most likely role with a
confidence score and alternative roles; an explanation of each prediction; a percentile radar,
touch heat map and role timeline per player; similar players; side-by-side comparison of two
players; players whose statistics point to a different role from the one they played; the typical
stat sheet of each role; and a console for the ML pipeline.

**Acceptance criteria (success metrics):**

| Criterion | Target |
|---|---|
| Test macro-F1 | ≥ 0.65 |
| Test top-2 accuracy | ≥ 0.85 |
| Prediction latency, p95 under load (concurrency 4) | < 1 s |
| Unit tests | all pass |
| Invalid UI input | handled without a crash, with a plain-language message |
| `docker compose up -d` | all services healthy in under 3 minutes |
| Pipeline throughput | measured and reported (files/s, events/s, speed-up) |

Results against these criteria are in [test_report.md](test_report.md).

## 2. Architecture summary

Nine long-running containers plus an on-demand pipeline container (details in
[architecture.md](architecture.md)):

- The **frontend** (Streamlit) talks only to the **backend** (FastAPI) over REST.
- The backend calls the **model server** (MLflow serving of the `champion` model) and reads the
  **MLflow registry**.
- The **DVC pipeline** (Ray preprocessing, scikit-learn training) produces models, logs to MLflow
  and registers new versions; the **pipeline runner** executes it on request.
- **Prometheus**, **Pushgateway**, **Alertmanager** and **Grafana** monitor every component and
  close the loop from drift detection to retraining.

## 3. Design choices and rationale

### 3.1 Data

| Choice | Rationale |
|---|---|
| StatsBomb Open Data (events + lineups JSON) | Lineups give the exact position of every player in every match, so labels come from data instead of guesses. Raw events allow real feature engineering and a real parallel pipeline. Free and reproducible. Sources with only DF/MF/FW positions cannot label roles. |
| 47 men's competition-seasons since 2003 (2,616 matches, 9.3 M events) | More players per role, especially attacking midfielders, and a variety of leagues and tournaments for domain checks. Seasons before 2003 have too few matches per player. |
| Competitions resolved by name, never by ID | IDs are opaque; names in `params.yaml` are readable and validated against `competitions.json`. |
| Domains: `club_full`, `club_team`, `tournament` | Coverage differs: full league seasons, one club's matches only (team-biased sample) and short national-team tournaments. Every row carries its domain, so evaluation reports quality per domain and the bias is documented. |
| Raw files stored as gzip with a fixed timestamp | Shrinks the DVC cache and remote; identical bytes give identical DVC hashes on every machine. |
| Sample unit = player-season-competition with at least 450 minutes (270 for tournaments) | Per-90 statistics are unstable for players with few minutes; tournaments are short, so the threshold is lower. |
| Label = position played for most minutes, with at least a 40 % share | A clear majority role; ambiguous players are dropped instead of mislabelled. |
| Left and right merged (for example LW and RW → W) | Role is about function, not side. A side-independent width feature keeps the spatial signal. |
| Goalkeepers excluded | Trivially separable; they would inflate accuracy without adding insight. |
| Women's competitions out of scope | Disk and time limits; recorded as a limitation in the model card. |

Exploratory analysis (DVC stage `eda`, outputs in `reports/eda/` and `reports/eda_summary.json`) on the final
feature table guided these choices:

- 3,075 player-seasons, 46 features, no missing values after the quality checks; median 1,013 minutes per row.
- Classes are imbalanced: 701 centre-backs, 638 full-backs, 532 wingers, 434 defensive midfielders,
  369 centre-forwards, 284 central midfielders, 117 attacking midfielders. Hence `class_weight="balanced"`,
  selection by macro-F1 and grouped stratified splits (`class_distribution.png`).
- Role means separate along two axes that match football intuition: pitch depth (mean x 42 for centre-backs,
  79 for centre-forwards) and width (29 for full-backs, 17–19 for central roles). The first two principal
  components explain 48 % of the variance and already separate defenders, midfielders and forwards
  (`pca_by_role.png`).
- Attacking midfielders sit between central midfielders and wingers on almost every feature (for example
  dribbles 1.8 / 2.4 / 3.4 per 90, depth 64 / 72 / 74), which predicts the weakest per-class F1 before any model
  is trained.
- Many counting features are correlated (passes, receptions, carries) and heavy-tailed (`correlation.png`,
  `feature_boxplots.png`), so features are standardised and the linear model is L2-regularised.

### 3.2 Data engineering

| Choice | Rationale |
|---|---|
| Ray tasks for preprocessing | The workload is thousands of medium JSON files, not one huge table. Ray installs with pip (no JVM), runs plain Python functions in parallel and makes the speed-up easy to measure against a sequential baseline. Spark suits large tabular workloads. |
| Pure parsing functions in `event_stats.py` | Every counting rule is unit-tested on small fixtures without Ray or files. |
| Worker counts configurable (`RAY_NUM_CPUS`, `FIQ_N_JOBS`, default 4) | The same code runs on a small laptop or a workstation. The development laptop is thermally limited, so all-core load is avoided by default. |
| Scaling curve at 1, 2 and 4 workers | Shows how throughput grows with workers (26.7 → 48.7 → 82.8 matches/s, 3.1× at 4). |
| Data quality checks in `validate_raw` and `features`, plus data cards | Missing files, schema errors and out-of-range values stop the pipeline before training; data cards document coverage and bias per source. |

### 3.3 Features

46 per-90 and spatial features in 11 groups, each switchable for ablation:

| Group | Examples |
|---|---|
| attacking | goals, non-penalty xG, shots, shots on target, touches in the box |
| passing | passes, pass accuracy, forward passes, long passes, crosses, through balls |
| possession | ball receptions, carries, forward carries, dribbles, ball losses |
| defending | tackles, interceptions, clearances, blocks, pressures, recoveries, aerial duels |
| spatial | mean pitch depth and width, depth and width spread |
| progression | final-third and box entries |
| threat | expected threat (xT) added by passes and carries |
| network | share of team passes, in and out degree, passing-hub score |
| zones | touch shares by pitch zone, zone entropy |
| pressing | counter-pressures, regains in the opposition half |
| chance | expected assists, mean shot distance |

The xT grid uses no role labels, so learning it from all matches does not leak the target.

### 3.4 Modelling

| Choice | Rationale |
|---|---|
| Three model families: logistic regression, random forest, histogram gradient boosting | A linear baseline, a bagging ensemble and a boosting ensemble cover the usual accuracy and interpretability trade-offs for tabular data. |
| GroupKFold and GroupShuffleSplit by `player_id` | The same player appears in several seasons; a random split leaks identity and overstates accuracy. The split asserts zero player overlap. |
| Selection by cross-validated macro-F1 | Classes are imbalanced (701 centre-backs, 117 attacking midfielders); macro-F1 weights every role equally. Top-2 accuracy is reported because some players are genuinely hybrid. |
| Probability calibration tried and rejected | `CalibratedClassifierCV` made log loss worse (0.36 → 0.52) on this data, so the uncalibrated model is kept; the decision is logged. |
| Feature-group ablation and permutation importance | Tracks which information matters: pitch position, defending and touch zones carry most of the signal; xT adds little. |
| Custom MLflow pyfunc returning probabilities and per-feature contributions | The default flavour returns labels only. Shipping the explainer inside the model versions the explanation together with the model and keeps the backend model-agnostic. |
| Exact linear contributions, SHAP for tree models | Per-prediction explanations that match the model; permutation importance gives the global view. |
| Current champion: logistic regression, C = 0.1 | Best cross-validated macro-F1 (0.804, ahead of random forest 0.798 and gradient boosting 0.795), cheapest to explain and fastest to serve. |

### 3.5 Versioning, CI and reproducibility

| Choice | Rationale |
|---|---|
| Git for code and documents, DVC for data and models | DVC versions large files with pipeline lineage and a local remote; LFS has no pipeline semantics. Git LFS was planned for the documentation PDFs, but the account's LFS budget is exhausted (uploads return HTTP 403); the PDFs (about 3 MB) and screenshots (about 1 MB) are small enough for normal Git, so no file is tracked by LFS and none is tracked twice. |
| `dvc.yaml` as the CI pipeline | The content-hashed DAG reruns only stages whose code, data or parameters changed; `dvc.lock` records exact hashes per commit. |
| `lint_test` stage gating `register` | Untested or unlinted code cannot deploy a model. |
| Local DVC remote under `FIQ_STORE` | Cloud services are not allowed; a local (or SSH) remote is self-hosted. |
| Training refuses a dirty Git tree | A model must map to one commit. `ALLOW_DIRTY=1` allows a run with a loud warning and a `git_dirty` tag. |
| Commit hash from `GIT_COMMIT` or `git rev-parse HEAD` on the mounted repository | Images do not contain `.git`; the hash is passed in, never hard-coded. |
| Fixed seeds, Python 3.12 in every image | The same inputs give the same model on any machine. |

### 3.6 Experiment tracking

Every training configuration is a nested MLflow run under a parent `train` run. Beyond autolog,
runs record per-class F1, top-2 accuracy, balanced accuracy, log loss, confusion matrix,
permutation importance, SHAP summary, ablation results, per-domain metrics, the dataset hash from
`dvc.lock`, the Git commit, `pip freeze` and the host OS. Each registered version also has a
model card (data, metrics per domain, limitations). Every pipeline stage logs its own run with
duration, status, throughput and error text in a separate experiment.

### 3.7 Serving and deployment

| Choice | Rationale |
|---|---|
| MLflow model serving behind FastAPI | The model is exposed through MLflow as required. The UI needs more than inference (search, similarity, heat maps, pipeline status), so FastAPI aggregates and validates while the model server stays simple. |
| Registry aliases `champion` and `previous` instead of stages | Stages are deprecated; aliases are mutable pointers, so deployment and rollback are alias moves. |
| Model server polls the alias and hot-reloads | No Docker socket in any container and no rebuild to deploy. A switch causes about 5 s of 503 responses; blue/green serving would need a second port. |
| Serving bundle downloaded from the champion run | Player table, role profiles, heat-map zones, drift reference and similarity scaler always match the served model; a SHA-256 check guards it. |
| Fair promotion gate | A candidate registers only if it passes acceptance; it becomes champion only if it beats the champion re-scored on test players the champion never trained on. |
| Docker Compose with separate frontend and backend images | Identical environments on Windows and Linux; the two parts are independent services as required. |
| `MLproject` with `docker_env` on the pipeline image | `mlflow run` and `dvc repro` share one environment. |
| Latency target p95 < 1 s | One second keeps the interface responsive for a person clicking while leaving room for tree models with SHAP explanations. The served model answers in about 75 ms p95. |

### 3.8 Frontend

| Choice | Rationale |
|---|---|
| Streamlit multipage app with Plotly | Fast to build, widgets restrict input to valid ranges, testable with `AppTest`. |
| REST-only client with a configurable base URL | Loose coupling: the UI could be replaced without touching the backend. |
| Visual identity of a football sticker album | Each result is a trading card with a role badge and the statistics that decided it; an animated pitch shows every role at its usual position, sized by probability, with the ball passed to the predicted role. Role colours encode the pitch (cool for defenders, warm for attackers). The same palette colours the app: each page is printed in one colour like an album page header (pitch green for Role Finder, full-back blue for Player Profile, winger red for Compare, all seven role colours as kit stripes on Role Explorer), section headings and tabs follow that colour, the menu shows each page's swatch, and the main action is a gold foil button. A footballer doing keepy-uppies in the menu's centre circle doubles as a keepy-up mini game (tap the ball to keep it in the air; inspired by the hidden Messenger football game), and faint mowing stripes and a rolling ball keep the football feel without distracting from the data. The card header plays a short signature move for the predicted role, drawn as jointed SVG players animated with CSS keyframes generated from a timeline per move: sliding tackle (CB), overlap and cross (FB), interception and long ball (DM), long-range shot (CM), volley from the edge of the box (AM), nutmeg (W) and bicycle kick (CF). All of it runs in the browser (CSS, SVG and a small script), so it costs no server work and makes no requests. |
| Search shows every match as an open list; a click predicts at once | Fewer steps for non-technical users: no second dropdown, nothing pre-selected by accident, and no separate predict button. Each result starts with a sentence saying what the model used (the player's season statistics or the statistics typed in) and how long the answer took, measured in the UI from click to answer, and the page scrolls to it. Statistics typed in predict from a template immediately and fold away after each result. |
| One chart template for every chart | Consistent fonts and colours; Streamlit's own chart theme is disabled. |
| Fonts bundled in the image | The UI works offline and makes no external requests. |
| Pipeline Console | One place for the DAG, runs, failures, throughput, model versions with rollback, drift, retraining and embedded Grafana dashboards. |
| Plain-language errors for 400/404/422/502/503 and reduced-motion support | Non-technical users see what went wrong and what to do; animations stop when the operating system asks for less motion. |

### 3.9 Monitoring, drift and retraining

| Choice | Rationale |
|---|---|
| Prometheus client in every Python service | Request count, latency, errors, inference time, model metrics, drift, pipeline status and process resources are all scraped. |
| Pushgateway for pipeline stages | Batch jobs exit before Prometheus could scrape them. |
| Pushgateway persisted in a volume; latest stage metrics re-pushed when the runner starts | Without it the Pipeline dashboard is empty after every restart until each stage runs again. The re-push reads `logs/pipeline_history.jsonl` and keeps each stage's real finish time. It lives in `pipelines/tools`, not `pipelines/common`, because every DVC stage depends on `pipelines/common` and a change there would re-run and retrain the whole pipeline. |
| Grafana dashboards built from code and provisioned | Versioned and identical on every machine; a unit test fails when the committed JSON is stale. |
| PSI per feature on a rolling window of live inputs | Simple, interpretable, standard thresholds (0.1 moderate, 0.2 significant), cheap to compute. |
| Alertmanager webhook → backend → runner | Monitoring acts: a drift alert starts a retrain, limited by a 30-minute cool-down. |
| Live accuracy on known players | For existing players the true role is known, so online performance is measurable. |
| Drift demonstration in two modes | `--mode drift` sends synthetic shifted inputs (fires the alert); `--mode replay` replays real held-out tournament rows (PSI 0.157, below the threshold, which shows the model's inputs stay stable across domains). |

### 3.10 Security and robustness

- Secrets live only in `.env` (ignored by Git); `.env.example` documents every variable.
- SHA-256 integrity check of the serving bundle; Pydantic validation of every request and
  response; restricted CORS; no Docker socket in any container; containers run as non-root users.
- Specific exception handling with logging and meaningful HTTP status codes.
- Encryption: the data is public StatsBomb Open Data with no personal or confidential fields, and every service
  runs on one machine, connected through the Docker Compose network, so data and models are not encrypted at rest. Protection
  focuses on integrity instead (SHA-256 bundle check, DVC content hashes, MLflow run lineage). For a multi-host
  deployment the same design would add TLS on the REST endpoints and an encrypted volume for the store.

### 3.11 Scalability

- Stateless frontend; backend state is limited to metrics and the drift window (one worker by
  design, documented).
- Ray workers, scikit-learn threads and model-server workers are configurable.
- The pipeline is incremental: `fetch` skips existing files and DVC skips unchanged stages.

## 4. Limitations

- Attacking midfielders (AM) have the lowest F1 (0.47); see section 4.1.
- One-club coverage sets (`club_team`) over-represent a few teams; their macro-F1 (0.74) is lower
  than for full league seasons (0.82).
- Women's competitions are not included.
- A model switch causes a few seconds of 503 responses.

### 4.1 Attacking midfielders: a known limitation

AM is the weakest role (test F1 0.47, precision 0.38, recall 0.62). The cause lies mainly in the
data and the label, as the evidence below shows.

| Evidence | Value |
|---|---|
| AM player-seasons (share of all 3,075) | 117 (3.8 %); 24 in the test set |
| Median share of minutes spent in the labelled role | AM 0.62; CB 1.00, FB 0.99, CF 0.94 |
| Minutes of AM-labelled players outside AM | winger 14 %, central mid 8 %, striker 7 %, defensive mid 6 % |
| Test AMs with AM among the two most likely roles | 20 of 24 (top-2 recall 0.83) |
| Other players predicted as AM | 25 (9 CM, 9 W, 6 CF, 1 DM) |
| Median confidence of AM predictions | 0.58 to 0.66, against 0.96 for other correct predictions |

Causes:

1. **Few examples.** Many teams in the data play 4-3-3 or 4-4-2 without a number 10, so AM is the
   rarest outfield role. With 24 test players, one error moves the AM F1 by about 0.03.
2. **An unstable label.** The label is the position with the most minutes. AM players change
   position with the formation (a 10 in a 4-2-3-1 becomes a central midfielder in a 4-3-3), so
   the label is the least consistent of all roles.
3. **Overlapping play.** An attacking midfielder passes like a central midfielder, dribbles like a
   winger and shoots like a striker, so the statistics sit between three neighbouring roles.
4. **Balanced class weights.** Each AM example weighs about six times a centre-back in training.
   This keeps recall at 0.62 instead of letting the model ignore the role, at the cost of false
   AM predictions (precision 0.38). The trade-off follows from model selection on macro-F1, which
   counts every role equally.

Decision: AM stays a separate class. Merging it into central midfield or the forward roles would
raise the headline metrics but remove a role that scouts and coaches use, and the merged class
would blur two clearly different profiles. Alternatives considered and rejected: dropping
second strikers from the AM label (fewer examples still), oversampling (the label noise is the
problem, not only the count), and a decision threshold per class (tuned on 24 players it would
overfit).

Mitigation in the product: the UI shows the match percentage, the second and third roles
("Could also play") and the full probability chart, so a low-confidence AM prediction is visible
as such. The model card of every registered version lists this limitation, and the user manual
advises checking the alternatives for attacking players. More seasons of data with a number 10
(for example additional full league seasons) is the most promising future fix.
