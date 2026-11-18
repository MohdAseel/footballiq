# FootballIQ — Test Report

| Item | Value |
|---|---|
| Date | 17 November 2026 |
| Code | `main` branch after commit `129c6bf` |
| Model under test | `footballiq-role-classifier` version 5 (`champion`), logistic regression, C = 0.1 |
| Environment | Ubuntu, Docker 29.1, image `footballiq-ml` (Python 3.12), full stack via `docker compose up -d` |
| Plan | [test_plan.md](test_plan.md) |

## 1. Summary

| Suite | Total | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|
| Lint (`ruff check .`) | 1 | 1 | 0 | 0 | — |
| Unit tests (`pytest`, no services) | 151 | 136 | 0 | 15 | 19.5 s |
| Integration + end-to-end (`STACK_TESTS=1`, stack running) | 15 | 15 | 0 | 0 | 51.0 s |
| **All executed test cases** | **151** | **151** | **0** | **0** | |

The 15 tests skipped in the unit run are the integration and end-to-end tests; they need the
running stack and passed in the second run. Every one of the 151 test cases therefore passed in
the run that applies to it.

### Unit tests by component

| Component | Passed | Failed |
|---|---|---|
| Data pipeline and model (`pipelines/tests`) | 80 | 0 |
| Backend API and services (`backend/tests`) | 35 | 0 |
| Frontend client and pages (`frontend/tests`) | 21 | 0 |

### Stack tests by level

| Level | Passed | Failed |
|---|---|---|
| Integration (`tests/integration`) | 8 | 0 |
| End-to-end (`tests/e2e`) | 7 | 0 |

## 2. Acceptance criteria

| ID | Criterion | Target | Result | Met |
|---|---|---|---|---|
| AC-1 | Test macro-F1 | ≥ 0.65 | **0.808** | yes |
| AC-2 | Test top-2 accuracy | ≥ 0.85 | **0.964** | yes |
| AC-3 | Prediction latency p95, 300 requests at concurrency 4 | < 1 s | **65.2 ms** (p50 40.7 ms, p99 96.2 ms, 0 errors, 92.4 requests/s) | yes |
| AC-4 | Unit tests pass | 100 % | **136 / 136** executed unit tests | yes |
| AC-5 | Invalid input handled | clear message, correct status, no crash | TC-14 to TC-17 and TC-27 pass; UI pages render with error responses | yes |
| AC-6 | `docker compose up -d` healthy | < 3 min | **24 s** for all 9 services | yes |
| AC-7 | Pipeline throughput reported | reported | **341,819 events/s**, 192.4 files/s, 3.0× speed-up with 4 Ray workers (9.29 M events in 27.2 s) | yes |
| AC-8 | No player in both train and test | 0 | **0** overlapping players | yes |

All acceptance criteria are met.

## 3. Model quality details

Test set: 615 player-seasons from players never seen in training.

| Metric | Value |
|---|---|
| Accuracy | 0.870 |
| Balanced accuracy | 0.820 |
| Macro-F1 | 0.808 |
| Weighted F1 | 0.874 |
| Top-2 accuracy | 0.964 |
| Log loss | 0.357 |

| Role | F1 |
|---|---|
| CB centre-back | 0.972 |
| FB full-back | 0.964 |
| DM defensive midfielder | 0.882 |
| CF centre-forward | 0.861 |
| W winger | 0.847 |
| CM central midfielder | 0.661 |
| AM attacking midfielder | 0.469 |

AM is a known limitation (precision 0.38, recall 0.62, top-2 recall 0.83 on 24 test players):
the rarest and least stable label. The analysis and the decision to keep the class are in
[HLD section 4.1](hld.md#41-attacking-midfielders-a-known-limitation).

| Data domain | Rows | Accuracy | Macro-F1 | Top-2 |
|---|---|---|---|---|
| Full league seasons | 344 | 0.881 | 0.822 | 0.977 |
| Single-club seasons | 70 | 0.871 | 0.742 | 0.971 |
| International tournaments | 201 | 0.851 | 0.765 | 0.940 |

Model selection (5-fold grouped cross-validation, macro-F1): logistic regression 0.804, random
forest 0.798, gradient boosting 0.795.

## 4. Observations

- Attacking midfielders remain the weakest role (F1 0.47, 117 player-seasons in total); most
  errors are confusions with central midfielders and wingers. The correct role is in the top two
  for almost all players (top-2 accuracy 0.96), and the interface shows the second role.
- During a model switch the model server restarts and returns 503 for about 5 seconds; a load
  test started straight after a deployment can therefore report errors. The run above was taken
  with the model already loaded.
- Replaying real held-out tournament rows gives a PSI of 0.157, below the 0.2 alert threshold, so
  the synthetic drift mode is used to demonstrate the alert and retraining loop.
- The console check on 17 November found the Grafana Pipeline dashboard empty after a stack
  restart: the Pushgateway kept stage metrics in memory only. It now persists them in a volume,
  and the pipeline runner re-pushes the latest record of every stage on start-up (UT-P-61);
  after the fix every Pipeline panel shows data, also after restarting the Pushgateway.
- The run history contains one refused training run on 17 November: the dirty-tree guard stopped
  `train` because documentation changes were not yet committed. This is the intended behaviour;
  the served model (version 5) was not affected.
- A UI check found that search results with identical titles selected the wrong player-season,
  because Streamlit matches radio options by their text. Titles now include team, competition
  and season (UT-F-14).

## 5. How to reproduce

```bash
docker compose run --rm --no-deps pipeline sh -c "ruff check . && pytest -q"
docker compose up -d --wait
docker compose run --rm --no-deps -e STACK_TESTS=1 pipeline pytest tests -q
docker compose run --rm --no-deps pipeline python -m pipelines.tools.load_test --requests 300 --concurrency 4
docker compose run --rm pipeline dvc metrics show
```
