# FootballIQ — Test Plan and Test Cases

Results of the latest run are in [test_report.md](test_report.md).

## 1. Scope and objectives

The tests check that FootballIQ predicts roles correctly enough to be useful, that every
component behaves as specified in [lld.md](lld.md), that bad input never crashes the system, and
that the AIOps loop (pipeline, tracking, serving, monitoring, retraining, rollback) works end to
end.

In scope: data pipeline stages, feature engineering, model training and evaluation, the model
package (pyfunc), registry promotion and rollback, the FastAPI backend, the Streamlit frontend,
the pipeline runner, monitoring configuration and the running stack. Out of scope: StatsBomb's own
data quality beyond the checks in `validate_raw`, and browser compatibility beyond Chromium.

## 2. Test levels

| Level | What it covers | Location | Count | Needs the stack |
|---|---|---|---|---|
| Unit | Pure functions and single modules with fixtures and mocks: event counting, features, Ray batch parsing, split leakage, model package, promotion gate, API routes with a mocked model server, UI pages with a mocked backend | `pipelines/tests`, `backend/tests`, `frontend/tests` | 119 test functions | no |
| Integration | Real services talking to each other: registry, model-server contract, backend version, runner, Prometheus targets, alert routing, Grafana provisioning, live alias switch | `tests/integration` | 8 | yes |
| End-to-end | User flows over the real REST API: existing player, manual statistics, bad input, metrics reaching Prometheus, latency, Day 6 views | `tests/e2e` | 7 | yes |
| Load | 100–500 prediction requests at concurrency 4–8, p95 latency and errors | `pipelines/tools/load_test.py` | 1 tool | yes |
| UI render | Every page rendered against the live backend with Streamlit `AppTest`, plus screenshots in a headless browser | manual check during development | 8 pages | yes |

Parametrised tests expand the 134 test functions into 151 executed test cases.

## 3. Environment and tools

- Docker image `footballiq-ml` (Python 3.12) runs every automated test, so results do not depend on
  the host. The same tests also run in the optional host environment (`footballiq` conda env).
- pytest (unit, integration, e2e), Streamlit `AppTest` (UI), httpx mock transports (API clients),
  ruff (lint), a JUnit XML report written by the `lint_test` DVC stage.
- Integration and end-to-end tests run only when `STACK_TESTS=1` is set; otherwise they are
  skipped, so the unit suite stays fast and needs no services.

## 4. How to run

| Purpose | Command (inside `submission/`) |
|---|---|
| Lint + unit tests (as in CI) | `docker compose run --rm --no-deps pipeline sh -c "ruff check . && pytest -q"` |
| CI stage (writes `reports/tests/junit.xml`) | `docker compose run --rm pipeline dvc repro lint_test` |
| Integration and end-to-end (stack running) | `docker compose run --rm --no-deps -e STACK_TESTS=1 pipeline pytest tests -q` |
| Load test | `docker compose run --rm --no-deps pipeline python -m pipelines.tools.load_test --requests 300 --concurrency 4` |

## 5. Entry and exit criteria

- **Entry:** code committed, images built, data available through `dvc pull` or `fetch`; for
  stack tests, `docker compose up -d` with every service healthy.
- **Exit:** ruff reports no problem; every unit test passes; every stack test passes or is skipped
  for a documented reason; every acceptance criterion in section 6 is met; the test report is
  updated from the latest run.

## 6. Acceptance criteria

| ID | Criterion | Target | Measured by |
|---|---|---|---|
| AC-1 | Test macro-F1 of the champion model | ≥ 0.65 | `evaluate` stage (`reports/metrics.json`) |
| AC-2 | Test top-2 accuracy | ≥ 0.85 | `evaluate` stage |
| AC-3 | Prediction latency p95 under load (concurrency 4) | < 1 s | load test, e2e test, `HighLatencyP95` alert |
| AC-4 | Unit tests | 100 % pass | `lint_test` stage |
| AC-5 | Invalid input in API and UI | clear message, no crash, correct status code | TC-14 to TC-17, TC-27 |
| AC-6 | `docker compose up -d` | all services healthy within 3 minutes | `docker compose ps`, IT tests |
| AC-7 | Pipeline throughput | reported (events/s, files/s, speed-up) | `preprocess` stage, Pipeline Console |
| AC-8 | No player in both train and test | 0 overlapping players | TC-07, `split` stage |

## 7. Key test cases

Each case is automated by the test named in the last column.

| ID | Area | Description | Input | Expected result | Automated test |
|---|---|---|---|---|---|
| TC-01 | Data | Competitions are resolved by name | Names and seasons from `params.yaml`, fixture `competitions.json` | Matching IDs; an unknown name reports close candidates | `test_resolve_competitions_by_name`, `test_resolve_competitions_reports_candidates` |
| TC-02 | Data | Downloads retry and skip existing files | Mock server failing twice, then succeeding; one file already present | Retried file saved; present file not downloaded again; HTTP 404 not retried | `test_download_retries_and_skips`, `test_download_404_not_retried` |
| TC-03 | Data | Schema validation finds broken files | Fixture match with missing keys and wrong types | Problems listed; stage fails above the tolerated ratio | `test_schema_checks_detect_problems`, `test_validate_report` |
| TC-04 | Data engineering | Event counting rules | Fixture events for a forward and a defender | Correct shots, xG, box touches, tackles, interceptions; progressive and box rules applied | `test_forward_counts`, `test_defender_counts`, `test_box_and_progressive_rules` |
| TC-05 | Data engineering | Minutes per position with substitutions | Lineup with position changes and a substitution | Minutes per position add up to time on the pitch | `test_position_minutes_handles_substitutions` |
| TC-06 | Data engineering | Ray gives the same result as sequential parsing | Fixture matches parsed with Ray and sequentially | Identical player rows; failed matches reported, not raised | `test_ray_run_matches_sequential`, `test_parse_batch_reports_failures` |
| TC-07 | Features | No player leaks between train and test | Feature table with players in several seasons | Group split by `player_id`; zero overlap | `test_group_split_has_no_player_overlap` |
| TC-08 | Features | Labels and per-90 values | Player rows with minutes per position | Majority role label; per-90 = count × 90 / minutes; zero attempts give 0 not NaN | `test_build_features_labels_and_per90`, `test_derived_features_handle_zero_attempts` |
| TC-09 | Features | Extended features are well formed | Fixture events and pass networks | Zone shares and pass-network shares sum to 1; xT rewards cells near goal; betweenness correct on a chain | `test_zone_features_shares_and_summaries`, `test_pass_network_shares_sum_to_one`, `test_xt_grid_rewards_shooting_cells`, `test_betweenness_of_a_chain` |
| TC-10 | Training | Hyperparameter grid and model families | Grid from `params.yaml`; an unknown family | Every combination expanded; unknown family raises a clear error | `test_expand_grid`, `test_unknown_family` |
| TC-11 | Training | Evaluation metrics and acceptance flags | Predictions with known outcome | Correct macro-F1, top-2 and per-class F1; acceptance flag set by thresholds | `test_evaluation_metrics_and_acceptance` |
| TC-12 | Training | Model package round trip | Trained bundle saved as an MLflow pyfunc and loaded again | Same probabilities and contributions; probabilities sum to 1 | `test_saved_pyfunc_roundtrip`, `test_predict_frame_outputs` |
| TC-13 | Training | Fair promotion gate | Candidate and champion scores; champion trained on some test players | Champion re-scored only on unseen players; promote only if better and accepted | `test_decide_promotion`, `test_gate_scores_champion_only_on_unseen_players`, `test_champion_is_rescored_on_the_new_test_set` |
| TC-14 | Model | Model package rejects bad input | Frame with a missing feature or non-numeric value | Clear error naming the problem | `test_predict_frame_rejects_bad_input` |
| TC-15 | API | Out-of-range, missing and extra fields | `POST /predict` with an out-of-range value, a missing feature, an unknown field, and a body that is not JSON | 422 each time; `details` names the failing field | `test_predict_rejects_out_of_range_missing_and_extra` |
| TC-16 | API | Unknown player and malformed key | `GET /players/9-9-9`, `GET /players/abc` | 404 with a plain message; 422 for the malformed key | `test_player_not_found_and_bad_key` |
| TC-17 | API | Search validation | `GET /players?limit=0` | 422 with code `validation_error` | `test_search_players_validation` |
| TC-18 | API | Prediction for an existing player | `GET /players/{key}/predict` with a mocked model server | Role, confidence, alternatives, explanation and the actual role | `test_predict_existing_player` |
| TC-19 | API | Manual prediction | `POST /predict` with valid statistics | 200 with a prediction | `test_predict_manual` |
| TC-20 | API | Model server down | Model server unreachable | 503 with a plain message | `test_model_server_down_returns_503` |
| TC-21 | API | No model bundle loaded | Backend started without a champion | 503 on endpoints that need the model | `test_no_bundle_returns_503` |
| TC-22 | API | Serving bundle integrity | Bundle whose SHA-256 does not match | Bundle rejected | `test_bundle_checksum_mismatch` |
| TC-23 | API | Rollback | `POST /models/rollback` to the previous version; to the version already served | 200 and alias moved; 400 for the version already served | `test_model_endpoints_and_rollback`, `test_registry_versions_include_aliases_and_rollback` |
| TC-24 | Monitoring | Drift detection | Stable inputs, then shifted inputs | PSI low, then above the threshold for the shifted features | `test_psi_values`, `test_drift_monitor_stable_vs_shifted` |
| TC-25 | Monitoring | Alert webhook starts retraining | Alertmanager payload with `FeatureDriftHigh` firing; runner missing | Runner called with `retrain: true`; a missing runner does not crash the webhook | `test_alert_webhook_triggers_retraining`, `test_alert_webhook_survives_missing_runner` |
| TC-26 | Runner | One run at a time, cool-down | Two triggers in a row; an alert trigger inside the cool-down | Second gets 409; alert gets 429 | `test_runner_api_busy_and_cooldown` |
| TC-27 | UI | Pages render and handle errors | Every page with a mocked backend, including error responses | No exception; friendly messages for 422, 404 and network errors | `test_pages_render_without_errors`, `test_client_maps_validation_errors`, `test_client_network_failure_is_friendly` |
| TC-28 | UI | Role Finder flows | Search "test", pick a player, click the button; manual form | Prediction shown; manual statistics produce a prediction | `test_role_finder_existing_player_flow`, `test_role_finder_manual_flow` |
| TC-29 | Monitoring | Dashboards and configuration | Committed Grafana JSON and Prometheus configuration | Dashboards up to date with the generator; every target and rule present | `test_committed_dashboards_are_up_to_date`, `test_monitoring_configuration` |
| TC-30 | Integration | Model server contract | Real `POST /invocations` with one player | Probabilities for 7 roles and one contribution per feature | `test_model_server_invocation_contract` |
| TC-31 | Integration | Every service is scraped | Running stack | All Prometheus targets up | `test_prometheus_scrapes_every_target` |
| TC-32 | Integration | Live rollback | Move `champion` to another version through the API | Model server and backend serve the new version, then switch back | `test_model_server_follows_alias_switch` |
| TC-33 | End-to-end | Existing-player journey | Search, profile, prediction, similar players, role profile over the real API | Every step 200 with consistent data | `test_existing_player_flow` |
| TC-34 | End-to-end | Latency under load | 100 requests at concurrency 4 | No errors; p95 < 1 s | `test_prediction_latency_meets_acceptance` |

## 8. Traceability

| Requirement | Test cases |
|---|---|
| Data ingestion and validation | TC-01, TC-02, TC-03 |
| Ray data engineering | TC-04, TC-05, TC-06 |
| Feature engineering without leakage | TC-07, TC-08, TC-09 |
| Training, evaluation and promotion | TC-10, TC-11, TC-12, TC-13 |
| API contract (LLD) and error handling | TC-14 to TC-23 |
| Monitoring, drift and retraining | TC-24, TC-25, TC-26, TC-29, TC-31 |
| Frontend usability and robustness | TC-27, TC-28 |
| Deployment and rollback | TC-23, TC-30, TC-32 |
| Acceptance criteria AC-1 to AC-8 | section 6, report in [test_report.md](test_report.md) |

## Appendix: all automated tests

| ID | File | Test | What it checks |
|---|---|---|---|
| UT-B-01 | `backend/tests/test_api.py` | `test_health_and_ready` | Health and ready |
| UT-B-02 | `backend/tests/test_api.py` | `test_search_players_accent_insensitive` | Search players accent insensitive |
| UT-B-03 | `backend/tests/test_api.py` | `test_search_players_validation` | Search players validation |
| UT-B-04 | `backend/tests/test_api.py` | `test_player_profile` | Player profile |
| UT-B-05 | `backend/tests/test_api.py` | `test_player_not_found_and_bad_key` | Player not found and bad key |
| UT-B-06 | `backend/tests/test_api.py` | `test_predict_existing_player` | Predict existing player |
| UT-B-07 | `backend/tests/test_api.py` | `test_predict_manual` | Predict manual |
| UT-B-08 | `backend/tests/test_api.py` | `test_predict_rejects_out_of_range_missing_and_extra` | Predict rejects out of range missing and extra |
| UT-B-09 | `backend/tests/test_api.py` | `test_similar_players` | Similar players |
| UT-B-10 | `backend/tests/test_api.py` | `test_features_roles_and_profiles` | Features roles and profiles |
| UT-B-11 | `backend/tests/test_api.py` | `test_model_endpoints_and_rollback` | Model endpoints and rollback |
| UT-B-12 | `backend/tests/test_api.py` | `test_pipeline_endpoints` | Pipeline endpoints |
| UT-B-13 | `backend/tests/test_api.py` | `test_alert_webhook_triggers_retraining` | Alert webhook triggers retraining |
| UT-B-14 | `backend/tests/test_api.py` | `test_alert_webhook_survives_missing_runner` | Alert webhook survives missing runner |
| UT-B-15 | `backend/tests/test_api.py` | `test_drift_report_becomes_ready` | Drift report becomes ready |
| UT-B-16 | `backend/tests/test_api.py` | `test_model_server_down_returns_503` | Model server down returns 503 |
| UT-B-17 | `backend/tests/test_api.py` | `test_no_bundle_returns_503` | No bundle returns 503 |
| UT-B-18 | `backend/tests/test_api.py` | `test_metrics_endpoint` | Metrics endpoint |
| UT-B-19 | `backend/tests/test_api.py` | `test_search_and_similar_filters` | Search and similar filters |
| UT-B-20 | `backend/tests/test_api.py` | `test_heatmap_grid` | Heatmap grid |
| UT-B-21 | `backend/tests/test_api.py` | `test_timeline_has_every_season` | Timeline has every season |
| UT-B-22 | `backend/tests/test_api.py` | `test_compare_two_players` | Compare two players |
| UT-B-23 | `backend/tests/test_api.py` | `test_misfits_lists_out_of_position_players` | Misfits lists out of position players |
| UT-B-24 | `backend/tests/test_api.py` | `test_model_card` | Model card |
| UT-B-25 | `backend/tests/test_services.py` | `test_bundle_checksum_mismatch` | Bundle checksum mismatch |
| UT-B-26 | `backend/tests/test_services.py` | `test_model_client_success_and_payload` | Model client success and payload |
| UT-B-27 | `backend/tests/test_services.py` | `test_model_client_errors` | Model client errors |
| UT-B-28 | `backend/tests/test_services.py` | `test_psi_values` | Psi values |
| UT-B-29 | `backend/tests/test_services.py` | `test_drift_monitor_stable_vs_shifted` | Drift monitor stable vs shifted |
| UT-B-30 | `backend/tests/test_services.py` | `test_dag_from_real_dvc_yaml` | Dag from real dvc yaml |
| UT-B-31 | `backend/tests/test_services.py` | `test_normalise` | Normalise |
| UT-B-32 | `backend/tests/test_services.py` | `test_new_bundle_resets_drift_and_publishes_model_metrics` | New bundle resets drift and publishes model metrics |
| UT-B-33 | `backend/tests/test_services.py` | `test_trigger_maps_runner_responses` | Trigger maps runner responses |
| UT-B-34 | `backend/tests/test_services.py` | `test_runner_status_never_raises` | Runner status never raises |
| UT-B-35 | `backend/tests/test_services.py` | `test_registry_versions_include_aliases_and_rollback` | Registry versions include aliases and rollback |
| UT-F-01 | `frontend/tests/test_ui.py` | `test_client_success` | Client success |
| UT-F-02 | `frontend/tests/test_ui.py` | `test_client_maps_validation_errors` | Client maps validation errors |
| UT-F-03 | `frontend/tests/test_ui.py` | `test_client_network_failure_is_friendly` | Client network failure is friendly |
| UT-F-04 | `frontend/tests/test_ui.py` | `test_client_non_json_error` | Client non json error |
| UT-F-05 | `frontend/tests/test_ui.py` | `test_dag_dot_colours` | Dag dot colours |
| UT-F-06 | `frontend/tests/test_ui.py` | `test_pages_render_without_errors` | Pages render without errors (parametrised) |
| UT-F-07 | `frontend/tests/test_ui.py` | `test_role_finder_existing_player_flow` | Role finder existing player flow |
| UT-F-08 | `frontend/tests/test_ui.py` | `test_role_finder_manual_flow` | Role finder manual flow |
| UT-F-09 | `frontend/tests/test_ui.py` | `test_compare_page_flow` | Compare page flow |
| UT-F-10 | `frontend/tests/test_ui.py` | `test_profile_shows_heatmap_and_timeline` | Profile shows heatmap and timeline |
| UT-F-11 | `frontend/tests/test_ui.py` | `test_client_drops_unset_filters` | Client drops unset filters |
| UT-F-12 | `frontend/tests/test_ui.py` | `test_keepy_widget_is_self_contained` | Mascot mini game needs no network and survives the HTML sanitiser |
| UT-F-13 | `frontend/tests/test_ui.py` | `test_move_scenes_are_self_contained` | Every role animation is inline SVG with CSS keyframes only, no script or external link |
| UT-F-14 | `frontend/tests/test_ui.py` | `test_search_result_titles_are_unique` | Search results get unique titles, so a click always selects the intended player-season |
| UT-P-01 | `pipelines/tests/test_event_stats.py` | `test_clock_to_minutes` | Clock to minutes |
| UT-P-02 | `pipelines/tests/test_event_stats.py` | `test_box_and_progressive_rules` | Box and progressive rules |
| UT-P-03 | `pipelines/tests/test_event_stats.py` | `test_match_end_uses_last_event` | Match end uses last event |
| UT-P-04 | `pipelines/tests/test_event_stats.py` | `test_position_minutes_handles_substitutions` | Position minutes handles substitutions |
| UT-P-05 | `pipelines/tests/test_event_stats.py` | `test_forward_counts` | Forward counts |
| UT-P-06 | `pipelines/tests/test_event_stats.py` | `test_defender_counts` | Defender counts |
| UT-P-07 | `pipelines/tests/test_event_stats.py` | `test_process_match_rows` | Process match rows |
| UT-P-08 | `pipelines/tests/test_extended_features.py` | `test_cells_and_zones_are_clamped` | Cells and zones are clamped |
| UT-P-09 | `pipelines/tests/test_extended_features.py` | `test_xt_grid_rewards_shooting_cells` | Xt grid rewards shooting cells |
| UT-P-10 | `pipelines/tests/test_extended_features.py` | `test_betweenness_of_a_chain` | Betweenness of a chain |
| UT-P-11 | `pipelines/tests/test_extended_features.py` | `test_pass_network_shares_sum_to_one` | Pass network shares sum to one |
| UT-P-12 | `pipelines/tests/test_extended_features.py` | `test_new_counters_from_events` | New counters from events |
| UT-P-13 | `pipelines/tests/test_extended_features.py` | `test_zone_features_shares_and_summaries` | Zone features shares and summaries |
| UT-P-14 | `pipelines/tests/test_extended_features.py` | `test_domain_lookup_and_n_jobs` | Domain lookup and n jobs |
| UT-P-15 | `pipelines/tests/test_extended_features.py` | `test_data_cards_flag_single_club_sources` | Data cards flag single club sources |
| UT-P-16 | `pipelines/tests/test_extended_features.py` | `test_domain_metrics_and_group_importance` | Domain metrics and group importance |
| UT-P-17 | `pipelines/tests/test_extended_features.py` | `test_calibrated_pipeline_and_serving_threads` | Calibrated pipeline and serving threads |
| UT-P-18 | `pipelines/tests/test_extended_features.py` | `test_champion_is_rescored_on_the_new_test_set` | Champion is rescored on the new test set |
| UT-P-19 | `pipelines/tests/test_extended_features.py` | `test_replay_inputs_use_real_rows_of_one_domain` | Replay inputs use real rows of one domain |
| UT-P-20 | `pipelines/tests/test_extended_features.py` | `test_gate_scores_champion_only_on_unseen_players` | Gate scores champion only on unseen players |
| UT-P-21 | `pipelines/tests/test_extended_features.py` | `test_oof_predictions_cover_every_player` | Oof predictions cover every player |
| UT-P-22 | `pipelines/tests/test_extended_features.py` | `test_model_card_contents_and_markdown` | Model card contents and markdown |
| UT-P-23 | `pipelines/tests/test_fetch_validate.py` | `test_resolve_competitions_by_name` | Resolve competitions by name |
| UT-P-24 | `pipelines/tests/test_fetch_validate.py` | `test_resolve_competitions_reports_candidates` | Resolve competitions reports candidates |
| UT-P-25 | `pipelines/tests/test_fetch_validate.py` | `test_build_manifest_sorted` | Build manifest sorted |
| UT-P-26 | `pipelines/tests/test_fetch_validate.py` | `test_prune_stale` | Prune stale |
| UT-P-27 | `pipelines/tests/test_fetch_validate.py` | `test_download_retries_and_skips` | Download retries and skips |
| UT-P-28 | `pipelines/tests/test_fetch_validate.py` | `test_download_404_not_retried` | Download 404 not retried |
| UT-P-29 | `pipelines/tests/test_fetch_validate.py` | `test_schema_checks_detect_problems` | Schema checks detect problems |
| UT-P-30 | `pipelines/tests/test_fetch_validate.py` | `test_validate_report` | Validate report |
| UT-P-31 | `pipelines/tests/test_model_training.py` | `test_expand_grid` | Expand grid |
| UT-P-32 | `pipelines/tests/test_model_training.py` | `test_unknown_family` | Unknown family |
| UT-P-33 | `pipelines/tests/test_model_training.py` | `test_selected_features_and_catalog` | Selected features and catalog |
| UT-P-34 | `pipelines/tests/test_model_training.py` | `test_predict_frame_outputs` | Predict frame outputs (parametrised) |
| UT-P-35 | `pipelines/tests/test_model_training.py` | `test_predict_frame_rejects_bad_input` | Predict frame rejects bad input |
| UT-P-36 | `pipelines/tests/test_model_training.py` | `test_occlusion_zero_at_reference` | Occlusion zero at reference |
| UT-P-37 | `pipelines/tests/test_model_training.py` | `test_saved_pyfunc_roundtrip` | Saved pyfunc roundtrip |
| UT-P-38 | `pipelines/tests/test_model_training.py` | `test_drift_reference_bins` | Drift reference bins |
| UT-P-39 | `pipelines/tests/test_model_training.py` | `test_role_profiles` | Role profiles |
| UT-P-40 | `pipelines/tests/test_model_training.py` | `test_evaluation_metrics_and_acceptance` | Evaluation metrics and acceptance |
| UT-P-41 | `pipelines/tests/test_model_training.py` | `test_decide_promotion` | Decide promotion (parametrised) |
| UT-P-42 | `pipelines/tests/test_model_training.py` | `test_parse_dirty_files_ignores_pipeline_outputs` | Parse dirty files ignores pipeline outputs |
| UT-P-43 | `pipelines/tests/test_model_training.py` | `test_dirty_files_keeps_leading_status_column` | A leading space on the first porcelain line survives the git call, so dvc.lock is ignored. |
| UT-P-44 | `pipelines/tests/test_ops.py` | `test_runner_success_and_log` | Runner success and log |
| UT-P-45 | `pipelines/tests/test_ops.py` | `test_runner_failure_is_recorded` | Runner failure is recorded |
| UT-P-46 | `pipelines/tests/test_ops.py` | `test_runner_api_busy_and_cooldown` | Runner api busy and cooldown |
| UT-P-47 | `pipelines/tests/test_ops.py` | `test_scoring_process_collector_reads_process_tree` | Scoring process collector reads process tree |
| UT-P-48 | `pipelines/tests/test_ops.py` | `test_reconcile` | Reconcile (parametrised) |
| UT-P-49 | `pipelines/tests/test_ops.py` | `test_ping_unreachable_and_command` | Ping unreachable and command |
| UT-P-50 | `pipelines/tests/test_ops.py` | `test_rollback_to_previous_and_back` | Rollback to previous and back |
| UT-P-51 | `pipelines/tests/test_ops.py` | `test_rollback_errors` | Rollback errors |
| UT-P-52 | `pipelines/tests/test_ops.py` | `test_register_skips_the_current_champion_run` | Register skips the current champion run |
| UT-P-53 | `pipelines/tests/test_ops.py` | `test_parse_junit` | Parse junit |
| UT-P-54 | `pipelines/tests/test_ops.py` | `test_drifted_inputs_shift_attacking_features_within_bounds` | Drifted inputs shift attacking features within bounds |
| UT-P-55 | `pipelines/tests/test_ops.py` | `test_summarize_latencies` | Summarize latencies |
| UT-P-56 | `pipelines/tests/test_ops.py` | `test_backend_api_and_load_test_with_mock_transport` | Backend api and load test with mock transport |
| UT-P-57 | `pipelines/tests/test_ops.py` | `test_committed_dashboards_are_up_to_date` | Committed dashboards are up to date |
| UT-P-58 | `pipelines/tests/test_ops.py` | `test_dashboard_layout` | Dashboard layout (parametrised) |
| UT-P-59 | `pipelines/tests/test_ops.py` | `test_monitoring_configuration` | Monitoring configuration |
| UT-P-60 | `pipelines/tests/test_ops.py` | `test_runner_without_cooldown_accepts_back_to_back_alerts` | Runner without cooldown accepts back to back alerts |
| UT-P-61 | `pipelines/tests/test_ops.py` | `test_republish_pushes_latest_record_per_stage` | After a Pushgateway restart the latest run of every stage is pushed again with its real finish time |
| UT-P-61 | `pipelines/tests/test_preprocess_features.py` | `test_chunk` | Chunk |
| UT-P-62 | `pipelines/tests/test_preprocess_features.py` | `test_parse_batch_reports_failures` | Parse batch reports failures |
| UT-P-63 | `pipelines/tests/test_preprocess_features.py` | `test_ray_run_matches_sequential` | Ray run matches sequential |
| UT-P-64 | `pipelines/tests/test_preprocess_features.py` | `test_role_lookup_rejects_duplicates` | Role lookup rejects duplicates |
| UT-P-65 | `pipelines/tests/test_preprocess_features.py` | `test_build_features_labels_and_per90` | Build features labels and per90 |
| UT-P-66 | `pipelines/tests/test_preprocess_features.py` | `test_build_features_unknown_position` | Build features unknown position |
| UT-P-67 | `pipelines/tests/test_preprocess_features.py` | `test_derived_features_handle_zero_attempts` | Derived features handle zero attempts |
| UT-P-68 | `pipelines/tests/test_preprocess_features.py` | `test_quality_checks` | Quality checks |
| UT-P-69 | `pipelines/tests/test_preprocess_features.py` | `test_group_split_has_no_player_overlap` | Group split has no player overlap |
| E2E-01 | `tests/e2e/test_user_flows.py` | `test_ui_is_up` | Ui is up |
| E2E-02 | `tests/e2e/test_user_flows.py` | `test_existing_player_flow` | Profile -> prediction with explanation -> similar players -> typical role sheet. |
| E2E-03 | `tests/e2e/test_user_flows.py` | `test_manual_stats_flow` | Typing in a player's statistics gives the same answer as picking the player. |
| E2E-04 | `tests/e2e/test_user_flows.py` | `test_bad_input_gets_clear_errors` | Bad input gets clear errors |
| E2E-05 | `tests/e2e/test_user_flows.py` | `test_predictions_reach_prometheus` | Predictions reach prometheus |
| E2E-06 | `tests/e2e/test_user_flows.py` | `test_prediction_latency_meets_acceptance` | Prediction latency meets acceptance |
| E2E-07 | `tests/e2e/test_user_flows.py` | `test_day6_views` | Heat map, timeline, comparison, filters and out-of-position insights on live data. |
| IT-01 | `tests/integration/test_stack.py` | `test_mlflow_registry_has_champion` | Mlflow registry has champion |
| IT-02 | `tests/integration/test_stack.py` | `test_model_server_invocation_contract` | Model server invocation contract |
| IT-03 | `tests/integration/test_stack.py` | `test_backend_serves_the_champion_version` | Backend serves the champion version |
| IT-04 | `tests/integration/test_stack.py` | `test_runner_reachable_through_backend` | Runner reachable through backend |
| IT-05 | `tests/integration/test_stack.py` | `test_prometheus_scrapes_every_target` | Prometheus scrapes every target |
| IT-06 | `tests/integration/test_stack.py` | `test_alert_rules_and_alertmanager_route` | Alert rules and alertmanager route |
| IT-07 | `tests/integration/test_stack.py` | `test_grafana_dashboards_are_provisioned` | Grafana dashboards are provisioned |
| IT-08 | `tests/integration/test_stack.py` | `test_model_server_follows_alias_switch` | A rollback moves the alias; model server and backend switch over, then switch back. |
