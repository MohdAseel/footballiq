"""API tests: every endpoint, happy paths and error paths (status codes and messages)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from backend.tests.conftest import FEATURES, FakeModelClient, FakePipeline, make_services

API = "/api/v1"


def test_health_and_ready(client: TestClient) -> None:
    assert client.get(f"{API}/health").json()["status"] == "ok"
    ready = client.get(f"{API}/ready").json()
    assert ready["ready"] is True
    assert ready["checks"] == {"bundle_loaded": True, "model_server": True}


def test_search_players_accent_insensitive(client: TestClient) -> None:
    body = client.get(f"{API}/players", params={"query": "player ocf", "limit": 5}).json()
    assert body["count"] == 5
    assert all(r["role"] == "CF" for r in body["results"])
    minutes = [r["minutes"] for r in body["results"]]
    assert minutes == sorted(minutes, reverse=True)


def test_search_players_validation(client: TestClient) -> None:
    response = client.get(f"{API}/players", params={"limit": 0})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_player_profile(client: TestClient) -> None:
    body = client.get(f"{API}/players/1000-2-27").json()
    assert body["player"]["role"] == "CB"
    assert len(body["features"]) == len(FEATURES)
    assert all(0 <= f["percentile_all"] <= 100 for f in body["features"])
    assert body["role_minutes"] == {"CB": 900.0}


def test_player_not_found_and_bad_key(client: TestClient) -> None:
    missing = client.get(f"{API}/players/9-9-9")
    assert missing.status_code == 404
    assert "not found" in missing.json()["error"]["message"]
    assert client.get(f"{API}/players/abc").status_code == 422


def test_predict_existing_player(client: TestClient) -> None:
    body = client.get(f"{API}/players/7000-2-27/predict").json()
    assert body["actual_role"] == "CF" and body["predicted_role"] == "CF"
    assert body["role_label"] == "Centre-Forward"
    assert len(body["explanation"]) == 8
    assert body["probabilities"][0]["role"] == "CF"
    metrics = client.get("/metrics").text
    assert 'footballiq_known_player_predictions_total{correct="true"}' in metrics


def test_predict_manual(client: TestClient, valid_stats: dict) -> None:
    response = client.post(f"{API}/predict", json={"stats": valid_stats, "player_name": "Me"})
    assert response.status_code == 200
    body = response.json()
    assert body["player_name"] == "Me" and body["model_version"] == "local"
    assert {e["direction"] for e in body["explanation"]} <= {"supports", "opposes"}
    assert all(a["probability"] >= 0.05 for a in body["alternatives"])


def test_predict_rejects_out_of_range_missing_and_extra(client: TestClient,
                                                        valid_stats: dict) -> None:
    bad = dict(valid_stats, pass_completion=1.5)
    response = client.post(f"{API}/predict", json={"stats": bad})
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["field"].endswith("pass_completion")
    missing = {k: v for k, v in valid_stats.items() if k != "avg_x"}
    assert client.post(f"{API}/predict", json={"stats": missing}).status_code == 422
    extra = dict(valid_stats, height=190)
    assert client.post(f"{API}/predict", json={"stats": extra}).status_code == 422
    assert client.post(f"{API}/predict", content="not json").status_code == 422


def test_similar_players(client: TestClient) -> None:
    body = client.get(f"{API}/players/1000-2-27/similar", params={"k": 5}).json()
    assert len(body["results"]) == 5
    assert all(r["player_key"] != "1000-2-27" for r in body["results"])
    same = client.get(f"{API}/players/1000-2-27/similar",
                      params={"k": 50, "same_role": True}).json()
    assert {r["role"] for r in same["results"]} == {"CB"} and len(same["results"]) == 11
    assert client.get(f"{API}/players/1000-2-27/similar", params={"k": 51}).status_code == 422


def test_features_roles_and_profiles(client: TestClient) -> None:
    features = client.get(f"{API}/features").json()
    assert len(features) == len(FEATURES)
    assert all(f["min"] <= f["default"] <= f["max"] for f in features)
    roles = client.get(f"{API}/roles").json()
    assert {r["role"] for r in roles} == {"AM", "CB", "CF", "CM", "DM", "FB", "W"}
    profile = client.get(f"{API}/roles/cf/profile").json()
    assert profile["role"] == "CF" and profile["count"] == 14   # 12 + 2 tournament seasons
    assert client.get(f"{API}/roles/XX/profile").status_code == 404


def test_model_endpoints_and_rollback(client: TestClient) -> None:
    info = client.get(f"{API}/model/info").json()
    assert info["version"] == "local" and info["family"] == "logreg"
    versions = client.get(f"{API}/models/versions").json()
    assert [v["version"] for v in versions] == ["2", "1"]
    ok = client.post(f"{API}/models/rollback", json={"version": 1})
    assert ok.status_code == 200 and ok.json()["new_champion"] == "1"
    again = client.post(f"{API}/models/rollback", json={"version": 1})
    assert again.status_code == 400
    assert client.post(f"{API}/models/rollback", json={"version": 0}).status_code == 422


def test_pipeline_endpoints(client: TestClient) -> None:
    assert client.get(f"{API}/pipeline/dag").json()["edges"][0]["target"] == "train"
    failed = client.get(f"{API}/pipeline/runs", params={"status": "failed"}).json()
    assert failed["count"] == 1 and failed["runs"][0]["error"].startswith("RuntimeError")
    assert client.get(f"{API}/pipeline/runs", params={"status": "bogus"}).status_code == 422
    assert client.get(f"{API}/pipeline/stages").json()[0]["stage"] == "train"
    response = client.post(f"{API}/pipeline/trigger", json={"reason": "test"})
    assert response.status_code == 503


def test_alert_webhook_triggers_retraining(bundle_dir) -> None:
    pipeline = FakePipeline(runner=True)
    services = make_services(bundle_dir, pipeline=pipeline)
    with TestClient(create_app(services.settings, services)) as client:
        payload = {"status": "firing", "alerts": [
            {"status": "firing", "labels": {"alertname": "FeatureDriftHigh", "action": "retrain"}},
            {"status": "resolved", "labels": {"alertname": "HighLatency"}},
        ]}
        body = client.post(f"{API}/alerts", json=payload).json()
        assert body == {"received": 2, "retrain_triggered": True,
                        "message": "Pipeline run started."}
        assert pipeline.triggered == [("alert: FeatureDriftHigh", True, "alert")]
        assert client.post(f"{API}/pipeline/trigger", json={"reason": ""}).status_code == 422
        manual = client.post(f"{API}/pipeline/trigger", json={"reason": "new data",
                                                                "retrain": True})
        assert manual.status_code == 202 and manual.json()["accepted"] is True
        assert pipeline.triggered[-1] == ("new data", True, "manual")
        status = client.get(f"{API}/pipeline/runner").json()
        assert status["available"] is True and status["current"]["status"] == "running"


def test_alert_webhook_survives_missing_runner(client: TestClient) -> None:
    payload = {"status": "firing", "alerts": [
        {"status": "firing", "labels": {"alertname": "FeatureDriftHigh", "action": "retrain"}}]}
    body = client.post(f"{API}/alerts", json=payload).json()
    assert body["retrain_triggered"] is False and "not enabled" in body["message"]
    assert client.get(f"{API}/pipeline/runner").json()["available"] is False


def test_drift_report_becomes_ready(client: TestClient, valid_stats: dict) -> None:
    assert client.get(f"{API}/monitoring/drift").json()["ready"] is False
    for _ in range(5):
        client.post(f"{API}/predict", json={"stats": valid_stats})
    report = client.get(f"{API}/monitoring/drift").json()
    assert report["ready"] is True and report["window_size"] == 5
    assert report["max_psi"] > report["threshold"]   # 5 identical forward inputs = drift
    assert "avg_x" in report["drifted_features"]


def test_model_server_down_returns_503(bundle_dir, valid_stats: dict) -> None:
    services = make_services(bundle_dir, model=FakeModelClient(available=False))
    with TestClient(create_app(services.settings, services)) as client:
        response = client.post(f"{API}/predict", json={"stats": valid_stats})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "model_unavailable"
        assert client.get(f"{API}/ready").json()["ready"] is False


def test_no_bundle_returns_503(bundle_dir, tmp_path) -> None:
    services = make_services(tmp_path)          # empty folder: bundle cannot load
    with TestClient(create_app(services.settings, services)) as client:
        response = client.get(f"{API}/players", params={"query": "x"})
        assert response.status_code == 503
        ready = client.get(f"{API}/ready").json()
        assert ready["checks"]["bundle_loaded"] is False
        assert "missing" in ready["detail"]["bundle_error"]


def test_metrics_endpoint(client: TestClient) -> None:
    client.get(f"{API}/health")
    text = client.get("/metrics").text
    assert 'footballiq_http_requests_total{method="GET",route="/api/v1/health",status="200"}' \
        in text
    assert "footballiq_bundle_loaded 1.0" in text


def test_search_and_similar_filters(client: TestClient) -> None:
    body = client.get(f"{API}/players", params={"query": "", "domain": "tournament",
                                                "limit": 50}).json()
    assert body["count"] == 2 and all(r["season_name"] == "2022" for r in body["results"])
    similar = client.get(f"{API}/players/1000-2-27/similar",
                         params={"k": 5, "competition": "FIFA World Cup"}).json()
    assert {r["competition_name"] for r in similar["results"]} == {"FIFA World Cup"}
    options = client.get(f"{API}/filters").json()
    assert options["domains"] == ["club_full", "tournament"]
    assert "FIFA World Cup" in options["competitions"]


def test_heatmap_grid(client: TestClient) -> None:
    body = client.get(f"{API}/players/1000-2-27/heatmap").json()
    assert body["bands"] == 6 and body["lanes"] == 3
    assert len(body["shares"]) == 6 and all(len(row) == 3 for row in body["shares"])
    assert abs(sum(sum(row) for row in body["shares"]) - 1) < 1e-6
    assert client.get(f"{API}/players/9-9-9/heatmap").status_code == 404


def test_timeline_has_every_season(client: TestClient) -> None:
    body = client.get(f"{API}/players/7000-2-27/timeline").json()
    assert body["player_id"] == 7000 and len(body["seasons"]) == 2
    assert body["seasons"][0]["probabilities"][0]["role"] == "CF"


def test_compare_two_players(client: TestClient) -> None:
    body = client.get(f"{API}/compare", params={"a": "1000-2-27", "b": "7000-2-27"}).json()
    assert body["a"]["player"]["role"] == "CB" and body["b"]["player"]["role"] == "CF"
    assert len(body["differences"]) == 8 and 0 <= body["similarity"] <= 100
    assert body["probabilities_b"][0]["role"] == "CF"
    same = client.get(f"{API}/compare", params={"a": "1000-2-27", "b": "1000-2-27"})
    assert same.status_code == 400
    bad = client.get(f"{API}/compare", params={"a": "x", "b": "7000-2-27"})
    assert bad.status_code == 422


def test_misfits_lists_out_of_position_players(client: TestClient) -> None:
    body = client.get(f"{API}/insights/misfits", params={"min_confidence": 0.75}).json()
    assert body["count"] == 1
    assert body["results"][0]["player_key"] == "1000-2-27"
    assert body["results"][0]["predicted_role"] == "DM"
    none = client.get(f"{API}/insights/misfits", params={"competition": "FIFA World Cup"})
    assert none.json()["count"] == 0
    assert client.get(f"{API}/insights/misfits",
                      params={"min_confidence": 2}).status_code == 422


def test_model_card(client: TestClient) -> None:
    body = client.get(f"{API}/models/2/card").json()
    assert body["version"] == "2" and body["limitations"] == ["synthetic"]
    assert client.get(f"{API}/models/1/card").status_code == 404
