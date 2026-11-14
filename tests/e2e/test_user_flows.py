"""End-to-end tests: the user flows of the UI, executed through the running stack."""

from __future__ import annotations

import httpx
import pytest

from pipelines.tools.api import BackendApi
from pipelines.tools.load_test import run_load_test
from tests.conftest import Stack, wait_for

pytestmark = [pytest.mark.integration, pytest.mark.e2e]


def test_ui_is_up(stack: Stack, http: httpx.Client) -> None:
    assert http.get(f"{stack.frontend}/_stcore/health").text == "ok"


def test_existing_player_flow(stack: Stack, http: httpx.Client, player_key: str) -> None:
    """Profile -> prediction with explanation -> similar players -> typical role sheet."""
    profile = http.get(f"{stack.api}/players/{player_key}").json()
    features = http.get(f"{stack.api}/features").json()
    assert len(profile["features"]) == len(features) > 0
    prediction = http.get(f"{stack.api}/players/{player_key}/predict").json()
    assert prediction["actual_role"] == profile["player"]["role"]
    assert 0 < prediction["confidence"] <= 1 and prediction["explanation"]
    top_two = sorted(prediction["probabilities"], key=lambda p: -p["probability"])[:2]
    assert prediction["actual_role"] in {p["role"] for p in top_two}
    similar = http.get(f"{stack.api}/players/{player_key}/similar", params={"k": 5}).json()
    assert len(similar["results"]) == 5
    assert player_key not in {s["player_key"] for s in similar["results"]}
    sheet = http.get(f"{stack.api}/roles/{prediction['predicted_role']}/profile").json()
    assert sheet["count"] > 0 and sheet["features"]


def test_manual_stats_flow(stack: Stack, http: httpx.Client, player_key: str) -> None:
    """Typing in a player's statistics gives the same answer as picking the player."""
    profile = http.get(f"{stack.api}/players/{player_key}").json()
    stats = {f["feature"]: f["value"] for f in profile["features"]}
    manual = http.post(f"{stack.api}/predict", json={"stats": stats}).json()
    picked = http.get(f"{stack.api}/players/{player_key}/predict").json()
    assert manual["predicted_role"] == picked["predicted_role"]
    assert abs(manual["confidence"] - picked["confidence"]) < 1e-6


def test_bad_input_gets_clear_errors(stack: Stack, http: httpx.Client) -> None:
    missing = http.post(f"{stack.api}/predict", json={"stats": {"shots_p90": 1}})
    assert missing.status_code == 422 and missing.json()["error"]["details"]
    unknown = http.get(f"{stack.api}/players/999999-1-1")
    assert unknown.status_code == 404 and unknown.json()["error"]["message"]


def test_predictions_reach_prometheus(stack: Stack, http: httpx.Client,
                                      player_key: str) -> None:
    http.get(f"{stack.api}/players/{player_key}/predict")

    def counted() -> bool:
        result = http.get(f"{stack.prometheus}/api/v1/query",
                          params={"query": "sum(footballiq_predictions_total)"}).json()
        return float(result["data"]["result"][0]["value"][1]) > 0

    assert wait_for(counted, timeout=60)


def test_prediction_latency_meets_acceptance(stack: Stack) -> None:
    api = BackendApi(stack.api)
    try:
        summary = run_load_test(api, requests=100, concurrency=4, threshold_ms=1000)
    finally:
        api.close()
    assert summary["errors"] == 0, summary
    assert summary["p95_ms"] < 1000, summary


def test_day6_views(stack: Stack, http: httpx.Client, player_key: str) -> None:
    """Heat map, timeline, comparison, filters and out-of-position insights on live data."""
    heatmap = http.get(f"{stack.api}/players/{player_key}/heatmap").json()
    assert abs(sum(sum(row) for row in heatmap["shares"]) - 1) < 1e-3
    timeline = http.get(f"{stack.api}/players/{player_key}/timeline").json()
    assert timeline["seasons"] and timeline["seasons"][0]["probabilities"]
    other = http.get(f"{stack.api}/players/{player_key}/similar", params={"k": 1}).json()
    compare = http.get(f"{stack.api}/compare",
                       params={"a": player_key, "b": other["results"][0]["player_key"]})
    assert compare.status_code == 200 and compare.json()["differences"]
    assert http.get(f"{stack.api}/filters").json()["domains"]
    insights = http.get(f"{stack.api}/insights/misfits", params={"min_confidence": 0.5}).json()
    assert insights["count"] == len(insights["results"])
