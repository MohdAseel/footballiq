"""A fake backend HTTP server so UI pages can be rendered end-to-end without the real stack."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import pytest

ROLES = [{"role": r, "label": label, "description": f"{label} description", "count": 10}
         for r, label in [("CB", "Centre-Back"), ("CF", "Centre-Forward")]]
FEATURES = [{"feature": f, "label": f.title(), "group": g, "description": "d", "min": 0.0,
             "max": 120.0 if f == "avg_x" else 1.0, "default": 0.5, "typical_low": 0.1,
             "typical_high": 0.9}
            for f, g in [("avg_x", "spatial"), ("pass_completion", "passing")]]
PLAYER = {"player_key": "1-2-27", "player_name": "Test Player", "team_name": "Team",
          "competition_name": "Premier League", "season_name": "2015/2016", "minutes": 900.0,
          "matches": 10, "role": "CB", "role_label": "Centre-Back"}
FEATURE_VALUES = [{"feature": f, "label": f.title(), "group": "attacking", "value": 1.0,
                   "percentile_all": 50.0, "percentile_role": 60.0, "role_median": 0.8,
                   "description": "d"}
                  for f in ["npxg_p90", "shots_p90", "tackles_p90", "crosses_p90"]]
PREDICTION = {"predicted_role": "CB", "role_label": "Centre-Back", "role_description": "desc",
              "confidence": 0.8, "alternatives": [{"role": "CF", "label": "Centre-Forward",
                                                   "probability": 0.2}],
              "probabilities": [{"role": "CB", "label": "Centre-Back", "probability": 0.8},
                                {"role": "CF", "label": "Centre-Forward", "probability": 0.2}],
              "explanation": [{"feature": "avg_x", "label": "Depth", "group": "spatial",
                               "value": 20.0, "contribution": 0.4, "direction": "supports",
                               "role_median": 22.0, "description": "d"}],
              "explanation_method": "linear", "model_version": "3", "player_key": "1-2-27",
              "player_name": "Test Player", "actual_role": "CB"}

OTHER = dict(PLAYER, player_key="2-2-27", player_name="Other Player", role="CF",
             role_label="Centre-Forward")
PROBS = [{"role": "CB", "label": "Centre-Back", "probability": 0.8},
         {"role": "CF", "label": "Centre-Forward", "probability": 0.2}]
PROFILE = {"player": PLAYER, "primary_position": "Center Back", "role_share": 1.0,
           "role_minutes": {"CB": 900.0}, "features": FEATURE_VALUES}

ROUTES = {
    "/api/v1/ready": {"ready": True, "checks": {}, "detail": {}},
    "/api/v1/features": FEATURES,
    "/api/v1/roles": ROLES,
    "/api/v1/roles/CB/profile": {"role": "CB", "label": "Centre-Back", "description": "d",
                                 "count": 10, "features": [
                                     {"feature": "avg_x", "label": "Depth", "group": "spatial",
                                      "median": 20.0, "p25": 15.0, "p75": 25.0,
                                      "description": "d"}]},
    "/api/v1/roles/CF/profile": {"role": "CF", "label": "Centre-Forward", "description": "d",
                                 "count": 10, "features": [
                                     {"feature": "avg_x", "label": "Depth", "group": "spatial",
                                      "median": 90.0, "p25": 85.0, "p75": 95.0,
                                      "description": "d"}]},
    "/api/v1/players": {"query": "x", "count": 2, "results": [PLAYER, OTHER]},
    "/api/v1/players/1-2-27": {"player": PLAYER, "primary_position": "Center Back",
                               "role_share": 1.0, "role_minutes": {"CB": 900.0},
                               "features": FEATURE_VALUES},
    "/api/v1/players/1-2-27/predict": PREDICTION,
    "/api/v1/players/1-2-27/heatmap": {"player": PLAYER, "bands": 6, "lanes": 3,
                                       "band_length_yards": 20.0, "lane_width_yards": 26.67,
                                       "shares": [[1 / 18] * 3 for _ in range(6)]},
    "/api/v1/players/1-2-27/timeline": {"player_id": 1, "player_name": "Test Player",
                                        "seasons": [dict(PLAYER, predicted_role="CB",
                                                         probabilities=PROBS),
                                                    dict(PLAYER, season_name="2016/2017",
                                                         predicted_role="CB",
                                                         probabilities=PROBS)]},
    "/api/v1/compare": {"a": PROFILE, "b": dict(PROFILE, player=OTHER),
                        "probabilities_a": PROBS, "probabilities_b": PROBS[::-1],
                        "differences": [{"feature": "npxg_p90", "label": "Npxg",
                                         "group": "attacking", "value_a": 0.1,
                                         "value_b": 0.6, "difference_sd": -1.5}],
                        "similarity": 61.0},
    "/api/v1/filters": {"domains": ["club_full", "tournament"],
                        "competitions": ["Premier League"], "seasons": ["2015/2016"]},
    "/api/v1/insights/misfits": {"competition": None, "min_confidence": 0.7, "count": 1,
                                 "results": [dict(PLAYER, predicted_role="DM",
                                                  predicted_label="Defensive Midfielder",
                                                  confidence=0.82)]},
    "/api/v1/models/3/card": {"version": "3", "model": {"family": "logreg", "features": 46},
                              "data": {"player_seasons": 3075},
                              "metrics": {"test_macro_f1": 0.81, "per_domain": {
                                  "tournament": {"rows": 10, "accuracy": 0.8,
                                                 "macro_f1": 0.7, "top2_accuracy": 0.9}}},
                              "limitations": ["Men only"], "biases": ["One provider"]},
    "/api/v1/players/1-2-27/similar": {"player_key": "1-2-27", "same_role": False,
                                       "results": [dict(PLAYER, similarity=90.0)]},
    "/api/v1/model/info": {"model_name": "m", "alias": "champion", "version": "3",
                           "run_id": "r", "family": "logreg", "git_commit": "abcdef12",
                           "metrics": {"macro_f1": 0.8}, "loaded_at": None,
                           "bundle_source": "x"},
    "/api/v1/models/versions": [{"version": "3", "aliases": ["champion"], "status": "READY",
                                 "created_at": None, "run_id": "r", "tags": {}}],
    "/api/v1/pipeline/dag": {"nodes": [{"id": "fetch", "status": "success"},
                                       {"id": "train", "status": "failed"}],
                             "edges": [{"source": "fetch", "target": "train"}]},
    "/api/v1/pipeline/stages": [{"stage": "preprocess", "last_status": "success",
                                 "last_run_at": None, "last_duration_s": 24.0, "successes": 3,
                                 "failures": 1, "last_error": None,
                                 "metrics": {"ray_events_per_s": 380000.0}}],
    "/api/v1/pipeline/runs": {"count": 1, "runs": [{
        "run_id": "a", "stage": "train", "status": "failed", "pipeline_run_id": "p",
        "started_at": None, "finished_at": None, "duration_s": 3.0, "git_commit": "c",
        "host_os": "linux", "metrics": {}, "error": "RuntimeError: boom"}]},
    "/api/v1/monitoring/drift": {"window_size": 3, "min_samples": 30, "threshold": 0.2,
                                 "ready": False, "max_psi": None, "drifted_features": [],
                                 "psi": {}},
    "/api/v1/pipeline/runner": {"available": True, "message": None, "running": True,
                                "cooldown_remaining_s": 0.0,
                                "current": {"pipeline_run_id": "api-1", "reason": "manual",
                                            "source": "manual", "retrain": True,
                                            "status": "running", "started_at": None},
                                "history": [{"pipeline_run_id": "alert-1",
                                             "reason": "alert: FeatureDriftHigh",
                                             "source": "alert", "retrain": True,
                                             "status": "success", "started_at": None,
                                             "finished_at": None, "duration_s": 120.0,
                                             "exit_code": 0}]},
}


class _Handler(BaseHTTPRequestHandler):
    """Serves canned JSON for known paths and a 404 error body otherwise."""

    def _send(self, status: int, body: object) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path = urlparse(self.path).path
        if path in ROUTES:
            self._send(200, ROUTES[path])
        else:
            self._send(404, {"error": {"code": "not_found", "message": "Not found"}})

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        self._send(200, PREDICTION)

    def log_message(self, *args: object) -> None:
        """Silence request logging."""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def fake_backend() -> str:
    """Start the fake backend and return its API base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api/v1"
    server.shutdown()


@pytest.fixture(scope="session", autouse=True)
def _ui_env(fake_backend: str) -> None:
    """Point the UI at the fake backend and a free metrics port."""
    mp = pytest.MonkeyPatch()
    mp.setenv("API_BASE_URL", fake_backend)
    mp.setenv("FRONTEND_METRICS_PORT", str(_free_port()))
    yield
    mp.undo()
