"""Tests for operations code: pipeline runner, model-server metrics, rollback, CI gate,
drift simulation, load test, Grafana dashboards and monitoring configuration."""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

from pipelines import lint_test, register, rollback
from pipelines.runner.app import PipelineRunner, TriggerBody, create_app
from pipelines.serve import watch_and_serve as wss
from pipelines.tools import grafana_dashboards, load_test, simulate_drift
from pipelines.tools.api import BackendApi

REPO = Path(__file__).resolve().parents[2]
PY = sys.executable


# ----- pipeline runner ---------------------------------------------------------------------
def _runner(tmp_path: Path, code: str, cooldown: float = 0.0) -> PipelineRunner:
    return PipelineRunner(command=[PY, "-c", code], retrain_args=["--retrain"],
                          log_dir=tmp_path / "logs", cooldown_seconds=cooldown)


def test_runner_success_and_log(tmp_path: Path) -> None:
    runner = _runner(tmp_path, "import sys; print('stage output', sys.argv[1:])")
    record = runner.start(TriggerBody(reason="test", pipeline_run_id="r1", retrain=True))
    assert record.command[-1] == "--retrain"
    runner.wait(30)
    status = runner.status()
    assert status["running"] is False and status["history"][0]["status"] == "success"
    assert "stage output" in (tmp_path / "logs" / "r1.log").read_text()


def test_runner_failure_is_recorded(tmp_path: Path) -> None:
    runner = _runner(tmp_path, "raise SystemExit(3)")
    runner.start(TriggerBody(reason="fail"))
    runner.wait(30)
    last = runner.status()["history"][0]
    assert last["status"] == "failed" and last["exit_code"] == 3


def test_runner_refuses_retrain_on_dirty_tree(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    runner = PipelineRunner(command=[PY, "-c", f"open({str(marker)!r}, 'w')"],
                            retrain_args=[], log_dir=tmp_path / "logs", cooldown_seconds=0,
                            dirty_check=lambda: ["pipelines/train.py"])
    runner.start(TriggerBody(reason="drift", pipeline_run_id="d1", retrain=True))
    runner.wait(30)
    last = runner.status()["history"][0]
    assert last["status"] == "failed" and last["exit_code"] == 3
    assert not marker.exists()  # DVC never started, so no output was removed
    assert "pipelines/train.py" in (tmp_path / "logs" / "d1.log").read_text()
    runner.start(TriggerBody(reason="normal run is not checked", pipeline_run_id="d2"))
    runner.wait(30)
    assert marker.exists()


def test_runner_api_busy_and_cooldown(tmp_path: Path) -> None:
    runner = _runner(tmp_path, "import time; time.sleep(1.5)", cooldown=600)
    client = TestClient(create_app(runner))
    assert client.get("/health").json() == {"status": "ok"}
    first = client.post("/trigger", json={"reason": "manual", "pipeline_run_id": "a"})
    assert first.status_code == 202 and first.json()["pipeline_run_id"] == "a"
    assert client.post("/trigger", json={"reason": "again"}).status_code == 409
    assert client.get("/status").json()["running"] is True
    runner.wait(30)
    alert = client.post("/trigger", json={"reason": "drift", "source": "alert"})
    assert alert.status_code == 429 and int(alert.headers["Retry-After"]) > 0
    manual = client.post("/trigger", json={"reason": "manual is not throttled"})
    assert manual.status_code == 202
    runner.wait(30)
    assert client.post("/trigger", json={"reason": "x", "bogus": 1}).status_code == 422
    assert "footballiq_runner_runs_total" in client.get("/metrics").text


# ----- model server supervisor -------------------------------------------------------------
def test_scoring_process_collector_reads_process_tree() -> None:
    supervisor = wss.ServerSupervisor("m", "champion", port=1, workers=1)
    supervisor.process = subprocess.Popen([PY, "-c", "import time; time.sleep(30)"])
    try:
        metrics = {m.name: m.samples[0].value
                   for m in wss.ScoringProcessCollector(supervisor).collect()}
        assert metrics["footballiq_model_server_processes"] == 1
        assert metrics["footballiq_model_server_resident_memory_bytes"] > 0
    finally:
        supervisor.stop()
    empty = {m.name: m.samples[0].value for m in wss.ScoringProcessCollector(supervisor).collect()}
    assert empty["footballiq_model_server_processes"] == 0


class _FakeSupervisor:
    def __init__(self, version: str | None, crashed: bool = False) -> None:
        self.version, self._crashed, self.calls = version, crashed, []

    def crashed(self) -> bool:
        return self._crashed

    def stop(self) -> None:
        self.calls.append("stop")

    def start(self, version: str, reason: str = "deploy") -> None:
        self.calls.append(f"start {version} {reason}")


@pytest.mark.parametrize(("current", "crashed", "target", "expected"), [
    (None, False, "1", ["stop", "start 1 deploy"]),
    ("1", False, "1", []),
    ("1", False, "2", ["stop", "start 2 deploy"]),
    ("1", True, "1", ["stop", "start 1 crash"]),
    ("1", False, None, []),
])
def test_reconcile(current, crashed, target, expected) -> None:
    supervisor = _FakeSupervisor(current, crashed)
    wss.reconcile(supervisor, target)  # type: ignore[arg-type]
    assert supervisor.calls == expected


def test_ping_unreachable_and_command() -> None:
    assert wss.ping(1, timeout=0.2) is None
    cmd = wss.ServerSupervisor("footballiq", "champion", 5001, 2).command("7")
    assert "models:/footballiq/7" in cmd and cmd[cmd.index("--workers") + 1] == "2"


# ----- rollback and registry gate ----------------------------------------------------------
class _FakeRegistry:
    def __init__(self, aliases: dict[str, str], versions: list[str]) -> None:
        self.aliases, self.versions = dict(aliases), versions

    def get_model_version_by_alias(self, name: str, alias: str) -> Any:
        if alias not in self.aliases:
            raise MlflowException("no alias")
        return SimpleNamespace(version=self.aliases[alias])

    def get_model_version(self, name: str, version: str) -> Any:
        if version not in self.versions:
            raise MlflowException("missing")
        return SimpleNamespace(version=version)

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases[alias] = str(version)


def test_rollback_to_previous_and_back() -> None:
    reg = _FakeRegistry({"champion": "2", "previous": "1"}, ["1", "2"])
    assert rollback.rollback(reg, "m", "champion", "previous", None) == ("2", "1")
    assert reg.aliases == {"champion": "1", "previous": "2"}
    assert rollback.rollback(reg, "m", "champion", "previous", None) == ("1", "2")


def test_rollback_errors() -> None:
    reg = _FakeRegistry({"champion": "1"}, ["1"])
    with pytest.raises(rollback.RollbackError, match="previous"):
        rollback.rollback(reg, "m", "champion", "previous", None)
    with pytest.raises(rollback.RollbackError, match="does not exist"):
        rollback.rollback(reg, "m", "champion", "previous", 9)
    with pytest.raises(rollback.RollbackError, match="already"):
        rollback.rollback(reg, "m", "champion", "previous", 1)


def test_register_skips_the_current_champion_run() -> None:
    assert register.decide_promotion(0.9, True, 0.8, 0.0, already_champion=True)[:2] == (
        False, False)


# ----- CI gate -----------------------------------------------------------------------------
def test_parse_junit(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text('<testsuites><testsuite name="pytest" tests="10" failures="1" errors="0" '
                      'skipped="2"/></testsuites>')
    assert lint_test.parse_junit(report) == {"tests": 10, "failures": 1, "errors": 0,
                                             "skipped": 2, "passed": 7}


# ----- drift simulation and load test ------------------------------------------------------
FEATURES = [
    {"feature": "shots_p90", "group": "attacking", "min": 0, "max": 15,
     "typical_low": 0.1, "typical_high": 4.0},
    {"feature": "tackles_p90", "group": "defending", "min": 0, "max": 20,
     "typical_low": 0.2, "typical_high": 4.5},
]


def test_drifted_inputs_shift_attacking_features_within_bounds() -> None:
    rows = simulate_drift.drifted_inputs(FEATURES, 200, 3.0, random.Random(1))
    shots = [r["shots_p90"] for r in rows]
    tackles = [r["tackles_p90"] for r in rows]
    assert max(shots) <= 15 and min(shots) >= 0.3 - 1e-9
    assert sum(shots) / len(shots) > 2 * sum(tackles) / len(tackles)
    assert rows == simulate_drift.drifted_inputs(FEATURES, 200, 3.0, random.Random(1))


def test_summarize_latencies() -> None:
    summary = load_test.summarize([0.01] * 95 + [0.5] * 5, errors=0, elapsed_s=2.0,
                                  threshold_ms=300)
    assert summary["requests"] == 100 and summary["throughput_rps"] == 50.0
    assert summary["p50_ms"] == 10.0 and summary["passed"] is True
    failed = load_test.summarize([], errors=3, elapsed_s=1.0, threshold_ms=300)
    assert failed["passed"] is False and failed["error_rate"] == 1.0


def _fake_backend(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/players"):
        return httpx.Response(200, json={"results": [{"player_key": f"{i}-2-27"}
                                                     for i in range(5)]})
    if path.endswith("/predict"):
        return httpx.Response(200, json={"predicted_role": "CB"})
    if "/players/" in path:
        return httpx.Response(200, json={"features": [{"feature": "shots_p90", "value": 1}]})
    return httpx.Response(404, json={})


def test_backend_api_and_load_test_with_mock_transport() -> None:
    api = BackendApi("http://api/api/v1", transport=httpx.MockTransport(_fake_backend))
    keys = api.player_keys(3)
    assert len(keys) == 3 and keys == api.player_keys(3)
    assert api.player_stats(keys[0]) == {"shots_p90": 1.0}
    summary = load_test.run_load_test(api, requests=20, concurrency=4, threshold_ms=1000,
                                      players=4)
    assert summary["requests"] == 20 and summary["errors"] == 0 and summary["passed"]


# ----- Grafana dashboards and monitoring configuration -------------------------------------
def test_committed_dashboards_are_up_to_date() -> None:
    out = REPO / "monitoring" / "grafana" / "dashboards"
    assert grafana_dashboards.main(["--check", "--out", str(out)]) == 0


@pytest.mark.parametrize("name", list(grafana_dashboards.DASHBOARDS))
def test_dashboard_layout(name: str) -> None:
    board = grafana_dashboards.DASHBOARDS[name]()
    ids = [p["id"] for p in board["panels"]]
    assert len(ids) == len(set(ids))
    for panel in board["panels"]:
        pos = panel["gridPos"]
        assert pos["x"] + pos["w"] <= 24 and panel["targets"]
        assert all(t["expr"] and t["datasource"]["uid"] == "prometheus"
                   for t in panel["targets"])


def test_monitoring_configuration() -> None:
    mon = REPO / "monitoring"
    prom = yaml.safe_load((mon / "prometheus" / "prometheus.yml").read_text())
    jobs = {job["job_name"] for job in prom["scrape_configs"]}
    assert {"backend", "frontend", "model-server", "pipeline-runner", "mlflow",
            "pushgateway"} <= jobs
    rules = yaml.safe_load((mon / "prometheus" / "alerts.yml").read_text())
    alerts = {r["alert"]: r for g in rules["groups"] for r in g["rules"]}
    assert {"HighErrorRate", "HighLatencyP95", "TargetDown", "FeatureDriftHigh",
            "PipelineStageFailed"} <= set(alerts)
    assert alerts["FeatureDriftHigh"]["labels"]["action"] == "retrain"
    am = yaml.safe_load((mon / "alertmanager" / "alertmanager.yml").read_text())
    assert am["receivers"][0]["webhook_configs"][0]["url"].endswith("/api/v1/alerts")


def test_runner_without_cooldown_accepts_back_to_back_alerts(tmp_path: Path) -> None:
    runner = _runner(tmp_path, "pass")
    runner.start(TriggerBody(source="alert"))
    runner.wait(30)
    assert runner.cooldown_remaining() == 0.0
    runner.start(TriggerBody(source="alert"))
    runner.wait(30)
    assert [r["source"] for r in runner.status()["history"]] == ["alert", "alert"]


def test_republish_pushes_latest_record_per_stage(tmp_path, monkeypatch) -> None:
    """After a Pushgateway restart the last run of every stage is pushed again, with its time."""
    import json

    from pipelines.tools import republish_metrics as tool

    history = tmp_path / "pipeline_history.jsonl"
    rows = [{"stage": "train", "status": "failed", "finished_at": "2026-11-14T10:00:00+00:00"},
            {"stage": "fetch", "status": "success", "finished_at": "2026-11-14T09:00:00+00:00"},
            {"stage": "train", "status": "success", "finished_at": "2026-11-14T11:00:00+00:00"}]
    history.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    pushed, real_push = [], tool.push_record
    monkeypatch.setattr(tool, "push_record", lambda record: pushed.append(record) or True)
    assert tool.republish_latest(history) == 2
    assert {r["stage"]: r["status"] for r in pushed} == {"train": "success", "fetch": "success"}
    assert tool.finished_ts(rows[2]) == 1_794_654_000.0      # 2026-11-14 11:00 UTC
    assert tool.republish_latest(tmp_path / "missing.jsonl") == 0
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)
    assert real_push(rows[0]) is False                        # no Pushgateway configured
