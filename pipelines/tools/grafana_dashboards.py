"""Grafana dashboards as code.

Builds the three provisioned dashboards (service health, model and drift, pipeline) and writes
them as JSON into ``monitoring/grafana/dashboards``. The JSON files are committed; this module
keeps them consistent and reviewable.

Usage::

    python -m pipelines.tools.grafana_dashboards            # write the JSON files
    python -m pipelines.tools.grafana_dashboards --check    # exit 1 if the files are stale
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import count
from pathlib import Path
from typing import Any

from pipelines.common.logging_utils import get_logger

logger = get_logger(__name__)

DATASOURCE = {"type": "prometheus", "uid": "prometheus"}
DEFAULT_DIR = Path("monitoring/grafana/dashboards")
SERVICES = "backend|frontend|model-server|pipeline-runner|mlflow|prometheus|grafana|" \
           "alertmanager|pushgateway"

Panel = dict[str, Any]


def thresholds(*steps: tuple[str, float | None]) -> dict[str, Any]:
    """Absolute threshold steps, e.g. ``("green", None), ("red", 0.2)``."""
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for c, v in steps]}


def value_map(mapping: dict[str, tuple[str, str]]) -> list[dict[str, Any]]:
    """Value mappings ``{"1": ("UP", "green")}`` -> Grafana mapping list."""
    return [{"type": "value", "options": {
        k: {"text": text, "color": color, "index": i}
        for i, (k, (text, color)) in enumerate(mapping.items())}}]


GREEN = thresholds(("green", None))
UP_DOWN = value_map({"1": ("UP", "green"), "0": ("DOWN", "red")})
OK_FAILED = value_map({"1": ("OK", "green"), "0": ("FAILED", "red")})


class DashboardBuilder:
    """Collects panels with automatic ids and a running layout cursor."""

    def __init__(self, uid: str, title: str, description: str) -> None:
        """Start an empty dashboard."""
        self.uid, self.title, self.description = uid, title, description
        self.panels: list[Panel] = []
        self._ids = count(1)
        self.x = self.y = self._row_h = 0

    def _place(self, w: int, h: int) -> dict[str, int]:
        """Next grid position (24 columns); wraps to a new row when full."""
        if self.x + w > 24:
            self.x, self.y, self._row_h = 0, self.y + self._row_h, 0
        pos = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.x += w
        self._row_h = max(self._row_h, h)
        return pos

    def newline(self) -> None:
        """Start the next panel on a new row."""
        if self.x:
            self.x, self.y, self._row_h = 0, self.y + self._row_h, 0

    def add(self, kind: str, title: str, targets: list[dict[str, Any]], w: int, h: int,
            description: str = "", unit: str | None = None, decimals: int | None = None,
            steps: dict[str, Any] | None = None, mappings: list[dict[str, Any]] | None = None,
            minimum: float | None = None, maximum: float | None = None,
            options: dict[str, Any] | None = None,
            custom: dict[str, Any] | None = None, no_value: str | None = None) -> Panel:
        """Append a panel of type ``kind`` (timeseries, stat, bargauge)."""
        defaults: dict[str, Any] = {"thresholds": steps or GREEN, "mappings": mappings or []}
        if kind == "timeseries":
            defaults["color"] = {"mode": "palette-classic"}
            defaults["custom"] = {"lineWidth": 2, "fillOpacity": 10, "showPoints": "never",
                                  "spanNulls": True, **(custom or {})}
        else:
            defaults["color"] = {"mode": "thresholds"}
        for key, value in (("unit", unit), ("decimals", decimals), ("min", minimum),
                           ("max", maximum), ("noValue", no_value)):
            if value is not None:
                defaults[key] = value
        refs = iter("ABCDEFGH")
        panel = {
            "id": next(self._ids), "type": kind, "title": title, "description": description,
            "datasource": DATASOURCE, "gridPos": self._place(w, h),
            "targets": [{**t, "refId": next(refs), "datasource": DATASOURCE} for t in targets],
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {**default_options(kind), **(options or {})},
        }
        self.panels.append(panel)
        return panel

    def build(self) -> dict[str, Any]:
        """Final dashboard model."""
        return {
            "uid": self.uid, "title": self.title, "description": self.description,
            "tags": ["footballiq"], "timezone": "browser", "editable": False,
            "graphTooltip": 1, "refresh": "10s", "schemaVersion": 39, "version": 1,
            "time": {"from": "now-1h", "to": "now"},
            "timepicker": {"refresh_intervals": ["5s", "10s", "30s", "1m", "5m"]},
            "templating": {"list": []}, "annotations": {"list": []}, "links": [],
            "panels": self.panels,
        }


def default_options(kind: str) -> dict[str, Any]:
    """Sensible display options per panel type."""
    reduce = {"calcs": ["lastNotNull"], "fields": "", "values": False}
    if kind == "timeseries":
        return {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                "tooltip": {"mode": "multi", "sort": "desc"}}
    if kind == "stat":
        return {"reduceOptions": reduce, "colorMode": "background", "graphMode": "none",
                "justifyMode": "auto", "orientation": "auto", "textMode": "auto",
                "wideLayout": True, "showPercentChange": False}
    if kind == "bargauge":
        return {"reduceOptions": reduce, "orientation": "horizontal",
                "displayMode": "gradient", "showUnfilled": True, "valueMode": "color",
                "namePlacement": "auto", "sizing": "auto", "minVizHeight": 16,
                "maxVizHeight": 300}
    return {}


def q(expr: str, legend: str = "", instant: bool = False) -> dict[str, Any]:
    """PromQL target."""
    target: dict[str, Any] = {"expr": expr, "legendFormat": legend or "__auto",
                              "range": not instant, "instant": instant}
    return target


def stage_metric(stage: str, metric: str) -> str:
    """PromQL for a numeric metric pushed by a pipeline stage."""
    return f'footballiq_pipeline_stage_metric{{stage="{stage}", metric="{metric}"}}'


def quantile(qv: float, bucket: str, by: str = "", window: str = "5m") -> str:
    """``histogram_quantile`` over a histogram's bucket rate."""
    group = f"le, {by}" if by else "le"
    return f"histogram_quantile({qv}, sum by ({group}) (rate({bucket}[{window}])))"


# ----- dashboards ----------------------------------------------------------------------------
def service_health() -> dict[str, Any]:
    """Traffic, errors, latency and resource usage of every service."""
    d = DashboardBuilder("fiq-service-health", "FootballIQ · Service health",
                         "Availability, traffic, errors, latency, CPU and memory per service.")
    d.add("stat", "Service status", [q("up", "{{job}}", instant=True)], 24, 4,
          "1 = Prometheus can scrape the service.", mappings=UP_DOWN,
          steps=thresholds(("red", None), ("green", 1)),
          options={"textMode": "value_and_name"})
    req = 'footballiq_http_requests_total{job="backend"}'
    d.add("stat", "Backend requests per second", [q(f"sum(rate({req}[1m]))")], 6, 4,
          unit="reqps", decimals=2, options={"colorMode": "value", "graphMode": "area"})
    d.add("stat", "Backend 5xx error rate",
          [q('(sum(rate(footballiq_http_requests_total{job="backend", status=~"5.."}[5m])) '
             f"or vector(0)) / sum(rate({req}[5m]))")], 6, 4,
          "Share of requests that failed on the server side (alert above 5%).",
          unit="percentunit", decimals=1,
          steps=thresholds(("green", None), ("orange", 0.01), ("red", 0.05)))
    d.add("stat", "Prediction latency p95",
          [q(quantile(0.95, 'footballiq_http_request_duration_seconds_bucket{job="backend", '
                            'route=~".*predict"}'))], 6, 4,
          "Acceptance criterion: below 1 s.", unit="s", decimals=3,
          steps=thresholds(("green", None), ("orange", 0.7), ("red", 1.0)))
    d.add("stat", "Requests in progress", [q("sum(footballiq_http_requests_in_progress)")],
          6, 4, decimals=0, options={"colorMode": "value"})
    d.add("timeseries", "Backend requests per second by route",
          [q(f"sum by (route) (rate({req}[1m]))", "{{route}}")], 12, 8, unit="reqps")
    d.add("timeseries", "Backend errors per second by status",
          [q('sum by (status) (rate(footballiq_http_requests_total{job="backend", '
             'status=~"[45].."}[1m]))', "{{status}}")], 12, 8,
          "4xx = invalid input from clients, 5xx = server or model problems.", unit="reqps")
    lat = 'footballiq_http_request_duration_seconds_bucket{job="backend"}'
    d.add("timeseries", "Backend latency (all routes)",
          [q(quantile(0.5, lat, window="1m"), "p50"), q(quantile(0.95, lat, window="1m"), "p95"),
           q(quantile(0.99, lat, window="1m"), "p99")], 12, 8, unit="s")
    d.add("timeseries", "Latency seen by the UI (p95 per backend call)",
          [q(quantile(0.95, "footballiq_ui_backend_latency_seconds_bucket", by="endpoint"),
             "{{endpoint}}")], 12, 8, unit="s")
    d.add("timeseries", "CPU usage by service (cores)",
          [q(f'sum by (job) (rate(process_cpu_seconds_total{{job=~"{SERVICES}"}}[1m]))',
             "{{job}}"),
           q("rate(footballiq_model_server_cpu_seconds_total[1m])", "scoring server")],
          12, 8, unit="none", decimals=2)
    d.add("timeseries", "Memory by service (resident)",
          [q(f'sum by (job) (process_resident_memory_bytes{{job=~"{SERVICES}"}})', "{{job}}"),
           q("footballiq_model_server_resident_memory_bytes", "scoring server")],
          12, 8, unit="bytes")
    d.add("timeseries", "UI page views per minute",
          [q("sum by (page) (rate(footballiq_ui_page_views_total[5m])) * 60", "{{page}}")],
          8, 8, unit="none")
    d.add("timeseries", "Errors shown to UI users",
          [q("sum by (kind) (increase(footballiq_ui_errors_total[5m]))", "{{kind}}")], 8, 8,
          "Friendly error messages displayed in the UI, by kind.", unit="none",
          no_value="0 errors")
    d.add("timeseries", "MLflow tracking server requests per second",
          [q("sum by (status) (rate(mlflow_http_request_total[1m]))", "HTTP {{status}}")],
          8, 8, unit="reqps")
    return d.build()


def model_drift() -> dict[str, Any]:
    """Served model, prediction mix, inference time, live accuracy and input drift."""
    d = DashboardBuilder("fiq-model-drift", "FootballIQ · Model and drift",
                         "Served model version, predictions, live accuracy, inference time and "
                         "input drift (PSI) that triggers retraining.")
    d.add("stat", "Served model", [q("footballiq_model_version_info",
                                     "v{{version}} · {{family}}", instant=True)], 6, 4,
          options={"textMode": "name", "colorMode": "value"})
    d.add("stat", "Test macro-F1 (offline)",
          [q('footballiq_model_test_metric{metric="macro_f1"}')], 4, 4,
          "Measured on the held-out test players before deployment.", unit="percentunit",
          decimals=1, steps=thresholds(("red", None), ("orange", 0.65), ("green", 0.75)))
    known = "footballiq_known_player_predictions_total"
    d.add("stat", "Live accuracy, known players (1 h)",
          [q(f'sum(increase({known}{{correct="true"}}[1h])) / sum(increase({known}[1h]))')],
          5, 4, "Predictions for existing players compared with the position they played.",
          unit="percentunit", decimals=1,
          steps=thresholds(("red", None), ("orange", 0.6), ("green", 0.75)))
    d.add("stat", "Predictions (1 h)",
          [q("sum(increase(footballiq_predictions_total[1h]))")], 4, 4, decimals=0,
          options={"colorMode": "value", "graphMode": "area"})
    psi_steps = thresholds(("green", None), ("orange", 0.1), ("red", 0.2))
    d.add("stat", "Largest input drift (PSI)", [q("max(footballiq_drift_max_psi)")], 5, 4,
          "Below 0.1 stable, 0.1-0.2 moderate, above 0.2 drift (retraining).", decimals=3,
          steps=psi_steps)
    d.add("timeseries", "Predictions per minute by role",
          [q("sum by (role) (rate(footballiq_predictions_total[1m])) * 60", "{{role}}")],
          12, 8, unit="none", custom={"stacking": {"mode": "normal", "group": "A"},
                                      "fillOpacity": 40})
    inf = "footballiq_model_inference_seconds_bucket"
    d.add("timeseries", "Model inference time (backend to MLflow model server)",
          [q(quantile(0.5, inf), "p50"), q(quantile(0.95, inf), "p95")], 12, 8, unit="s")
    d.add("timeseries", "Largest input drift (PSI) over time",
          [q("max(footballiq_drift_max_psi)", "max PSI")], 12, 9,
          "Dashed areas mark the moderate (0.1) and drift (0.2) zones.", decimals=3,
          steps=psi_steps, minimum=0,
          custom={"thresholdsStyle": {"mode": "line+area"}})
    d.add("bargauge", "PSI per feature (top 12)",
          [q("topk(12, footballiq_feature_psi)", "{{feature}}", instant=True)], 12, 9,
          decimals=3, steps=psi_steps, minimum=0, maximum=1,
          no_value="Waiting for 30 predictions")
    conf = "footballiq_prediction_confidence_bucket"
    d.add("timeseries", "Prediction confidence",
          [q(quantile(0.5, conf), "median"), q(quantile(0.1, conf), "10th percentile")],
          8, 8, "Falling confidence is an early sign of unfamiliar inputs.",
          unit="percentunit", minimum=0, maximum=1)
    d.add("timeseries", "Predictions per minute by source",
          [q("sum by (source) (rate(footballiq_predictions_total[5m])) * 60", "{{source}}")],
          8, 8, "player = existing player, manual = statistics typed in by the user.")
    d.add("timeseries", "Inputs in the drift window",
          [q("footballiq_drift_window_size", "inputs")], 8, 8, decimals=0)
    d.add("timeseries", "Alerts received by the backend",
          [q("sum by (alertname, status) (increase(footballiq_alerts_received_total[10m]))",
             "{{alertname}} ({{status}})")], 8, 8, no_value="No alerts")
    d.add("timeseries", "Retraining requests",
          [q("sum by (source, outcome) (increase(footballiq_retrain_triggers_total[10m]))",
             "{{source}}: {{outcome}}")], 8, 8,
          "alert = started by a drift alert, manual = started from the Pipeline Console.")
    d.add("timeseries", "Model server health probe (p95)",
          [q(quantile(0.95, "footballiq_model_server_ping_seconds_bucket"), "/ping p95")],
          8, 8, unit="s")
    d.add("stat", "Model server", [q("footballiq_model_server_up")], 6, 4,
          mappings=UP_DOWN, steps=thresholds(("red", None), ("green", 1)))
    d.add("stat", "Served registry version", [q("footballiq_model_server_served_version")],
          6, 4, decimals=0, options={"colorMode": "value"})
    d.add("stat", "Model server restarts",
          [q("sum by (reason) (footballiq_model_server_restarts_total)", "{{reason}}")], 6, 4,
          "deploy = new champion or rollback, crash = automatic recovery.", decimals=0,
          options={"colorMode": "value", "textMode": "value_and_name"})
    d.add("stat", "Firing alerts", [q('count(ALERTS{alertstate="firing"}) or vector(0)')],
          6, 4, decimals=0, steps=thresholds(("green", None), ("red", 1)))
    return d.build()


def pipeline() -> dict[str, Any]:
    """Stage status, durations, throughput, model quality and runner activity."""
    d = DashboardBuilder("fiq-pipeline", "FootballIQ · Pipeline",
                         "DVC pipeline stages (pushed by every stage), Ray throughput, model "
                         "quality and automatic retraining runs.")
    d.add("stat", "Last result per stage",
          [q("footballiq_pipeline_stage_success", "{{stage}}", instant=True)], 24, 4,
          mappings=OK_FAILED, steps=thresholds(("red", None), ("green", 1)),
          options={"textMode": "value_and_name"})
    d.add("bargauge", "Stage duration, last run",
          [q("footballiq_pipeline_stage_duration_seconds", "{{stage}}", instant=True)], 12, 9,
          unit="s", steps=thresholds(("blue", None)))
    d.add("bargauge", "Time since last run",
          [q("time() - footballiq_pipeline_stage_last_run_timestamp_seconds", "{{stage}}",
             instant=True)], 12, 9, unit="s", steps=thresholds(("green", None),
                                                               ("orange", 86400 * 7)))
    for title, stage, metric, unit, decimals in (
            ("Ray throughput", "preprocess", "ray_events_per_s", "short", 0),
            ("Ray speed-up vs one worker", "preprocess", "speedup_vs_sequential", "none", 2),
            ("Match files parsed per second", "preprocess", "ray_files_per_s", "short", 1),
            ("Events processed", "preprocess", "events", "short", 0),
            ("CV macro-F1 (training)", "train", "cv_macro_f1", "percentunit", 1),
            ("Test macro-F1", "evaluate", "test_macro_f1", "percentunit", 1),
            ("Test top-2 accuracy", "evaluate", "test_top2_accuracy", "percentunit", 1),
            ("Player-seasons in dataset", "features", "rows", "short", 0)):
        d.add("stat", title, [q(stage_metric(stage, metric))], 6, 4, unit=unit,
              decimals=decimals, options={"colorMode": "value"},
              description="events per second" if metric == "ray_events_per_s" else "")
    d.add("stat", "Pipeline runner", [q("footballiq_runner_running")], 6, 4,
          mappings=value_map({"0": ("idle", "blue"), "1": ("running", "orange")}))
    d.add("stat", "Last runner run", [q("footballiq_runner_last_success")], 6, 4,
          mappings=value_map({"1": ("success", "green"), "0": ("failed", "red")}))
    d.add("stat", "Runner runs",
          [q("sum by (status, mode) (footballiq_runner_runs_total)", "{{mode}} {{status}}")],
          6, 4, decimals=0, options={"colorMode": "value", "textMode": "value_and_name"})
    d.add("stat", "Last run duration", [q("footballiq_runner_last_duration_seconds")], 6, 4,
          unit="s", options={"colorMode": "value"})
    d.add("timeseries", "Pipeline triggers",
          [q("sum by (source, outcome) (increase(footballiq_runner_triggers_total[10m]))",
             "{{source}}: {{outcome}}")], 12, 8,
          "started, busy (a run was already executing) or cooldown (automatic run too soon).")
    d.add("timeseries", "Stage durations over time",
          [q("footballiq_pipeline_stage_duration_seconds", "{{stage}}")], 12, 8, unit="s")
    return d.build()


DASHBOARDS = {"service_health.json": service_health, "model_drift.json": model_drift,
              "pipeline.json": pipeline}


def render(builder: Any) -> str:
    """Stable JSON text of one dashboard."""
    return json.dumps(builder(), indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write (or check) the dashboard JSON files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--check", action="store_true",
                        help="only verify that the committed files are up to date")
    args = parser.parse_args(argv)
    stale = []
    for name, builder in DASHBOARDS.items():
        path, text = args.out / name, render(builder)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
            continue
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    if stale:
        logger.error("Stale dashboards: %s. Run python -m pipelines.tools.grafana_dashboards",
                     ", ".join(stale))
        return 1
    logger.info("Dashboards %s in %s", "checked" if args.check else "written", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
