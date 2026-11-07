"""Prometheus metrics exposed by the backend on ``/metrics``."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("footballiq_http_requests_total", "HTTP requests",
                   ["method", "route", "status"])
LATENCY = Histogram("footballiq_http_request_duration_seconds", "HTTP request latency",
                    ["method", "route"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
IN_PROGRESS = Gauge("footballiq_http_requests_in_progress", "Requests being served")
EXCEPTIONS = Counter("footballiq_exceptions_total", "Handled exceptions", ["type"])

INFERENCE_SECONDS = Histogram("footballiq_model_inference_seconds",
                              "Round trip to the model server",
                              buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
PREDICTIONS = Counter("footballiq_predictions_total", "Predictions served",
                      ["role", "source"])
CONFIDENCE = Histogram("footballiq_prediction_confidence", "Confidence of predictions",
                       buckets=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
KNOWN_PLAYER = Counter("footballiq_known_player_predictions_total",
                       "Predictions for players with a known role", ["correct"])
MODEL_INFO = Gauge("footballiq_model_version_info", "Currently loaded model version",
                   ["version", "family"])
BUNDLE_LOADED = Gauge("footballiq_bundle_loaded", "1 if the serving bundle is loaded")
FEATURE_PSI = Gauge("footballiq_feature_psi", "Population stability index per feature",
                    ["feature"])
DRIFT_MAX_PSI = Gauge("footballiq_drift_max_psi", "Largest PSI across features")
DRIFT_WINDOW = Gauge("footballiq_drift_window_size", "Inputs in the drift window")
ALERTS_RECEIVED = Counter("footballiq_alerts_received_total", "Alertmanager alerts received",
                          ["alertname", "status"])
MODEL_TEST_METRIC = Gauge("footballiq_model_test_metric",
                          "Offline test-set metrics of the served model version", ["metric"])
RETRAIN_TRIGGERS = Counter("footballiq_retrain_triggers_total",
                           "Pipeline run requests forwarded to the runner", ["source", "outcome"])


async def metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count requests and record latency per route template (bounded label cardinality)."""
    start = time.perf_counter()
    IN_PROGRESS.inc()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        IN_PROGRESS.dec()
        route = request.scope.get("route")
        template = getattr(route, "path", "unmatched")
        if template != "/metrics":
            REQUESTS.labels(request.method, template, str(status)).inc()
            LATENCY.labels(request.method, template).observe(time.perf_counter() - start)
