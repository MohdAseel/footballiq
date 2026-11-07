"""Prometheus metrics for the UI process, exposed on ``FRONTEND_METRICS_PORT``."""

from __future__ import annotations

import logging
import threading

from prometheus_client import Counter, Histogram, start_http_server

logger = logging.getLogger(__name__)

PAGE_VIEWS = Counter("footballiq_ui_page_views_total", "UI page renders", ["page"])
BACKEND_REQUESTS = Counter("footballiq_ui_backend_requests_total",
                           "Backend calls made by the UI", ["endpoint", "status"])
BACKEND_LATENCY = Histogram("footballiq_ui_backend_latency_seconds",
                            "Latency of backend calls seen by the UI", ["endpoint"],
                            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
UI_ERRORS = Counter("footballiq_ui_errors_total", "Errors shown to users", ["kind"])

_started = False
_lock = threading.Lock()


def start_metrics_server(port: int) -> None:
    """Start the metrics HTTP server once per process (Streamlit reruns scripts often)."""
    global _started
    with _lock:
        if _started:
            return
        try:
            start_http_server(port)
            logger.info("UI metrics on port %d", port)
        except OSError as exc:  # already bound by another session/process
            logger.warning("UI metrics server not started: %s", exc)
        _started = True
