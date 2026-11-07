"""Input drift detection with the population stability index (PSI).

Recent prediction inputs are kept in a fixed-size window and binned with the training quantile
edges from the serving bundle. PSI per feature::

    PSI = sum_i (actual_i - expected_i) * ln(actual_i / expected_i)

Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant drift (alert).
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

import numpy as np

from app.core.metrics import DRIFT_MAX_PSI, DRIFT_WINDOW, FEATURE_PSI

EPSILON = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two proportion vectors."""
    e = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    a = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    """Thread-safe rolling window of inputs with PSI computation."""

    def __init__(self, reference: dict[str, Any], window: int, min_samples: int,
                 threshold: float) -> None:
        """Create a monitor for the features in ``reference``."""
        self.reference = reference
        self.features = list(reference)
        self.min_samples = min_samples
        self.threshold = threshold
        self._window: deque[np.ndarray] = deque(maxlen=window)
        self._lock = threading.Lock()

    def add(self, values: dict[str, float]) -> None:
        """Record one input row (feature name -> value)."""
        row = np.array([float(values[f]) for f in self.features])
        with self._lock:
            self._window.append(row)
        DRIFT_WINDOW.set(len(self._window))

    def report(self) -> dict[str, Any]:
        """Current PSI per feature; also updates the Prometheus gauges."""
        with self._lock:
            data = np.array(self._window) if self._window else np.empty((0, len(self.features)))
        ready = len(data) >= self.min_samples
        scores: dict[str, float] = {}
        if ready:
            for j, feature in enumerate(self.features):
                ref = self.reference[feature]
                bins = np.searchsorted(np.asarray(ref["edges"]), data[:, j], side="right")
                counts = np.bincount(bins, minlength=len(ref["expected"]))
                scores[feature] = round(psi(ref["expected"], counts / counts.sum()), 5)
                FEATURE_PSI.labels(feature).set(scores[feature])
            DRIFT_MAX_PSI.set(max(scores.values()))
        return {
            "window_size": len(data),
            "min_samples": self.min_samples,
            "threshold": self.threshold,
            "ready": ready,
            "max_psi": max(scores.values()) if scores else None,
            "drifted_features": sorted(f for f, v in scores.items() if v > self.threshold),
            "psi": scores,
        }
