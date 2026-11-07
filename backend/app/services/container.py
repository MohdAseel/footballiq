"""Service container: wires clients together and keeps the serving bundle up to date."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import Settings
from app.core.errors import ModelUnavailableError
from app.core.metrics import (
    BUNDLE_LOADED,
    CONFIDENCE,
    DRIFT_MAX_PSI,
    DRIFT_WINDOW,
    FEATURE_PSI,
    MODEL_INFO,
    MODEL_TEST_METRIC,
    PREDICTIONS,
)
from app.services.bundle import (
    BundleIntegrityError,
    ServingBundle,
    download_bundle,
    load_bundle_dir,
)
from app.services.drift import DriftMonitor
from app.services.model_client import ModelClient
from app.services.pipeline import PipelineService
from app.services.players import PlayerStore
from app.services.prediction import build_prediction
from app.services.registry import RegistryService

logger = logging.getLogger(__name__)


class Services:
    """Holds every dependency used by the routes (injectable for tests)."""

    def __init__(self, settings: Settings, model_client: Any | None = None,
                 registry: Any | None = None, pipeline: Any | None = None) -> None:
        """Create clients lazily so the API starts even when dependencies are down."""
        self.settings = settings
        self.model_client = model_client or ModelClient(settings.model_server_url,
                                                        settings.request_timeout_seconds)
        if registry is None or pipeline is None:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
            registry = registry or RegistryService(client, settings.model_name,
                                                   settings.model_alias, settings.previous_alias)
            pipeline = pipeline or PipelineService(client, settings.pipeline_experiment,
                                                   Path(settings.dvc_yaml_path),
                                                   settings.runner_url,
                                                   settings.request_timeout_seconds)
        self.registry, self.pipeline = registry, pipeline
        self._bundle: ServingBundle | None = None
        self._store: PlayerStore | None = None
        self._drift: DriftMonitor | None = None
        self._lock = threading.Lock()
        self.last_refresh_error: str | None = None

    # ----- serving bundle -------------------------------------------------------------------
    def refresh(self) -> None:
        """Load the bundle of the current champion (or the local bundle) when it changed."""
        try:
            if self.settings.bundle_dir:
                if self._bundle is None:
                    directory = Path(self.settings.bundle_dir)
                    self._install(load_bundle_dir(directory, source=f"local:{directory}",
                                                  version="local"))
                return
            champion = self.registry.champion()
            if champion is None:
                self.last_refresh_error = "No model has been deployed yet."
                return
            version = str(champion.version)
            if self._bundle is not None and self._bundle.version == version:
                return
            run_id = champion.run_id or (champion.tags or {}).get("train_run_id")
            local = download_bundle(self.settings.mlflow_tracking_uri, run_id,
                                    Path(self.settings.bundle_cache_dir))
            self._install(load_bundle_dir(local, source=f"mlflow:{run_id}", version=version,
                                          run_id=run_id), tags=dict(champion.tags or {}))
            self.last_refresh_error = None
        except (BundleIntegrityError, OSError, ValueError, KeyError) as exc:
            self.last_refresh_error = f"{type(exc).__name__}: {exc}"
            logger.error("Serving bundle refresh failed: %s", self.last_refresh_error)
        except Exception as exc:  # noqa: BLE001 - MLflow/network errors must not kill the loop
            self.last_refresh_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Serving bundle refresh failed: %s", self.last_refresh_error)

    def _install(self, bundle: ServingBundle, tags: dict[str, str] | None = None) -> None:
        """Swap in a new bundle with its player store and a fresh drift monitor.

        Drift gauges are reset: the new model starts with an empty input window, so an alert
        raised for the old model does not keep firing (and re-triggering retraining).
        """
        store = PlayerStore(bundle)
        drift = DriftMonitor(bundle.drift_reference, self.settings.drift_window,
                             self.settings.drift_min_samples, self.settings.drift_threshold)
        with self._lock:
            self._bundle, self._store, self._drift = bundle, store, drift
        BUNDLE_LOADED.set(1)
        MODEL_INFO.clear()
        MODEL_INFO.labels(bundle.version or "unknown",
                          str(bundle.meta.get("model_family", "unknown"))).set(1)
        FEATURE_PSI.clear()
        DRIFT_MAX_PSI.set(0)
        DRIFT_WINDOW.set(0)
        MODEL_TEST_METRIC.clear()
        for key, value in (tags or {}).items():
            if key.startswith("test_"):
                try:
                    MODEL_TEST_METRIC.labels(key.removeprefix("test_")).set(float(value))
                except ValueError:
                    logger.debug("Ignoring non-numeric model tag %s=%s", key, value)

    def evaluate_drift(self) -> None:
        """Recompute PSI so the Prometheus drift gauges stay current without UI traffic."""
        if self._drift is not None:
            self._drift.report()

    @property
    def bundle(self) -> ServingBundle:
        """Current bundle; raises 503 while nothing is loaded."""
        if self._bundle is None:
            raise ModelUnavailableError(
                "The model is not loaded yet. Please try again in a minute.")
        return self._bundle

    @property
    def store(self) -> PlayerStore:
        """Player store of the current bundle."""
        self.bundle  # noqa: B018 - raises when not loaded
        assert self._store is not None
        return self._store

    @property
    def drift(self) -> DriftMonitor:
        """Drift monitor of the current bundle."""
        self.bundle  # noqa: B018 - raises when not loaded
        assert self._drift is not None
        return self._drift

    # ----- predictions ----------------------------------------------------------------------
    def predict(self, features: dict[str, float], source: str) -> dict[str, Any]:
        """Score one feature vector through the model server and build the response."""
        bundle = self.bundle
        frame = pd.DataFrame([features])[bundle.features].astype(float)
        output = self.model_client.predict(frame)
        payload = build_prediction(output.iloc[0], features, bundle, bundle.version)
        PREDICTIONS.labels(payload["predicted_role"], source).inc()
        CONFIDENCE.observe(payload["confidence"])
        self.drift.add(features)
        return payload
