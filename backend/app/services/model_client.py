"""HTTP client for the MLflow scoring server (``/invocations``)."""

from __future__ import annotations

import logging
import time

import httpx
import pandas as pd

from app.core.errors import ModelError, ModelUnavailableError
from app.core.metrics import INFERENCE_SECONDS

logger = logging.getLogger(__name__)


class ModelClient:
    """Calls the MLflow model server over REST."""

    def __init__(self, base_url: str, timeout: float,
                 transport: httpx.BaseTransport | None = None) -> None:
        """Create a pooled HTTP client for ``base_url`` (``transport`` is for tests)."""
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score ``frame`` and return the model output as a DataFrame.

        Raises:
            ModelUnavailableError: model server unreachable or timed out.
            ModelError: model server returned an error response.
        """
        payload = {"dataframe_split": {
            "columns": list(frame.columns),
            "data": frame.astype(float).to_numpy().tolist(),
        }}
        start = time.perf_counter()
        try:
            response = self._client.post(f"{self.base_url}/invocations", json=payload)
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise ModelUnavailableError(
                "The prediction service is not reachable. Please try again shortly.") from exc
        finally:
            INFERENCE_SECONDS.observe(time.perf_counter() - start)
        if response.status_code != 200:
            logger.error("Model server error %s: %s", response.status_code, response.text[:500])
            raise ModelError(f"The prediction service returned an error "
                             f"({response.status_code}).")
        predictions = response.json().get("predictions")
        if not isinstance(predictions, list) or len(predictions) != len(frame):
            raise ModelError("The prediction service returned an unexpected response.")
        return pd.DataFrame(predictions)

    def ready(self) -> bool:
        """True when the scoring server answers ``/ping``."""
        try:
            return self._client.get(f"{self.base_url}/ping", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False
