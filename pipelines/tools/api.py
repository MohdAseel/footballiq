"""Small REST client used by the operational tools (drift simulation, load test, e2e tests)."""

from __future__ import annotations

import os
import random
from typing import Any

import httpx

DEFAULT_API = os.environ.get("API_BASE_URL", "http://backend:8000/api/v1")
# Several search terms give a varied sample (an empty query returns only the most-used players).
SEARCH_TERMS = ("a", "e", "i", "o", "u", "n", "r", "l")


class BackendApi:
    """Thin wrapper around the FootballIQ backend API."""

    def __init__(self, base_url: str = DEFAULT_API, timeout: float = 15.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        """Create an HTTP client for ``base_url`` (``/api/v1`` prefix included)."""
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def get(self, path: str, **params: Any) -> Any:
        """GET ``path`` and return the decoded JSON (raises on HTTP errors)."""
        response = self.client.get(path, params=params or None)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, payload: dict[str, Any]) -> Any:
        """POST JSON to ``path`` and return the decoded JSON (raises on HTTP errors)."""
        response = self.client.post(path, json=payload)
        response.raise_for_status()
        return response.json()

    def player_keys(self, count: int, seed: int = 42) -> list[str]:
        """A reproducible random sample of up to ``count`` player keys."""
        keys: set[str] = set()
        for term in SEARCH_TERMS:
            keys.update(p["player_key"] for p in self.get("/players", query=term,
                                                          limit=100)["results"])
        ordered = sorted(keys)
        random.Random(seed).shuffle(ordered)
        return ordered[:count]

    def player_stats(self, key: str) -> dict[str, float]:
        """Feature values of an existing player (usable as a manual prediction input)."""
        profile = self.get(f"/players/{key}")
        return {f["feature"]: float(f["value"]) for f in profile["features"]}

    def features(self) -> list[dict[str, Any]]:
        """Feature catalogue with allowed and typical ranges."""
        return self.get("/features")

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self.client.close()
