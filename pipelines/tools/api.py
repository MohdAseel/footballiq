"""Small REST client used by the operational tools (drift simulation, load test, e2e tests)."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

DEFAULT_API = os.environ.get("API_BASE_URL", "http://backend:8000/api/v1")
# Every letter is a search term: each search returns its 100 most-used players, so few terms
# would over-sample regular starters and look like drift to the PSI monitor.
SEARCH_TERMS = tuple("abcdefghijklmnopqrstuvwxyz")
PLAYER_TABLE = Path("data/processed/player_features.parquet")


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

    def player_keys(self, count: int, seed: int = 42,
                    table: Path = PLAYER_TABLE) -> list[str]:
        """A reproducible random sample of up to ``count`` player keys.

        The sample is drawn uniformly from the feature table when it is available (the tools
        run inside the pipeline container), so the traffic follows the training distribution.
        Without the table, keys come from name searches, which favour players with many minutes.
        """
        if table.exists():
            frame = pd.read_parquet(table, columns=["player_key"])
            sample = frame.sample(n=min(count, len(frame)), random_state=seed)
            return sample["player_key"].tolist()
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
