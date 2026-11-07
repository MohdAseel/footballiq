"""Player look-up, percentiles and similarity search on the serving bundle."""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

from app.core.errors import NotFoundError
from app.services.bundle import ServingBundle


def normalise(text: str) -> str:
    """Lower-case and strip accents so 'ozil' matches 'Özil'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()


class PlayerStore:
    """Read-only access to the players of a serving bundle."""

    def __init__(self, bundle: ServingBundle) -> None:
        """Index players and pre-compute standardised features and percentiles."""
        self.bundle = bundle
        self.features = bundle.features
        df = bundle.players.copy()
        df["_search"] = (df["player_name"].fillna("") + " " + df["team_name"].fillna("")).map(
            normalise)
        self.df = df.set_index("player_key", drop=False)
        ranges = bundle.meta["ranges"]
        mean = np.array([ranges[f]["mean"] for f in self.features])
        std = np.array([ranges[f]["std"] or 1.0 for f in self.features])
        self._z = (self.df[self.features].to_numpy(dtype=float) - mean) / np.where(
            std > 0, std, 1.0)
        norms = np.linalg.norm(self._z, axis=1, keepdims=True)
        self._unit = self._z / np.where(norms > 0, norms, 1.0)
        self._pct_all = self.df[self.features].rank(pct=True) * 100
        self._pct_role = self.df.groupby("role")[self.features].rank(pct=True) * 100

    def __len__(self) -> int:
        """Number of player-seasons."""
        return len(self.df)

    def summary(self, row: pd.Series) -> dict:
        """Summary dict for one player row."""
        return {
            "player_key": row["player_key"],
            "player_name": row["player_name"],
            "team_name": row.get("team_name"),
            "competition_name": row.get("competition_name"),
            "season_name": row.get("season_name"),
            "minutes": float(row["minutes"]),
            "matches": int(row["matches"]),
            "role": row["role"],
            "role_label": self.bundle.role_label(row["role"]),
        }

    def search(self, query: str, limit: int) -> list[dict]:
        """Players whose name or team contains ``query``; most minutes first."""
        needle = normalise(query)
        hits = self.df[self.df["_search"].str.contains(needle, regex=False)] if needle else self.df
        hits = hits.sort_values("minutes", ascending=False).head(limit)
        return [self.summary(row) for _, row in hits.iterrows()]

    def get(self, key: str) -> pd.Series:
        """Row of ``key``.

        Raises:
            NotFoundError: unknown player key.
        """
        if key not in self.df.index:
            raise NotFoundError(f"Player '{key}' was not found.")
        return self.df.loc[key]

    def feature_frame(self, key: str) -> pd.DataFrame:
        """One-row frame of model features (doubles) for ``key``."""
        return self.get(key)[self.features].astype(float).to_frame().T

    def profile(self, key: str) -> dict:
        """Profile with percentiles among all players and among the same role."""
        row = self.get(key)
        role_profile = self.bundle.role_profiles.get(row["role"], {}).get("features", {})
        catalog = self.bundle.catalog
        features = [{
            "feature": f,
            "label": catalog[f]["label"],
            "group": catalog[f]["group"],
            "value": float(row[f]),
            "percentile_all": round(float(self._pct_all.loc[key, f]), 1),
            "percentile_role": round(float(self._pct_role.loc[key, f]), 1),
            "role_median": role_profile.get(f, {}).get("median"),
            "description": catalog[f]["description"],
        } for f in self.features]
        role_minutes = {c.removeprefix("minutes_"): float(row[c]) for c in self.df.columns
                        if c.startswith("minutes_") and pd.notna(row[c]) and row[c] > 0}
        return {
            "player": self.summary(row),
            "primary_position": row.get("primary_position"),
            "role_share": float(row.get("role_share", 1.0)),
            "role_minutes": role_minutes,
            "features": features,
        }

    def similar(self, key: str, k: int, same_role: bool) -> list[dict]:
        """Most similar other players by cosine similarity of standardised features."""
        row = self.get(key)
        position = self.df.index.get_loc(key)
        scores = self._unit @ self._unit[position]
        candidates = pd.Series(scores, index=self.df.index)
        mask = self.df["player_id"] != row["player_id"]
        if same_role:
            mask &= self.df["role"] == row["role"]
        best = candidates[mask].sort_values(ascending=False).head(k)
        results = []
        for other_key, score in best.items():
            item = self.summary(self.df.loc[other_key])
            item["similarity"] = round(float((score + 1) / 2 * 100), 1)
            results.append(item)
        return results
