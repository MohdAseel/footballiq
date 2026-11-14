"""Player look-up, percentiles, similarity, heat maps, comparisons and insights."""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

from app.core.errors import BadRequestError, NotFoundError
from app.services.bundle import ServingBundle

# Touch zones written by the training pipeline: 6 bands of 20 yards x 3 lanes.
ZONE_BANDS, ZONE_LANES = 6, 3
ZONE_SHARE_COLUMNS = [f"zone_share_{i:02d}" for i in range(ZONE_BANDS * ZONE_LANES)]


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

    def search(self, query: str, limit: int, domain: str | None = None,
               competition: str | None = None, season: str | None = None) -> list[dict]:
        """Players whose name or team contains ``query`` (filters optional); most minutes first."""
        needle = normalise(query)
        frame = self._filtered(self.df, domain, competition, season)
        hits = frame[frame["_search"].str.contains(needle, regex=False)] if needle else frame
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

    def similar(self, key: str, k: int, same_role: bool, domain: str | None = None,
                competition: str | None = None, season: str | None = None) -> list[dict]:
        """Most similar other players by cosine similarity of standardised features.

        The optional filters restrict the candidates (the reference player can be anywhere).
        """
        row = self.get(key)
        position = self.df.index.get_loc(key)
        scores = self._unit @ self._unit[position]
        candidates = pd.Series(scores, index=self.df.index)
        mask = self.df["player_id"] != row["player_id"]
        if same_role:
            mask &= self.df["role"] == row["role"]
        allowed = self._filtered(self.df, domain, competition, season).index
        mask &= self.df.index.isin(allowed)
        best = candidates[mask].sort_values(ascending=False).head(k)
        results = []
        for other_key, score in best.items():
            item = self.summary(self.df.loc[other_key])
            item["similarity"] = round(float((score + 1) / 2 * 100), 1)
            results.append(item)
        return results

    # ----- filters ------------------------------------------------------------------------
    def _filtered(self, frame: pd.DataFrame, domain: str | None, competition: str | None,
                  season: str | None) -> pd.DataFrame:
        """Rows of ``frame`` matching the optional domain, competition and season filters."""
        mask = pd.Series(True, index=frame.index)
        for column, value in (("domain", domain), ("competition_name", competition),
                              ("season_name", season)):
            if value and column in frame.columns:
                mask &= frame[column] == value
        return frame[mask]

    def filters(self) -> dict:
        """Values available for the domain, competition and season filters."""
        def values(column: str) -> list[str]:
            if column not in self.df.columns:
                return []
            return sorted(str(v) for v in self.df[column].dropna().unique())

        return {"domains": values("domain"), "competitions": values("competition_name"),
                "seasons": values("season_name")}

    # ----- heat map, timeline, comparison, insights ---------------------------------------
    def heatmap(self, key: str) -> dict:
        """Share of the player's touches in each of the 18 pitch zones (6 bands x 3 lanes).

        Raises:
            NotFoundError: unknown player, or a model version without zone data.
        """
        row = self.get(key)
        missing = [c for c in ZONE_SHARE_COLUMNS if c not in self.df.columns]
        if missing:
            raise NotFoundError("Heat maps are not available for the model version in use.")
        shares = [float(row[c]) for c in ZONE_SHARE_COLUMNS]
        grid = [shares[band * ZONE_LANES:(band + 1) * ZONE_LANES] for band in range(ZONE_BANDS)]
        return {"player": self.summary(row), "bands": ZONE_BANDS, "lanes": ZONE_LANES,
                "band_length_yards": 20.0, "lane_width_yards": 80.0 / ZONE_LANES,
                "shares": grid}

    def _probabilities(self, row: pd.Series) -> list[dict] | None:
        """Out-of-fold role probabilities stored in the bundle (``None`` when absent)."""
        classes = self.bundle.meta.get("classes", [])
        columns = [f"prob_{c}" for c in classes]
        if not columns or any(c not in self.df.columns for c in columns):
            return None
        probabilities = [{"role": c, "label": self.bundle.role_label(c),
                          "probability": round(float(row[f"prob_{c}"]), 5)} for c in classes]
        return sorted(probabilities, key=lambda p: p["probability"], reverse=True)

    def timeline(self, key: str) -> dict:
        """Every season of the same player with its listed role and role probabilities."""
        row = self.get(key)
        seasons = self.df[self.df["player_id"] == row["player_id"]].sort_values(
            ["season_name", "competition_name"])
        points = []
        for _, item in seasons.iterrows():
            points.append({**self.summary(item),
                           "predicted_role": item.get("predicted_role"),
                           "probabilities": self._probabilities(item) or []})
        return {"player_id": int(row["player_id"]), "player_name": row["player_name"],
                "seasons": points}

    def compare(self, key_a: str, key_b: str, top: int = 8) -> dict:
        """Side-by-side comparison: both profiles, role probabilities and biggest differences.

        Raises:
            NotFoundError: unknown player key.
            BadRequestError: the two keys are identical.
        """
        if key_a == key_b:
            raise BadRequestError("Choose two different player-seasons to compare.")
        profile_a, profile_b = self.profile(key_a), self.profile(key_b)
        za = self._z[self.df.index.get_loc(key_a)]
        zb = self._z[self.df.index.get_loc(key_b)]
        order = np.argsort(-np.abs(za - zb))[:top]
        catalog = self.bundle.catalog
        differences = [{
            "feature": self.features[i],
            "label": catalog[self.features[i]]["label"],
            "group": catalog[self.features[i]]["group"],
            "value_a": float(self.df.loc[key_a, self.features[i]]),
            "value_b": float(self.df.loc[key_b, self.features[i]]),
            "difference_sd": round(float(za[i] - zb[i]), 3),
        } for i in order]
        similarity = float(self._unit[self.df.index.get_loc(key_a)]
                           @ self._unit[self.df.index.get_loc(key_b)])
        return {
            "a": profile_a, "b": profile_b,
            "probabilities_a": self._probabilities(self.get(key_a)) or [],
            "probabilities_b": self._probabilities(self.get(key_b)) or [],
            "differences": differences,
            "similarity": round((similarity + 1) / 2 * 100, 1),
        }

    def misfits(self, competition: str | None, min_confidence: float, limit: int) -> list[dict]:
        """Players whose predicted role differs from their listed role with high confidence.

        Predictions are out-of-fold (each player scored by a model that never saw them).

        Raises:
            NotFoundError: the model version in use has no stored predictions.
        """
        if "predicted_role" not in self.df.columns:
            raise NotFoundError("Insights are not available for the model version in use.")
        frame = self._filtered(self.df, None, competition, None)
        frame = frame[(frame["predicted_role"] != frame["role"])
                      & (frame["predicted_confidence"] >= min_confidence)]
        frame = frame.sort_values("predicted_confidence", ascending=False).head(limit)
        return [{**self.summary(row), "predicted_role": row["predicted_role"],
                 "predicted_label": self.bundle.role_label(row["predicted_role"]),
                 "confidence": round(float(row["predicted_confidence"]), 4)}
                for _, row in frame.iterrows()]
