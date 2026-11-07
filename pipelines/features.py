"""Stage ``features``: player-season feature table with role labels and data-quality checks.

One row per player, competition and season with at least ``min_minutes`` played. The label is
the role (position group) in which the player spent most minutes. Counters become per-90 rates,
location sums become spatial features (depth, width, spread).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipelines.common.config import Paths, get_paths, load_params
from pipelines.common.io import write_json
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run
from pipelines.event_stats import COUNT_COLUMNS
from pipelines.feature_catalog import FEATURE_GROUPS, PER90_SOURCES

logger = get_logger(__name__)

KEY = ["player_id", "competition_id", "season_id"]
RATIO_FEATURES = ("pass_completion", "dribble_success")
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


class FeatureQualityError(ValueError):
    """Raised when the feature table violates a data-quality rule."""


def role_lookup(roles: dict[str, list[str]]) -> dict[str, str]:
    """Invert the ``role -> [positions]`` mapping into ``position -> role``."""
    lookup: dict[str, str] = {}
    for role, positions in roles.items():
        for position in positions:
            if position in lookup:
                raise ValueError(f"Position '{position}' mapped to both {lookup[position]} "
                                 f"and {role}")
            lookup[position] = role
    return lookup


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise ratio that yields 0 where the denominator is 0."""
    return (numerator / denominator.where(denominator > 0)).fillna(0.0)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-90 rates, ratio features and spatial features to a season aggregate table."""
    out = df.copy()
    per90 = 90.0 / out["minutes"]
    for source in PER90_SOURCES:
        out[f"{source}_p90"] = out[source] * per90
    out["pass_completion"] = safe_ratio(out["passes_cmp"], out["passes_att"])
    out["dribble_success"] = safe_ratio(out["dribbles_cmp"], out["dribbles_att"])
    n = out["loc_n"].where(out["loc_n"] > 0)
    out["avg_x"] = (out["loc_sum_x"] / n).fillna(60.0)
    avg_y = (out["loc_sum_y"] / n).fillna(40.0)
    out["avg_width"] = (out["loc_sum_width"] / n).fillna(0.0)
    out["std_x"] = np.sqrt(((out["loc_sum_x2"] / n) - out["avg_x"] ** 2).clip(lower=0)).fillna(0)
    out["std_y"] = np.sqrt(((out["loc_sum_y2"] / n) - avg_y**2).clip(lower=0)).fillna(0)
    return out


def quality_checks(df: pd.DataFrame, min_class_count: int) -> list[str]:
    """Return data-quality violations (empty list = all checks passed)."""
    problems: list[str] = []
    values = df[ALL_FEATURES]
    if values.isna().any().any():
        problems.append(f"missing values in {values.columns[values.isna().any()].tolist()}")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        problems.append("non-finite feature values")
    if (values < 0).any().any():
        problems.append(f"negative values in {values.columns[(values < 0).any()].tolist()}")
    for col in RATIO_FEATURES:
        if (df[col] > 1).any():
            problems.append(f"{col} above 1")
    if not df["avg_x"].between(0, 120).all() or not df["avg_width"].between(0, 40).all():
        problems.append("spatial features outside the 120x80 pitch")
    if df["player_key"].duplicated().any():
        problems.append("duplicate player_key values")
    counts = df["role"].value_counts()
    small = counts[counts < min_class_count]
    if not small.empty:
        problems.append(f"roles below {min_class_count} samples: {small.to_dict()}")
    return problems


def build_features(
    player_match: pd.DataFrame,
    positions: pd.DataFrame,
    matches: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate player-match rows into labelled player-season features.

    Returns:
        ``(features, report)`` where ``report`` documents filters and class balance.

    Raises:
        ValueError: if a StatsBomb position is missing from the role mapping.
    """
    lookup = role_lookup(cfg["roles"])
    unknown = sorted(set(positions["position"]) - set(lookup))
    if unknown:
        raise ValueError(f"Positions without a role mapping: {unknown}")

    match_keys = player_match[["match_id", "player_id", "competition_id", "season_id"]]
    pos = positions.merge(match_keys, on=["match_id", "player_id"], how="inner")
    pos["role"] = pos["position"].map(lookup)

    role_minutes = pos.pivot_table(index=KEY, columns="role", values="minutes",
                                   aggfunc="sum", fill_value=0.0)
    role_minutes.columns = [f"minutes_{c}" for c in role_minutes.columns]
    by_position = pos.groupby(KEY + ["position"], as_index=False)["minutes"].sum()
    primary = (by_position.sort_values("minutes")
               .groupby(KEY).tail(1).set_index(KEY)["position"].rename("primary_position"))

    agg = player_match.groupby(KEY)[list(COUNT_COLUMNS) + ["minutes"]].sum()
    agg["matches"] = player_match.groupby(KEY)["match_id"].nunique()
    agg["player_name"] = player_match.groupby(KEY)["player_name"].first()
    team_minutes = player_match.groupby(KEY + ["team_name"])["minutes"].sum().reset_index()
    agg["team_name"] = (team_minutes.sort_values("minutes")
                        .groupby(KEY).tail(1).set_index(KEY)["team_name"])
    df = agg.join(role_minutes).join(primary).reset_index()

    comp_names = matches.drop_duplicates(["competition_id", "season_id"])[
        ["competition_id", "season_id", "competition_name", "season_name"]]
    df = df.merge(comp_names, on=["competition_id", "season_id"], how="left")

    report: dict[str, Any] = {"player_seasons_total": len(df)}
    df = df[df["minutes"] >= cfg["min_minutes"]].copy()
    report["after_min_minutes"] = len(df)

    role_cols = [c for c in df.columns if c.startswith("minutes_")]
    role_frame = df[role_cols]
    df["role"] = role_frame.idxmax(axis=1).str.removeprefix("minutes_")
    df["role_share"] = role_frame.max(axis=1) / role_frame.sum(axis=1).where(
        role_frame.sum(axis=1) > 0)
    df = df[~df["role"].isin(cfg["exclude_roles"])]
    report["after_exclude_roles"] = len(df)
    df = df[df["role_share"] >= cfg["min_role_share"]].copy()
    report["after_min_role_share"] = len(df)

    df = add_derived_features(df)
    df["player_key"] = (df["player_id"].astype(str) + "-" + df["competition_id"].astype(str)
                        + "-" + df["season_id"].astype(str))
    columns = (["player_key", "player_id", "player_name", "team_name", "competition_id",
                "season_id", "competition_name", "season_name", "minutes", "matches", "role",
                "role_share", "primary_position"] + role_cols + ALL_FEATURES)
    df = df[columns].sort_values("player_key").reset_index(drop=True)
    report["rows"] = len(df)
    report["class_counts"] = df["role"].value_counts().sort_index().to_dict()
    report["competition_counts"] = df["competition_name"].value_counts().to_dict()
    return df, report


def main() -> None:
    """Entry point: ``python -m pipelines.features``."""
    paths: Paths = get_paths()
    cfg = load_params()["features"]
    with stage_run("features") as stage:
        player_match = pd.read_parquet(paths.interim / "player_match.parquet")
        positions = pd.read_parquet(paths.interim / "player_positions.parquet")
        matches = pd.read_parquet(paths.interim / "matches.parquet")
        df, report = build_features(player_match, positions, matches, cfg)
        problems = quality_checks(df, int(cfg["min_class_count"]))
        report["quality_problems"] = problems
        report["quality_passed"] = int(not problems)
        report["n_features"] = len(ALL_FEATURES)
        paths.processed.mkdir(parents=True, exist_ok=True)
        df.to_parquet(paths.processed / "player_features.parquet", index=False)
        write_json(paths.reports / "features.json", report)
        for key in ("player_seasons_total", "rows", "n_features", "quality_passed"):
            stage.log_metric(key, report[key])
        if problems:
            raise FeatureQualityError("; ".join(problems))
        logger.info("Features: %d rows, classes %s", report["rows"], report["class_counts"])


if __name__ == "__main__":
    main()
