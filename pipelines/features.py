"""Stage ``features``: player-season feature table with role labels and data-quality checks.

One row per player, competition and season with at least the domain's minimum minutes
(``min_minutes_by_domain``: tournaments are short, so they need fewer). The label is the role
(position group) in which the player spent most minutes. Counters become per-90 rates, location
sums become spatial features (depth, width, spread), zone counts become touch shares, pass-network
values are averaged over matches weighted by minutes, and xT is added up with the learned grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pipelines.common.config import Paths, domain_lookup, get_paths, load_params
from pipelines.common.io import read_json, write_json
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run
from pipelines.event_stats import (
    COUNT_COLUMNS,
    NETWORK_COLUMNS,
    XT_NET_COLUMNS,
    ZONE_COLUMNS,
    ZONE_COUNT,
    ZONE_NY,
)
from pipelines.feature_catalog import FEATURE_GROUPS, PER90_SOURCES, SIGNED_FEATURES
from pipelines.xt import grid_from_payload

logger = get_logger(__name__)

KEY = ["player_id", "competition_id", "season_id"]
RATIO_FEATURES = ("pass_completion", "dribble_success", "pass_share", "receive_share",
                  "betweenness", "zone_entropy", "def_third_share", "att_third_share",
                  "central_share")
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
ZONE_SHARE_COLUMNS = [f"zone_share_{i:02d}" for i in range(ZONE_COUNT)]
NO_SHOT_DISTANCE = 40.0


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


def zone_features(zone_counts: pd.DataFrame) -> pd.DataFrame:
    """Touch shares per zone plus summary features (entropy, thirds, central lane).

    Zones are numbered ``x_band * 3 + lane`` with 6 bands of 20 yards from the own goal and
    3 lanes across the pitch (lane 1 is central).
    """
    counts = zone_counts.to_numpy(dtype=float)
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.full_like(counts, 1.0 / ZONE_COUNT),
                       where=totals > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(shares > 0, np.log(shares), 0.0)
    out = pd.DataFrame(shares, columns=ZONE_SHARE_COLUMNS, index=zone_counts.index)
    out["zone_entropy"] = -(shares * logs).sum(axis=1) / np.log(ZONE_COUNT)
    band = np.arange(ZONE_COUNT) // ZONE_NY
    lane = np.arange(ZONE_COUNT) % ZONE_NY
    out["def_third_share"] = shares[:, band <= 1].sum(axis=1)
    out["att_third_share"] = shares[:, band >= 4].sum(axis=1)
    out["central_share"] = shares[:, lane == 1].sum(axis=1)
    return out


def add_derived_features(df: pd.DataFrame, xt_grid: np.ndarray | None = None) -> pd.DataFrame:
    """Add per-90 rates, ratio, spatial, zone, network and threat features to season aggregates.

    ``xt_grid`` (96 cell values) turns the net move counts per cell into xT added; without it
    the threat feature is 0.
    """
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
    out["box_entries_p90"] = (out["passes_into_box"] + out["carries_into_box"]) * per90
    shots = out["shots"].where(out["shots"] > 0)
    out["avg_shot_distance"] = (out["shot_dist_sum"] / shots).fillna(NO_SHOT_DISTANCE)
    if xt_grid is not None:
        out["xt_added_p90"] = out[list(XT_NET_COLUMNS)].to_numpy(dtype=float) @ xt_grid * per90
    else:
        out["xt_added_p90"] = 0.0
    for column, name in zip(NETWORK_COLUMNS, ("pass_share", "receive_share", "betweenness"),
                            strict=True):
        key = f"{column}_wsum"
        out[name] = (out[key] / out["minutes"]).fillna(0.0) if key in out else 0.0
    zones = zone_features(out[list(ZONE_COLUMNS)])
    return pd.concat([out, zones], axis=1)


def quality_checks(df: pd.DataFrame, min_class_count: int) -> list[str]:
    """Return data-quality violations (empty list = all checks passed)."""
    problems: list[str] = []
    values = df[ALL_FEATURES]
    if values.isna().any().any():
        problems.append(f"missing values in {values.columns[values.isna().any()].tolist()}")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        problems.append("non-finite feature values")
    unsigned = values.drop(columns=[c for c in SIGNED_FEATURES if c in values.columns])
    if (unsigned < 0).any().any():
        problems.append(f"negative values in {unsigned.columns[(unsigned < 0).any()].tolist()}")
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
    domains: dict[tuple[str, str], str] | None = None,
    xt_grid: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate player-match rows into labelled player-season features.

    Args:
        domains: ``(competition_name, season_name) -> domain``; unknown pairs get ``"unknown"``.
        xt_grid: learned expected-threat grid used for the threat feature.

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

    player_match = player_match.copy()
    for column in NETWORK_COLUMNS:
        if column not in player_match.columns:
            player_match[column] = 0.0
        player_match[f"{column}_wsum"] = player_match[column] * player_match["minutes"]
    wsum_columns = [f"{c}_wsum" for c in NETWORK_COLUMNS]
    agg = player_match.groupby(KEY)[list(COUNT_COLUMNS) + wsum_columns + ["minutes"]].sum()
    agg["matches"] = player_match.groupby(KEY)["match_id"].nunique()
    agg["player_name"] = player_match.groupby(KEY)["player_name"].first()
    team_minutes = player_match.groupby(KEY + ["team_name"])["minutes"].sum().reset_index()
    agg["team_name"] = (team_minutes.sort_values("minutes")
                        .groupby(KEY).tail(1).set_index(KEY)["team_name"])
    df = agg.join(role_minutes).join(primary).reset_index()

    comp_names = matches.drop_duplicates(["competition_id", "season_id"])[
        ["competition_id", "season_id", "competition_name", "season_name"]]
    df = df.merge(comp_names, on=["competition_id", "season_id"], how="left")

    lookup_domains = domains or {}
    df["domain"] = [lookup_domains.get((c, s), "unknown")
                    for c, s in zip(df["competition_name"], df["season_name"], strict=True)]
    by_domain = cfg.get("min_minutes_by_domain") or {}
    min_minutes = df["domain"].map(lambda d: by_domain.get(d, cfg["min_minutes"]))

    report: dict[str, Any] = {"player_seasons_total": len(df)}
    df = df[df["minutes"] >= min_minutes].copy()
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

    df = add_derived_features(df, xt_grid)
    df["player_key"] = (df["player_id"].astype(str) + "-" + df["competition_id"].astype(str)
                        + "-" + df["season_id"].astype(str))
    columns = (["player_key", "player_id", "player_name", "team_name", "competition_id",
                "season_id", "competition_name", "season_name", "domain", "minutes", "matches",
                "role", "role_share", "primary_position"] + role_cols + ALL_FEATURES
               + ZONE_SHARE_COLUMNS)
    df = df[columns].sort_values("player_key").reset_index(drop=True)
    report["rows"] = len(df)
    report["class_counts"] = df["role"].value_counts().sort_index().to_dict()
    report["competition_counts"] = df["competition_name"].value_counts().to_dict()
    report["domain_counts"] = df["domain"].value_counts().sort_index().to_dict()
    report["domain_class_counts"] = {
        str(d): g["role"].value_counts().sort_index().to_dict() for d, g in df.groupby("domain")}
    return df, report


def main() -> None:
    """Entry point: ``python -m pipelines.features``."""
    paths: Paths = get_paths()
    params = load_params()
    cfg = params["features"]
    with stage_run("features") as stage:
        player_match = pd.read_parquet(paths.interim / "player_match.parquet")
        positions = pd.read_parquet(paths.interim / "player_positions.parquet")
        matches = pd.read_parquet(paths.interim / "matches.parquet")
        xt_grid = grid_from_payload(read_json(paths.interim / "xt_grid.json"))
        df, report = build_features(player_match, positions, matches, cfg,
                                    domain_lookup(params), xt_grid)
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
