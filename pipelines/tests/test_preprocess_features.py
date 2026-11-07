"""Tests for the Ray preprocessing, feature and split stages."""

from __future__ import annotations

import pandas as pd
import pytest

from pipelines import features as feat
from pipelines import preprocess_ray, split
from pipelines.common.config import Paths
from pipelines.common.io import read_json
from pipelines.event_stats import COUNT_COLUMNS

ROLES_CFG = {
    "GK": ["Goalkeeper"],
    "CB": ["Center Back"],
    "FB": ["Left Back"],
    "CM": ["Center Midfield"],
    "W": ["Right Wing"],
    "CF": ["Center Forward"],
}


def test_chunk() -> None:
    assert preprocess_ray.chunk(list(range(5)), 2) == [[0, 1], [2, 3], [4]]


def test_parse_batch_reports_failures(raw_repo: Paths) -> None:
    manifest = read_json(raw_repo.manifest) + [{"match_id": 999, "competition_id": 2,
                                                "season_id": 27}]
    result = preprocess_ray.parse_batch(manifest, str(raw_repo.raw_events),
                                        str(raw_repo.raw_lineups))
    assert len(result["failures"]) == 1 and result["failures"][0].startswith("999")
    assert result["events"] == 2 * 18
    assert {r["match_id"] for r in result["players"]} == {1001, 1002}


@pytest.mark.slow
def test_ray_run_matches_sequential(raw_repo: Paths) -> None:
    manifest = read_json(raw_repo.manifest)
    merged, seconds = preprocess_ray.run_ray(manifest, raw_repo, num_workers=1,
                                             matches_per_task=1)
    sequential = preprocess_ray.parse_batch(manifest, str(raw_repo.raw_events),
                                            str(raw_repo.raw_lineups))
    assert seconds > 0
    assert len(merged["players"]) == len(sequential["players"])
    assert merged["events"] == sequential["events"]


def test_role_lookup_rejects_duplicates() -> None:
    assert feat.role_lookup({"CB": ["Center Back"]}) == {"Center Back": "CB"}
    with pytest.raises(ValueError):
        feat.role_lookup({"CB": ["Center Back"], "FB": ["Center Back"]})


def _interim(raw_repo: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Interim tables for the two synthetic matches."""
    manifest = read_json(raw_repo.manifest)
    result = preprocess_ray.parse_batch(manifest, str(raw_repo.raw_events),
                                        str(raw_repo.raw_lineups))
    return (pd.DataFrame(result["players"]), pd.DataFrame(result["positions"]),
            pd.DataFrame(manifest))


def test_build_features_labels_and_per90(raw_repo: Paths) -> None:
    player_match, positions, matches = _interim(raw_repo)
    cfg = {"roles": ROLES_CFG, "min_minutes": 100, "min_role_share": 0.4,
           "exclude_roles": ["GK"]}
    df, report = feat.build_features(player_match, positions, matches, cfg)
    forward = df[df["player_id"] == 101].iloc[0]
    assert forward["role"] == "CF" and forward["minutes"] == pytest.approx(180)
    assert forward["goals_p90"] == pytest.approx(2.0)      # 4 goals in 180 minutes
    assert forward["pass_completion"] == pytest.approx(2 / 3)
    defender = df[df["player_id"] == 102].iloc[0]
    assert defender["role"] == "CB"                          # 120 CB minutes vs 60 FB
    assert defender["role_share"] == pytest.approx(2 / 3)
    assert 103 not in set(df["player_id"])                   # only 60 minutes
    assert report["after_min_minutes"] <= report["player_seasons_total"]


def test_build_features_unknown_position(raw_repo: Paths) -> None:
    player_match, positions, matches = _interim(raw_repo)
    cfg = {"roles": {"CB": ["Center Back"]}, "min_minutes": 0, "min_role_share": 0,
           "exclude_roles": []}
    with pytest.raises(ValueError, match="without a role mapping"):
        feat.build_features(player_match, positions, matches, cfg)


def test_derived_features_handle_zero_attempts() -> None:
    row = {c: 0.0 for c in COUNT_COLUMNS}
    row["minutes"] = 90.0
    out = feat.add_derived_features(pd.DataFrame([row]))
    assert out.loc[0, "pass_completion"] == 0 and out.loc[0, "dribble_success"] == 0
    assert out.loc[0, "avg_x"] == 60.0 and out.loc[0, "std_x"] == 0


def test_quality_checks(synthetic_features: pd.DataFrame) -> None:
    assert feat.quality_checks(synthetic_features, min_class_count=10) == []
    broken = synthetic_features.copy()
    broken.loc[0, "tackles_p90"] = -1
    broken.loc[1, "pass_completion"] = 2
    problems = feat.quality_checks(broken, min_class_count=100)
    assert any("negative" in p for p in problems)
    assert any("pass_completion" in p for p in problems)
    assert any("below 100" in p for p in problems)


def test_group_split_has_no_player_overlap(synthetic_features: pd.DataFrame) -> None:
    df = pd.concat([synthetic_features, synthetic_features.assign(
        player_key=synthetic_features["player_key"] + "b")])  # same players, 2 seasons
    train, test = split.group_split(df, test_size=0.2, seed=1)
    assert not set(train["player_id"]) & set(test["player_id"])
    assert 0.1 < len(test) / len(df) < 0.3
    assert set(test["role"]) == set(df["role"])
