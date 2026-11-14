"""Shared fixtures: a tiny synthetic StatsBomb match and an isolated repository layout."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pipelines.common.config import Paths
from pipelines.feature_catalog import FEATURE_GROUPS

MATCH = {"match_id": 1001, "competition_id": 2, "season_id": 27}


@pytest.fixture(autouse=True)
def _no_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests offline: no MLflow server, no Pushgateway."""
    monkeypatch.setenv("FIQ_DISABLE_TRACKING", "1")
    monkeypatch.delenv("PUSHGATEWAY_URL", raising=False)
    monkeypatch.setenv("GIT_COMMIT", "testcommit")


def _event(idx: int, kind: str, player: int | None, minute: int, location: list[float] | None,
           **detail: Any) -> dict[str, Any]:
    """Build a minimal StatsBomb event."""
    event: dict[str, Any] = {
        "id": f"e{idx}", "index": idx, "period": 1 if minute < 45 else 2, "minute": minute,
        "second": 0, "type": {"name": kind}, "team": {"id": 1, "name": "Team A"},
    }
    if player is not None:
        event["player"] = {"id": player, "name": f"P{player}"}
    if location is not None:
        event["location"] = location
    event.update(detail)
    return event


def make_events() -> list[dict[str, Any]]:
    """Events with known counts for players 101 (forward) and 102 (defender)."""
    return [
        _event(1, "Pass", 101, 1, [50, 40], **{"pass": {"end_location": [70, 40], "length": 20}}),
        _event(2, "Pass", 101, 2, [60, 40], **{"pass": {"end_location": [80, 40], "length": 40,
                                                        "outcome": {"name": "Incomplete"}}}),
        _event(3, "Pass", 101, 3, [90, 10], **{"pass": {"end_location": [110, 40], "length": 36,
                                                        "cross": True, "shot_assist": True}}),
        _event(4, "Ball Receipt*", 101, 4, [105, 40]),
        _event(5, "Carry", 101, 5, [60, 10], carry={"end_location": [75, 10]}),
        _event(6, "Dribble", 101, 6, [80, 20], dribble={"outcome": {"name": "Complete"}}),
        _event(7, "Shot", 101, 7, [110, 40], shot={"statsbomb_xg": 0.3, "outcome": {"name": "Goal"},
                                                   "type": {"name": "Open Play"}}),
        _event(8, "Shot", 101, 8, [108, 40], shot={"statsbomb_xg": 0.76,
                                                   "outcome": {"name": "Goal"},
                                                   "type": {"name": "Penalty"}}),
        _event(9, "Pressure", 101, 9, [70, 30]),
        _event(10, "Clearance", 102, 10, [10, 40], clearance={"aerial_won": True}),
        _event(11, "Interception", 102, 11, [20, 40]),
        _event(12, "Duel", 102, 12, [25, 40], duel={"type": {"name": "Tackle"},
                                                    "outcome": {"name": "Won"}}),
        _event(13, "Ball Recovery", 102, 13, [30, 40]),
        _event(14, "Ball Recovery", 102, 14, [30, 40], ball_recovery={"recovery_failure": True}),
        _event(15, "Block", 102, 15, [15, 40]),
        _event(16, "Foul Committed", 102, 16, [35, 40]),
        _event(17, "Dispossessed", 102, 17, [40, 40]),
        _event(18, "Half End", None, 90, None),
    ]


def _player(pid: int, positions: list[tuple[str, str, str | None]]) -> dict[str, Any]:
    """Build a lineup entry with position spells ``(position, from, to)``."""
    return {
        "player_id": pid, "player_name": f"Player {pid}", "player_nickname": None,
        "positions": [{"position": p, "from": start, "to": end} for p, start, end in positions],
    }


def make_lineups() -> list[dict[str, Any]]:
    """Two teams of at least 11 players, including a substitution and an unused substitute."""
    team_a = [
        _player(101, [("Center Forward", "00:00", None)]),
        _player(102, [("Center Back", "00:00", "60:00"), ("Left Back", "60:00", None)]),
        _player(103, [("Right Wing", "60:00", None)]),
        _player(104, []),
    ] + [_player(110 + i, [("Center Midfield", "00:00", None)]) for i in range(9)]
    team_b = [_player(200 + i, [("Center Back", "00:00", None)]) for i in range(11)]
    return [{"team_name": "Team A", "lineup": team_a}, {"team_name": "Team B", "lineup": team_b}]


@pytest.fixture
def match_data() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """(match, events, lineups) for the synthetic match."""
    return dict(MATCH), make_events(), make_lineups()


def _write_gz(path: Path, data: Any) -> None:
    """Write gzip JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(json.dumps(data).encode("utf-8"))


@pytest.fixture
def raw_repo(tmp_path: Path) -> Paths:
    """A temporary repository with raw files and a manifest for two copies of the match."""
    paths = Paths(root=tmp_path)
    manifest = []
    for match_id in (1001, 1002):
        _write_gz(paths.raw_events / f"{match_id}.json.gz", make_events())
        _write_gz(paths.raw_lineups / f"{match_id}.json.gz", make_lineups())
        manifest.append({**MATCH, "match_id": match_id, "competition_name": "Premier League",
                         "season_name": "2015/2016"})
    paths.raw.mkdir(parents=True, exist_ok=True)
    (paths.manifest).write_text(json.dumps(manifest), encoding="utf-8")
    return paths


ROLES = ["CB", "FB", "DM", "CM", "AM", "W", "CF"]


@pytest.fixture
def synthetic_features() -> pd.DataFrame:
    """Separable synthetic feature table: each role has its own feature mean."""
    rng = np.random.default_rng(0)
    features = [f for group in FEATURE_GROUPS.values() for f in group]
    rows = []
    for r, role in enumerate(ROLES):
        for i in range(30):
            values = rng.normal(loc=r, scale=0.3, size=len(features)).clip(min=0)
            row = dict(zip(features, values, strict=True))
            for ratio in ("pass_completion", "dribble_success", "pass_share", "receive_share",
                          "betweenness", "zone_entropy", "def_third_share", "att_third_share",
                          "central_share"):
                row[ratio] = min(row[ratio] / 10, 1.0)
            row["avg_x"] = 10 + r * 15
            row["avg_width"] = min(row["avg_width"] * 5, 40)
            row.update({"role": role, "player_id": r * 1000 + i,
                        "player_key": f"{r * 1000 + i}-2-27"})
            rows.append(row)
    return pd.DataFrame(rows)
