"""Tests for per-match event parsing rules."""

from __future__ import annotations

import pytest

from pipelines.event_stats import (
    clock_to_minutes,
    in_box,
    is_progressive,
    match_end_minutes,
    player_event_counts,
    position_minutes,
    process_match,
)


def test_clock_to_minutes() -> None:
    assert clock_to_minutes("00:00") == 0
    assert clock_to_minutes("62:30") == pytest.approx(62.5)
    assert clock_to_minutes(None) is None


def test_box_and_progressive_rules() -> None:
    assert in_box([105, 40])
    assert not in_box([100, 40])
    assert not in_box([110, 10])
    assert is_progressive([50, 40], [70, 40])
    assert not is_progressive([50, 40], [55, 40])      # gain too small
    assert not is_progressive([20, 40], [40, 40])      # ends in own half
    assert not is_progressive(None, [70, 40])


def test_match_end_uses_last_event(match_data) -> None:
    _, events, _ = match_data
    assert match_end_minutes(events) == pytest.approx(90.0)


def test_position_minutes_handles_substitutions(match_data) -> None:
    _, events, lineups = match_data
    rows = position_minutes(lineups, match_end_minutes(events))
    by_key = {(r["player_id"], r["position"]): r["minutes"] for r in rows}
    assert by_key[(101, "Center Forward")] == pytest.approx(90)
    assert by_key[(102, "Center Back")] == pytest.approx(60)
    assert by_key[(102, "Left Back")] == pytest.approx(30)
    assert by_key[(103, "Right Wing")] == pytest.approx(30)
    assert not any(r["player_id"] == 104 for r in rows)  # unused substitute


def test_forward_counts(match_data) -> None:
    _, events, _ = match_data
    stats = player_event_counts(events)[101]
    assert stats["passes_att"] == 3
    assert stats["passes_cmp"] == 2
    assert stats["progressive_passes"] == 2      # 50->70 and the cross 90->110
    assert stats["passes_into_box"] == 1
    assert stats["crosses"] == 1
    assert stats["key_passes"] == 1
    assert stats["long_passes"] == 2
    assert stats["receipts"] == 1 and stats["touches_in_box"] == 1
    assert stats["progressive_carries"] == 1
    assert stats["dribbles_att"] == 1 and stats["dribbles_cmp"] == 1
    assert stats["shots"] == 2 and stats["goals"] == 2 and stats["shots_on_target"] == 2
    assert stats["npxg"] == pytest.approx(0.3)     # penalty excluded
    assert stats["pressures"] == 1


def test_defender_counts(match_data) -> None:
    _, events, _ = match_data
    stats = player_event_counts(events)[102]
    assert stats["clearances"] == 1 and stats["aerials_won"] == 1
    assert stats["interceptions"] == 1
    assert stats["tackles"] == 1 and stats["tackles_won"] == 1
    assert stats["ball_recoveries"] == 1            # failed recovery excluded
    assert stats["blocks"] == 1 and stats["fouls_committed"] == 1
    assert stats["ball_losses"] == 1
    assert stats["loc_n"] == 8
    assert stats["loc_sum_width"] == 0              # all actions on the centre line


def test_process_match_rows(match_data) -> None:
    match, events, lineups = match_data
    players, positions = process_match(match, events, lineups)
    ids = {row["player_id"] for row in players}
    assert 101 in ids and 103 in ids and 104 not in ids
    forward = next(r for r in players if r["player_id"] == 101)
    assert forward["minutes"] == pytest.approx(90)
    assert forward["competition_id"] == 2 and forward["team_name"] == "Team A"
    assert all(r["match_id"] == 1001 for r in positions)
