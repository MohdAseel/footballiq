"""Pure functions that turn one StatsBomb match (events + lineups) into per-player rows.

No Ray, file or network code lives here, so every rule is unit-testable on small fixtures.
StatsBomb pitch coordinates are 120 x 80 yards and each event is oriented so that the acting
team attacks towards x = 120.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

PITCH_CENTRE_Y = 40.0
BOX_X_MIN, BOX_Y_MIN, BOX_Y_MAX = 102.0, 18.0, 62.0
PROGRESSIVE_MIN_GAIN = 10.0     # yards gained towards goal
PROGRESSIVE_MIN_END_X = 60.0    # must end in the opponent half
LONG_PASS_MIN_LENGTH = 32.0     # roughly 30 metres
SET_PIECE_PASS_TYPES = frozenset({"Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"})
ON_TARGET_OUTCOMES = frozenset({"Goal", "Saved", "Saved To Post"})
WON_DUEL_OUTCOMES = frozenset({"Won", "Success", "Success In Play", "Success Out"})
MAX_REGULAR_PERIOD = 4          # periods 1-4; 5 is a penalty shoot-out

# Raw per-match counters produced for every player (summed later across a season).
COUNT_COLUMNS: tuple[str, ...] = (
    "goals", "npxg", "shots", "shots_on_target", "key_passes", "assists",
    "passes_att", "passes_cmp", "progressive_passes", "long_passes", "crosses",
    "through_balls", "passes_into_box",
    "receipts", "touches_in_box", "carries", "progressive_carries",
    "dribbles_att", "dribbles_cmp", "ball_losses",
    "tackles", "tackles_won", "interceptions", "clearances", "blocks", "pressures",
    "ball_recoveries", "aerials_won", "fouls_committed", "fouls_won",
    "loc_n", "loc_sum_x", "loc_sum_x2", "loc_sum_y", "loc_sum_y2", "loc_sum_width",
)


def clock_to_minutes(clock: str | None) -> float | None:
    """Convert a StatsBomb lineup clock ``"MM:SS"`` (cumulative match time) to minutes."""
    if not clock:
        return None
    minutes, seconds = clock.split(":")
    return int(minutes) + int(seconds) / 60.0


def match_end_minutes(events: list[dict[str, Any]]) -> float:
    """Return the match clock (in minutes) of the last event in regular or extra time."""
    end = 0.0
    for event in events:
        if event.get("period", 1) <= MAX_REGULAR_PERIOD:
            end = max(end, event.get("minute", 0) + event.get("second", 0) / 60.0)
    return end


def in_box(location: list[float] | None) -> bool:
    """True when ``location`` lies in the opponent penalty area."""
    return bool(location) and location[0] >= BOX_X_MIN and BOX_Y_MIN <= location[1] <= BOX_Y_MAX


def is_progressive(start: list[float] | None, end: list[float] | None) -> bool:
    """True when the ball moves at least 10 yards towards goal and ends in the opponent half."""
    if not start or not end:
        return False
    return end[0] - start[0] >= PROGRESSIVE_MIN_GAIN and end[0] >= PROGRESSIVE_MIN_END_X


def position_minutes(
    lineups: list[dict[str, Any]], end_minutes: float
) -> list[dict[str, Any]]:
    """Minutes each player spent in each StatsBomb position.

    A position spell without an end time lasts until the final whistle (``end_minutes``).
    """
    rows: list[dict[str, Any]] = []
    for team in lineups:
        for player in team.get("lineup", []):
            for spell in player.get("positions", []):
                start = clock_to_minutes(spell.get("from")) or 0.0
                stop = clock_to_minutes(spell.get("to"))
                stop = end_minutes if stop is None else stop
                minutes = max(0.0, stop - start)
                if minutes > 0:
                    rows.append({
                        "player_id": player["player_id"],
                        "position": spell["position"],
                        "minutes": round(minutes, 3),
                    })
    return rows


def _empty_counts() -> dict[str, float]:
    """A zeroed counter row."""
    return dict.fromkeys(COUNT_COLUMNS, 0.0)


def _record_location(stats: dict[str, float], location: list[float]) -> None:
    """Accumulate sums used later for mean/std of action locations."""
    x, y = float(location[0]), float(location[1])
    stats["loc_n"] += 1
    stats["loc_sum_x"] += x
    stats["loc_sum_x2"] += x * x
    stats["loc_sum_y"] += y
    stats["loc_sum_y2"] += y * y
    stats["loc_sum_width"] += abs(y - PITCH_CENTRE_Y)


def _count_pass(stats: dict[str, float], event: dict[str, Any]) -> None:
    """Update pass-related counters."""
    detail = event.get("pass", {})
    pass_type = (detail.get("type") or {}).get("name")
    complete = "outcome" not in detail
    stats["passes_att"] += 1
    stats["passes_cmp"] += complete
    if detail.get("shot_assist") or detail.get("goal_assist"):
        stats["key_passes"] += 1
    if detail.get("goal_assist"):
        stats["assists"] += 1
    if detail.get("cross"):
        stats["crosses"] += 1
    if detail.get("through_ball") or (detail.get("technique") or {}).get("name") == "Through Ball":
        stats["through_balls"] += 1
    if detail.get("length", 0.0) >= LONG_PASS_MIN_LENGTH:
        stats["long_passes"] += 1
    if detail.get("aerial_won"):
        stats["aerials_won"] += 1
    start, end = event.get("location"), detail.get("end_location")
    if complete and pass_type not in SET_PIECE_PASS_TYPES:
        if is_progressive(start, end):
            stats["progressive_passes"] += 1
        if in_box(end) and not in_box(start):
            stats["passes_into_box"] += 1


def _count_event(stats: dict[str, float], event: dict[str, Any]) -> None:
    """Update counters for one event performed by the player owning ``stats``."""
    kind = event["type"]["name"]
    location = event.get("location")
    if location:
        _record_location(stats, location)

    if kind == "Pass":
        _count_pass(stats, event)
    elif kind == "Ball Receipt*":
        if "outcome" not in event.get("ball_receipt", {}):
            stats["receipts"] += 1
            if in_box(location):
                stats["touches_in_box"] += 1
    elif kind == "Carry":
        stats["carries"] += 1
        if is_progressive(location, event.get("carry", {}).get("end_location")):
            stats["progressive_carries"] += 1
    elif kind == "Dribble":
        stats["dribbles_att"] += 1
        if (event.get("dribble", {}).get("outcome") or {}).get("name") == "Complete":
            stats["dribbles_cmp"] += 1
    elif kind == "Shot":
        shot = event.get("shot", {})
        stats["shots"] += 1
        outcome = (shot.get("outcome") or {}).get("name")
        stats["goals"] += outcome == "Goal"
        stats["shots_on_target"] += outcome in ON_TARGET_OUTCOMES
        if (shot.get("type") or {}).get("name") != "Penalty":
            stats["npxg"] += float(shot.get("statsbomb_xg", 0.0))
        if shot.get("aerial_won"):
            stats["aerials_won"] += 1
    elif kind == "Duel":
        duel = event.get("duel", {})
        if (duel.get("type") or {}).get("name") == "Tackle":
            stats["tackles"] += 1
            if (duel.get("outcome") or {}).get("name") in WON_DUEL_OUTCOMES:
                stats["tackles_won"] += 1
    elif kind == "Interception":
        stats["interceptions"] += 1
    elif kind == "Clearance":
        stats["clearances"] += 1
        if event.get("clearance", {}).get("aerial_won"):
            stats["aerials_won"] += 1
    elif kind == "Block":
        stats["blocks"] += 1
    elif kind == "Pressure":
        stats["pressures"] += 1
    elif kind == "Ball Recovery":
        if not event.get("ball_recovery", {}).get("recovery_failure"):
            stats["ball_recoveries"] += 1
    elif kind == "Foul Committed":
        stats["fouls_committed"] += 1
    elif kind == "Foul Won":
        stats["fouls_won"] += 1
    elif kind in ("Miscontrol", "Dispossessed"):
        stats["ball_losses"] += 1
        if event.get("miscontrol", {}).get("aerial_won"):
            stats["aerials_won"] += 1


def player_event_counts(events: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    """Aggregate event counters per player id for one match."""
    per_player: dict[int, dict[str, float]] = defaultdict(_empty_counts)
    for event in events:
        player = event.get("player")
        if not player or event.get("period", 1) > MAX_REGULAR_PERIOD:
            continue
        _count_event(per_player[player["id"]], event)
    return dict(per_player)


def process_match(
    match: dict[str, Any], events: list[dict[str, Any]], lineups: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build per-player rows and per-position minute rows for one match.

    Returns:
        ``(player_rows, position_rows)``. Only players who were on the pitch are included.
    """
    end = match_end_minutes(events)
    positions = position_minutes(lineups, end)
    minutes_by_player: dict[int, float] = defaultdict(float)
    for row in positions:
        minutes_by_player[row["player_id"]] += row["minutes"]
        row["match_id"] = match["match_id"]

    counts = player_event_counts(events)
    player_rows: list[dict[str, Any]] = []
    for team in lineups:
        for player in team.get("lineup", []):
            pid = player["player_id"]
            if minutes_by_player.get(pid, 0.0) <= 0:
                continue  # unused substitute
            row: dict[str, Any] = {
                "match_id": match["match_id"],
                "competition_id": match["competition_id"],
                "season_id": match["season_id"],
                "player_id": pid,
                "player_name": player.get("player_nickname") or player["player_name"],
                "team_name": team.get("team_name"),
                "minutes": round(minutes_by_player[pid], 3),
            }
            row.update(counts.get(pid, _empty_counts()))
            player_rows.append(row)
    return player_rows, positions
