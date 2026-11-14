"""Pure functions that turn one StatsBomb match (events + lineups) into per-player rows.

No Ray, file or network code lives here, so every rule is unit-testable on small fixtures.
StatsBomb pitch coordinates are 120 x 80 yards and each event is oriented so that the acting
team attacks towards x = 120.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

PITCH_CENTRE_Y = 40.0
BOX_X_MIN, BOX_Y_MIN, BOX_Y_MAX = 102.0, 18.0, 62.0
PROGRESSIVE_MIN_GAIN = 10.0     # yards gained towards goal
PROGRESSIVE_MIN_END_X = 60.0    # must end in the opponent half
LONG_PASS_MIN_LENGTH = 32.0     # roughly 30 metres
SET_PIECE_PASS_TYPES = frozenset({"Corner", "Free Kick", "Throw-in", "Kick Off", "Goal Kick"})
ON_TARGET_OUTCOMES = frozenset({"Goal", "Saved", "Saved To Post"})
WON_DUEL_OUTCOMES = frozenset({"Won", "Success", "Success In Play", "Success Out"})
MAX_REGULAR_PERIOD = 4          # periods 1-4; 5 is a penalty shoot-out
FINAL_THIRD_X = 80.0
OPPONENT_HALF_X = 60.0
GOAL_X, GOAL_Y = 120.0, 40.0

# Expected-threat (xT) grid: 12 x 8 cells of 10 x 10 yards.
XT_NX, XT_NY = 12, 8
XT_CELLS = XT_NX * XT_NY
# Touch zones for heat maps: 6 bands along the pitch x 3 lanes across it.
ZONE_NX, ZONE_NY = 6, 3
ZONE_COUNT = ZONE_NX * ZONE_NY
ZONE_COLUMNS: tuple[str, ...] = tuple(f"zone_{i:02d}" for i in range(ZONE_COUNT))
XT_NET_COLUMNS: tuple[str, ...] = tuple(f"xtn_{i:02d}" for i in range(XT_CELLS))
# Per-match pass-network values (not counts): averaged over a season weighted by minutes.
NETWORK_COLUMNS: tuple[str, ...] = ("net_pass_share", "net_receive_share", "net_betweenness")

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
    "final_third_entries", "carries_into_box", "counterpressures", "high_regains", "xa",
    "shot_dist_sum",
) + ZONE_COLUMNS + XT_NET_COLUMNS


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


def xt_cell(location: list[float]) -> int:
    """Index of the 10 x 10 yard xT cell containing ``location`` (clamped to the pitch)."""
    cx = min(max(int(float(location[0]) // 10), 0), XT_NX - 1)
    cy = min(max(int(float(location[1]) // 10), 0), XT_NY - 1)
    return cx * XT_NY + cy


def zone_index(location: list[float]) -> int:
    """Index of the touch zone (6 bands x 3 lanes) containing ``location``."""
    zx = min(max(int(float(location[0]) // 20), 0), ZONE_NX - 1)
    zy = min(max(int(float(location[1]) // (80.0 / ZONE_NY)), 0), ZONE_NY - 1)
    return zx * ZONE_NY + zy


def enters_final_third(start: list[float] | None, end: list[float] | None) -> bool:
    """True when the ball moves from outside into the final third (x >= 80)."""
    return bool(start) and bool(end) and start[0] < FINAL_THIRD_X <= end[0]


def shot_distance(location: list[float] | None) -> float:
    """Distance in yards from ``location`` to the centre of the opponent goal."""
    if not location:
        return 0.0
    return math.hypot(GOAL_X - float(location[0]), GOAL_Y - float(location[1]))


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
    """Accumulate sums used later for mean/std of action locations and zone touch counts."""
    x, y = float(location[0]), float(location[1])
    stats[ZONE_COLUMNS[zone_index(location)]] += 1
    stats["loc_n"] += 1
    stats["loc_sum_x"] += x
    stats["loc_sum_x2"] += x * x
    stats["loc_sum_y"] += y
    stats["loc_sum_y2"] += y * y
    stats["loc_sum_width"] += abs(y - PITCH_CENTRE_Y)


def _record_move(stats: dict[str, float], start: list[float] | None,
                 end: list[float] | None) -> None:
    """Record a successful open-play move for the xT-added computation (end cell minus start)."""
    if start and end:
        stats[XT_NET_COLUMNS[xt_cell(start)]] -= 1
        stats[XT_NET_COLUMNS[xt_cell(end)]] += 1


def _count_pass(stats: dict[str, float], event: dict[str, Any],
                shot_xg: dict[str, float]) -> None:
    """Update pass-related counters (``shot_xg`` maps shot ids to non-penalty xG)."""
    detail = event.get("pass", {})
    pass_type = (detail.get("type") or {}).get("name")
    complete = "outcome" not in detail
    stats["passes_att"] += 1
    stats["passes_cmp"] += complete
    if detail.get("shot_assist") or detail.get("goal_assist"):
        stats["key_passes"] += 1
    if detail.get("goal_assist"):
        stats["assists"] += 1
    if detail.get("assisted_shot_id"):
        stats["xa"] += shot_xg.get(detail["assisted_shot_id"], 0.0)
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
        if enters_final_third(start, end):
            stats["final_third_entries"] += 1
        _record_move(stats, start, end)


def _is_high_regain(event: dict[str, Any], kind: str) -> bool:
    """True for a successful ball win in the opponent half."""
    location = event.get("location")
    if not location or location[0] < OPPONENT_HALF_X:
        return False
    if kind == "Ball Recovery":
        return not event.get("ball_recovery", {}).get("recovery_failure")
    if kind == "Interception":
        outcome = (event.get("interception", {}).get("outcome") or {}).get("name")
        return outcome in WON_DUEL_OUTCOMES
    if kind == "Duel":
        duel = event.get("duel", {})
        return ((duel.get("type") or {}).get("name") == "Tackle"
                and (duel.get("outcome") or {}).get("name") in WON_DUEL_OUTCOMES)
    return False


def _count_event(stats: dict[str, float], event: dict[str, Any],
                 shot_xg: dict[str, float]) -> None:
    """Update counters for one event performed by the player owning ``stats``."""
    kind = event["type"]["name"]
    location = event.get("location")
    if location:
        _record_location(stats, location)

    if _is_high_regain(event, kind):
        stats["high_regains"] += 1

    if kind == "Pass":
        _count_pass(stats, event, shot_xg)
    elif kind == "Ball Receipt*":
        if "outcome" not in event.get("ball_receipt", {}):
            stats["receipts"] += 1
            if in_box(location):
                stats["touches_in_box"] += 1
    elif kind == "Carry":
        stats["carries"] += 1
        end = event.get("carry", {}).get("end_location")
        if is_progressive(location, end):
            stats["progressive_carries"] += 1
        if in_box(end) and not in_box(location):
            stats["carries_into_box"] += 1
        if enters_final_third(location, end):
            stats["final_third_entries"] += 1
        _record_move(stats, location, end)
    elif kind == "Dribble":
        stats["dribbles_att"] += 1
        if (event.get("dribble", {}).get("outcome") or {}).get("name") == "Complete":
            stats["dribbles_cmp"] += 1
    elif kind == "Shot":
        shot = event.get("shot", {})
        stats["shots"] += 1
        stats["shot_dist_sum"] += shot_distance(location)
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
        if event.get("counterpress"):
            stats["counterpressures"] += 1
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


def shot_xg_lookup(events: list[dict[str, Any]]) -> dict[str, float]:
    """Map every non-penalty shot id to its StatsBomb xG (penalties count 0)."""
    lookup: dict[str, float] = {}
    for event in events:
        if event["type"]["name"] == "Shot":
            shot = event.get("shot", {})
            penalty = (shot.get("type") or {}).get("name") == "Penalty"
            lookup[event["id"]] = 0.0 if penalty else float(shot.get("statsbomb_xg", 0.0))
    return lookup


def player_event_counts(events: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    """Aggregate event counters per player id for one match."""
    per_player: dict[int, dict[str, float]] = defaultdict(_empty_counts)
    shot_xg = shot_xg_lookup(events)
    for event in events:
        player = event.get("player")
        if not player or event.get("period", 1) > MAX_REGULAR_PERIOD:
            continue
        _count_event(per_player[player["id"]], event, shot_xg)
    return dict(per_player)


def _open_play_move(event: dict[str, Any]) -> tuple[list[float], list[float] | None] | None:
    """Return ``(start, end_or_None)`` for an open-play pass or carry; ``end`` is None on failure.

    ``None`` is returned for events that are not open-play moves.
    """
    kind = event["type"]["name"]
    start = event.get("location")
    if not start:
        return None
    if kind == "Carry":
        return start, event.get("carry", {}).get("end_location")
    if kind == "Pass":
        detail = event.get("pass", {})
        if (detail.get("type") or {}).get("name") in SET_PIECE_PASS_TYPES:
            return None
        return start, (None if "outcome" in detail else detail.get("end_location"))
    return None


def xt_counts(events: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Label-free counts for learning the xT grid from one match.

    Returns arrays ``shots``, ``goals``, ``moves`` (move attempts, length 96) and ``transitions``
    (96 x 96 successful moves from start cell to end cell).
    """
    shots = np.zeros(XT_CELLS)
    goals = np.zeros(XT_CELLS)
    moves = np.zeros(XT_CELLS)
    transitions = np.zeros((XT_CELLS, XT_CELLS))
    for event in events:
        if event.get("period", 1) > MAX_REGULAR_PERIOD:
            continue
        if event["type"]["name"] == "Shot" and event.get("location"):
            shot = event.get("shot", {})
            if (shot.get("type") or {}).get("name") == "Penalty":
                continue
            cell = xt_cell(event["location"])
            shots[cell] += 1
            goals[cell] += (shot.get("outcome") or {}).get("name") == "Goal"
            continue
        move = _open_play_move(event)
        if move is None:
            continue
        start, end = move
        cell = xt_cell(start)
        moves[cell] += 1
        if end:
            transitions[cell, xt_cell(end)] += 1
    return {"shots": shots, "goals": goals, "moves": moves, "transitions": transitions}


def betweenness(weights: np.ndarray) -> np.ndarray:
    """Normalised betweenness centrality of a small directed, weighted pass network.

    Edge length is ``1 / passes`` (frequent links are short). Shortest paths come from
    Floyd-Warshall with next-hop reconstruction; with real-valued lengths ties are rare, so one
    shortest path per pair is counted.
    """
    n = weights.shape[0]
    if n < 3:
        return np.zeros(n)
    with np.errstate(divide="ignore"):
        dist = np.where(weights > 0, 1.0 / np.maximum(weights, 1e-12), np.inf)
    np.fill_diagonal(dist, 0.0)
    nxt = np.where(np.isfinite(dist), np.arange(n)[None, :], -1)
    for k in range(n):
        via = dist[:, [k]] + dist[[k], :]
        better = via < dist
        dist = np.where(better, via, dist)
        nxt = np.where(better, nxt[:, [k]], nxt)
    score = np.zeros(n)
    for s in range(n):
        for t in range(n):
            if s == t or nxt[s, t] < 0:
                continue
            node = nxt[s, t]
            while node != t:
                score[node] += 1
                node = nxt[node, t]
    return score / ((n - 1) * (n - 2))


def pass_network(events: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    """Per-player pass-network values for one match, computed within each team.

    ``net_pass_share`` and ``net_receive_share`` are the player's share of the team's completed
    passes made and received; ``net_betweenness`` measures how often the player lies on the
    shortest passing route between two team-mates.
    """
    edges: dict[str, dict[tuple[int, int], float]] = defaultdict(lambda: defaultdict(float))
    for event in events:
        if event["type"]["name"] != "Pass" or event.get("period", 1) > MAX_REGULAR_PERIOD:
            continue
        detail = event.get("pass", {})
        recipient = (detail.get("recipient") or {}).get("id")
        if "outcome" in detail or recipient is None or not event.get("player"):
            continue
        team = (event.get("team") or {}).get("name", "")
        edges[team][(event["player"]["id"], recipient)] += 1
    result: dict[int, dict[str, float]] = {}
    for team_edges in edges.values():
        players = sorted({p for pair in team_edges for p in pair})
        index = {p: i for i, p in enumerate(players)}
        matrix = np.zeros((len(players), len(players)))
        for (src, dst), count in team_edges.items():
            matrix[index[src], index[dst]] += count
        total = matrix.sum()
        between = betweenness(matrix)
        for player, i in index.items():
            result[player] = {
                "net_pass_share": float(matrix[i].sum() / total) if total else 0.0,
                "net_receive_share": float(matrix[:, i].sum() / total) if total else 0.0,
                "net_betweenness": float(between[i]),
            }
    return result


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
    network = pass_network(events)
    empty_network = dict.fromkeys(NETWORK_COLUMNS, 0.0)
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
            row.update(network.get(pid, empty_network))
            player_rows.append(row)
    return player_rows, positions
