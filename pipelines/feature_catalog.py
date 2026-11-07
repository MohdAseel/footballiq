"""Model features: groups, display labels and plain-language descriptions.

The catalog is exported into the serving bundle (``feature_meta.json``) so the backend and the
UI can label inputs and explanations without importing pipeline code.
"""

from __future__ import annotations

from typing import Any

FEATURE_GROUPS: dict[str, list[str]] = {
    "attacking": [
        "goals_p90", "npxg_p90", "shots_p90", "shots_on_target_p90",
        "touches_in_box_p90", "key_passes_p90", "assists_p90",
    ],
    "passing": [
        "passes_att_p90", "pass_completion", "progressive_passes_p90", "long_passes_p90",
        "crosses_p90", "through_balls_p90", "passes_into_box_p90",
    ],
    "possession": [
        "receipts_p90", "carries_p90", "progressive_carries_p90", "dribbles_att_p90",
        "dribble_success", "ball_losses_p90",
    ],
    "defending": [
        "tackles_p90", "interceptions_p90", "clearances_p90", "blocks_p90", "pressures_p90",
        "ball_recoveries_p90", "aerials_won_p90", "fouls_committed_p90",
    ],
    "spatial": ["avg_x", "avg_width", "std_x", "std_y"],
}

# Per-90 features are derived from these raw counters (feature name = counter + "_p90").
PER90_SOURCES: tuple[str, ...] = (
    "goals", "npxg", "shots", "shots_on_target", "touches_in_box", "key_passes", "assists",
    "passes_att", "progressive_passes", "long_passes", "crosses", "through_balls",
    "passes_into_box", "receipts", "carries", "progressive_carries", "dribbles_att",
    "ball_losses", "tackles", "interceptions", "clearances", "blocks", "pressures",
    "ball_recoveries", "aerials_won", "fouls_committed",
)

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "goals_p90": ("Goals", "Goals scored per 90 minutes"),
    "npxg_p90": ("Expected goals", "Non-penalty expected goals (shot quality) per 90"),
    "shots_p90": ("Shots", "Shots attempted per 90"),
    "shots_on_target_p90": ("Shots on target", "Shots on target per 90"),
    "touches_in_box_p90": ("Touches in the box", "Balls received inside the opponent box per 90"),
    "key_passes_p90": ("Key passes", "Passes that led directly to a shot per 90"),
    "assists_p90": ("Assists", "Passes that led directly to a goal per 90"),
    "passes_att_p90": ("Passes", "Passes attempted per 90"),
    "pass_completion": ("Pass accuracy", "Share of passes that reached a team-mate (0-1)"),
    "progressive_passes_p90": ("Forward passes", "Passes moving the ball 10+ yards toward goal"),
    "long_passes_p90": ("Long passes", "Passes of 30+ metres per 90"),
    "crosses_p90": ("Crosses", "Crosses into the box per 90"),
    "through_balls_p90": ("Through balls", "Passes played in behind the defence per 90"),
    "passes_into_box_p90": ("Passes into the box", "Completed passes into the opponent box"),
    "receipts_p90": ("Ball receptions", "Times the player received the ball per 90"),
    "carries_p90": ("Carries", "Times the player ran with the ball per 90"),
    "progressive_carries_p90": ("Forward runs with ball", "Carries 10+ yards toward goal"),
    "dribbles_att_p90": ("Dribbles", "Take-ons attempted per 90"),
    "dribble_success": ("Dribble success", "Share of take-ons completed (0-1)"),
    "ball_losses_p90": ("Ball losses", "Miscontrols and dispossessions per 90"),
    "tackles_p90": ("Tackles", "Tackles attempted per 90"),
    "interceptions_p90": ("Interceptions", "Passes intercepted per 90"),
    "clearances_p90": ("Clearances", "Defensive clearances per 90"),
    "blocks_p90": ("Blocks", "Shots or passes blocked per 90"),
    "pressures_p90": ("Pressing actions", "Times the player pressed an opponent per 90"),
    "ball_recoveries_p90": ("Ball recoveries", "Loose balls won per 90"),
    "aerials_won_p90": ("Aerial duels won", "Headers won per 90"),
    "fouls_committed_p90": ("Fouls", "Fouls committed per 90"),
    "avg_x": ("Pitch depth", "Average distance up the pitch (0 = own goal, 120 = opponent goal)"),
    "avg_width": ("Pitch width", "Average distance from the centre line (0 = central, 40 = wing)"),
    "std_x": ("Vertical range", "How much the player moves up and down the pitch"),
    "std_y": ("Horizontal range", "How much the player moves across the pitch"),
}

ROLE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "CB": ("Centre-Back", "Central defender: clears, blocks and wins headers near the own box."),
    "FB": ("Full-Back", "Wide defender who also supports attacks with runs and crosses."),
    "DM": ("Defensive Midfielder", "Shields the defence: tackles, intercepts, recycles the ball."),
    "CM": ("Central Midfielder", "Links defence and attack with high passing volume."),
    "AM": ("Attacking Midfielder", "Creates chances between the lines with key passes."),
    "W": ("Winger", "Attacks down the flanks: dribbles, crosses and cuts inside."),
    "CF": ("Centre-Forward", "Main goal threat: shots, box touches and finishing."),
    "GK": ("Goalkeeper", "Goalkeeper."),
}


def selected_features(groups: list[str]) -> list[str]:
    """Return the ordered feature list for the requested groups.

    Raises:
        KeyError: if a group name is unknown.
    """
    features: list[str] = []
    for group in groups:
        if group not in FEATURE_GROUPS:
            raise KeyError(f"Unknown feature group '{group}'. Known: {list(FEATURE_GROUPS)}")
        features.extend(FEATURE_GROUPS[group])
    return features


def feature_group_of(feature: str) -> str:
    """Return the group a feature belongs to."""
    for group, names in FEATURE_GROUPS.items():
        if feature in names:
            return group
    raise KeyError(feature)


def catalog_payload(features: list[str]) -> list[dict[str, Any]]:
    """Describe ``features`` for the serving bundle (name, group, label, description)."""
    return [
        {
            "name": name,
            "group": feature_group_of(name),
            "label": FEATURE_LABELS[name][0],
            "description": FEATURE_LABELS[name][1],
        }
        for name in features
    ]
