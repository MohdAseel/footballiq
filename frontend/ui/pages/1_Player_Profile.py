"""Player Profile: percentile radar and full stat sheet of one player-season."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    GROUP_LABELS,
    call,
    features_table,
    footer,
    pitch_heatmap,
    player_picker,
    radar_chart,
    setup_page,
    timeline_chart,
)

RADAR_FEATURES = ["npxg_p90", "shots_p90", "key_passes_p90", "passes_att_p90",
                  "progressive_passes_p90", "crosses_p90", "dribbles_att_p90",
                  "progressive_carries_p90", "tackles_p90", "interceptions_p90",
                  "clearances_p90", "aerials_won_p90"]


def main() -> None:
    """Render the profile page."""
    client = setup_page("Player Profile", "player_profile")
    key = player_picker(client, key="profile")
    if not key:
        footer()
        return
    profile = call(client.player_profile, key)
    if not profile:
        footer()
        return
    player = profile["player"]
    cols = st.columns(4)
    cols[0].metric("Role (most minutes)", player["role_label"])
    cols[1].metric("Minutes", f"{player['minutes']:.0f}")
    cols[2].metric("Matches", player["matches"])
    cols[3].metric("Main position", profile.get("primary_position") or "—")

    compare = st.radio("Compare percentiles against", ["All players", "Same-role players"],
                       horizontal=True)
    key_name = "percentile_all" if compare == "All players" else "percentile_role"
    radar = [f for f in profile["features"] if f["feature"] in RADAR_FEATURES]
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(radar_chart(radar, key=key_name, name=player["player_name"]),
                        width="stretch")
        st.caption("Each axis shows the percentile: 90% means better than 90% of the group.")
    with right:
        st.subheader("Minutes by role")
        st.bar_chart(profile["role_minutes"], horizontal=True)

    heat_col, time_col = st.columns(2)
    with heat_col:
        st.subheader("Where the player touches the ball")
        heatmap = call(client.heatmap, key)
        if heatmap:
            st.plotly_chart(pitch_heatmap(heatmap), width="stretch")
            st.caption("Share of all touches in each zone. The team attacks to the right.")
    with time_col:
        st.subheader("Role across seasons")
        timeline = call(client.timeline, key)
        if timeline and len(timeline["seasons"]) > 1 and timeline["seasons"][0]["probabilities"]:
            st.plotly_chart(timeline_chart(timeline), width="stretch")
            st.caption("How strongly each season's statistics point to each role.")
        elif timeline:
            st.info("Only one season of this player is in the data, so there is no timeline.")

    st.subheader("Full statistics")
    table = features_table(profile["features"])
    for group in GROUP_LABELS.values():
        part = table[table["group"] == group]
        if part.empty:
            continue
        st.markdown(f"**{group}**")
        st.dataframe(
            part[["label", "value", "role_median", key_name, "description"]],
            hide_index=True, width="stretch",
            column_config={
                "label": "Statistic", "value": st.column_config.NumberColumn("Value",
                                                                              format="%.2f"),
                "role_median": st.column_config.NumberColumn("Typical for role", format="%.2f"),
                key_name: st.column_config.ProgressColumn("Percentile", min_value=0,
                                                          max_value=100, format="%.0f%%"),
                "description": "Meaning",
            })
    footer()


main()
