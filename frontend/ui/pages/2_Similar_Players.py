"""Similar Players: statistically closest players, with a radar comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import call, filter_controls, footer, player_picker, radar_chart, setup_page

RADAR_FEATURES = ["npxg_p90", "key_passes_p90", "passes_att_p90", "progressive_passes_p90",
                  "crosses_p90", "dribbles_att_p90", "tackles_p90", "interceptions_p90",
                  "clearances_p90", "aerials_won_p90"]


def main() -> None:
    """Render the similarity page."""
    client = setup_page("Similar Players", "similar_players")
    key = player_picker(client, key="similar")
    if not key:
        footer()
        return
    cols = st.columns([2, 1])
    k = cols[0].slider("How many players to show", 5, 25, 10)
    same_role = cols[1].toggle("Only the same role", value=False)
    with st.expander("Filter the similar players"):
        filters = filter_controls(client, "similar")
    result = call(client.similar, key, k, same_role, **filters)
    if not result:
        footer()
        return
    if not result["results"]:
        st.info("No similar players found with these settings.")
        footer()
        return
    table = pd.DataFrame(result["results"])
    st.dataframe(
        table[["player_name", "team_name", "competition_name", "role_label", "minutes",
               "similarity"]],
        hide_index=True, width="stretch",
        column_config={
            "player_name": "Player", "team_name": "Team", "competition_name": "League",
            "role_label": "Role",
            "minutes": st.column_config.NumberColumn("Minutes", format="%.0f"),
            "similarity": st.column_config.ProgressColumn("Similarity", min_value=0,
                                                          max_value=100, format="%.0f%%"),
        })

    st.subheader("Compare side by side")
    choice = st.selectbox("Compare with", result["results"],
                          format_func=lambda p: f"{p['player_name']} ({p['similarity']:.0f}%)")
    base = call(client.player_profile, key)
    other = call(client.player_profile, choice["player_key"])
    if base and other:
        pick = [f for f in base["features"] if f["feature"] in RADAR_FEATURES]
        pick_other = [f for f in other["features"] if f["feature"] in RADAR_FEATURES]
        st.plotly_chart(radar_chart(pick, name=base["player"]["player_name"], compare=pick_other,
                                    compare_name=other["player"]["player_name"]),
                        width="stretch")
    footer()


main()
