"""Out of Position: players whose statistics point to a different role than the listed one."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import call, footer, setup_page


def main() -> None:
    """Render the insights page."""
    client = setup_page("Out of Position", "out_of_position")
    st.markdown("Players whose statistics look like a **different role** from the position they "
                "were listed in. Each player is scored by a model that never saw them during "
                "training, so these are honest second opinions.")
    options = call(client.filters) or {"competitions": []}
    cols = st.columns([2, 2, 1])
    competition = cols[0].selectbox("Competition", ["All"] + options["competitions"])
    confidence = cols[1].slider("Minimum model confidence", 50, 95, 70, step=5,
                                format="%d%%")
    limit = cols[2].number_input("Show up to", min_value=5, max_value=200, value=30, step=5)
    result = call(client.misfits, None if competition == "All" else competition,
                  confidence / 100, int(limit))
    if not result:
        footer()
        return
    if not result["results"]:
        st.info("No player matches these settings. Try a lower confidence.")
        footer()
        return
    table = pd.DataFrame(result["results"])
    st.caption(f"{result['count']} players found.")
    st.dataframe(
        table[["player_name", "team_name", "competition_name", "season_name", "role_label",
               "predicted_label", "confidence", "minutes"]],
        hide_index=True, width="stretch",
        column_config={
            "player_name": "Player", "team_name": "Team", "competition_name": "Competition",
            "season_name": "Season", "role_label": "Listed as", "predicted_label": "Plays like",
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0,
                                                          max_value=1, format="%.2f"),
            "minutes": st.column_config.NumberColumn("Minutes", format="%.0f"),
        })
    footer()


main()
