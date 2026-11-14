"""Compare Players: two player-seasons side by side (radar, role probabilities, differences)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    call,
    footer,
    player_label,
    probability_bars,
    radar_chart,
    setup_page,
)

RADAR_FEATURES = ["npxg_p90", "xa_p90", "key_passes_p90", "passes_att_p90",
                  "progressive_passes_p90", "crosses_p90", "dribbles_att_p90",
                  "tackles_p90", "interceptions_p90", "aerials_won_p90", "xt_added_p90",
                  "high_regains_p90"]


def pick(client, label: str, key: str) -> dict | None:  # noqa: ANN001
    """Search box and selector for one player-season."""
    query = st.text_input(label, key=f"{key}_query", max_chars=60,
                          placeholder="e.g. Busquets, Kanté")
    if len(query.strip()) < 2:
        st.caption("Type at least two letters.")
        return None
    results = call(client.search_players, query.strip(), 25)
    if not results:
        if results is not None:
            st.warning("No player found. Check the spelling or try the team name.")
        return None
    return st.selectbox("Season", results, format_func=player_label, key=f"{key}_choice")


def main() -> None:
    """Render the comparison page."""
    client = setup_page("Compare Players", "compare_players")
    left, right = st.columns(2)
    with left:
        first = pick(client, "First player", "cmp_a")
    with right:
        second = pick(client, "Second player", "cmp_b")
    if not first or not second:
        st.info("Choose two players to compare them side by side.")
        footer()
        return
    if first["player_key"] == second["player_key"]:
        st.warning("Choose two different player-seasons.")
        footer()
        return
    result = call(client.compare, first["player_key"], second["player_key"])
    if not result:
        footer()
        return
    name_a = result["a"]["player"]["player_name"]
    name_b = result["b"]["player"]["player_name"]
    st.metric("Statistical similarity", f"{result['similarity']:.0f}%")

    radar_a = [f for f in result["a"]["features"] if f["feature"] in RADAR_FEATURES]
    radar_b = [f for f in result["b"]["features"] if f["feature"] in RADAR_FEATURES]
    chart_col, prob_col = st.columns([3, 2])
    with chart_col:
        if radar_a and len(radar_a) == len(radar_b):
            st.plotly_chart(radar_chart(radar_a, name=name_a, compare=radar_b,
                                        compare_name=name_b), width="stretch")
            st.caption("Percentiles among all players: 90% means better than 90% of players.")
    with prob_col:
        st.subheader("How the model sees them")
        if result["probabilities_a"] and result["probabilities_b"]:
            fig = go.Figure([probability_bars(result["probabilities_a"], name_a),
                             probability_bars(result["probabilities_b"], name_b)])
            fig.update_layout(barmode="group", height=360, xaxis={"ticksuffix": "%"},
                              margin={"l": 10, "r": 10, "t": 10, "b": 10},
                              legend={"orientation": "h"})
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("Role probabilities are not available for this model version.")

    st.subheader("Biggest differences")
    table = pd.DataFrame(result["differences"])
    if not table.empty:
        table["higher"] = [name_a if d > 0 else name_b for d in table["difference_sd"]]
        table["gap"] = table["difference_sd"].abs()
        st.dataframe(table[["label", "value_a", "value_b", "higher", "gap"]], hide_index=True,
                     width="stretch", column_config={
                         "label": "Statistic",
                         "value_a": st.column_config.NumberColumn(name_a, format="%.2f"),
                         "value_b": st.column_config.NumberColumn(name_b, format="%.2f"),
                         "higher": "Higher for",
                         "gap": st.column_config.NumberColumn(
                             "Gap (standard deviations)", format="%.1f")})
    footer()


main()
