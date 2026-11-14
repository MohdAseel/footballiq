"""Role Explorer: the typical stat sheet of each role and what sets it apart."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.api_client import ApiClient
from ui.components import GROUP_LABELS, ROLE_COLORS, call, footer, setup_page


@st.cache_data(ttl=600, show_spinner=False)
def load_profiles(_client: ApiClient) -> dict[str, dict[str, Any]]:
    """All role profiles, keyed by role code."""
    return {r["role"]: _client.role_profile(r["role"]) for r in _client.roles()}


def distinctiveness(profiles: dict[str, dict[str, Any]], role: str) -> pd.Series:
    """How far the role's medians are from the average of all roles (in role-spread units)."""
    medians = pd.DataFrame({r: {f["feature"]: f["median"] for f in p["features"]}
                            for r, p in profiles.items()})
    spread = medians.std(axis=1).replace(0, 1)
    labels = {f["feature"]: f["label"] for f in profiles[role]["features"]}
    score = ((medians[role] - medians.mean(axis=1)) / spread).rename(index=labels)
    return score.reindex(score.abs().sort_values(ascending=False).index)


def main() -> None:
    """Render the role explorer."""
    client = setup_page("Role Explorer", "role_explorer")
    profiles = call(load_profiles, client)
    if not profiles:
        footer()
        return
    role = st.selectbox("Role", list(profiles), format_func=lambda r: profiles[r]["label"])
    profile = profiles[role]
    st.markdown(f"### {profile['label']}\n{profile['description']}")
    st.caption(f"Based on {profile['count']} player-seasons.")

    st.subheader("What makes this role different")
    score = distinctiveness(profiles, role).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=score.to_numpy(), y=score.index, orientation="h",
                           marker_color=ROLE_COLORS.get(role, "#1E5B3B")))
    fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      xaxis={"title": "higher (right) or lower (left) than other roles"})
    st.plotly_chart(fig, width="stretch")

    st.subheader("Typical stat sheet")
    table = pd.DataFrame(profile["features"])
    table["group"] = table["group"].map(GROUP_LABELS)
    st.dataframe(
        table[["group", "label", "p25", "median", "p75", "description"]],
        hide_index=True, width="stretch",
        column_config={"group": "Category", "label": "Statistic",
                       "p25": st.column_config.NumberColumn("Low (25%)", format="%.2f"),
                       "median": st.column_config.NumberColumn("Typical", format="%.2f"),
                       "p75": st.column_config.NumberColumn("High (75%)", format="%.2f"),
                       "description": "Meaning"})
    footer()


main()
