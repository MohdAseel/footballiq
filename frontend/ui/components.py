"""Shared UI building blocks: page setup, player picker, charts and result cards."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.config import load_config
from ui.metrics import PAGE_VIEWS, UI_ERRORS, start_metrics_server

# One colour per role, used consistently on every chart.
ROLE_COLORS = {
    "CB": "#1B4F72", "FB": "#2E86C1", "DM": "#117A65", "CM": "#28B463",
    "AM": "#D68910", "W": "#CA6F1E", "CF": "#B03A2E",
}
STATUS_COLORS = {"success": "#A9DFBF", "failed": "#F5B7B1", None: "#E5E8E8"}
GROUP_LABELS = {
    "attacking": "Attacking", "passing": "Passing", "possession": "Ball carrying",
    "defending": "Defending", "spatial": "Position on the pitch",
}
CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.fiq-card {border-radius: 14px; padding: 1.1rem 1.3rem; background: #EEF4F2;
           border-left: 8px solid var(--role-color, #0E7C66); margin-bottom: 0.8rem;}
.fiq-card h2 {margin: 0 0 0.2rem 0; font-size: 1.7rem;}
.fiq-card p {margin: 0.1rem 0;}
.fiq-muted {color: #5B6B70; font-size: 0.9rem;}
.fiq-footer {color: #5B6B70; font-size: 0.8rem; margin-top: 2rem; border-top: 1px solid #DDE5E3;
             padding-top: 0.6rem;}
</style>
"""


def setup_page(title: str, page_id: str) -> ApiClient:
    """Common page setup: config, styles, metrics, header; returns the API client."""
    st.set_page_config(page_title=f"FootballIQ · {title}", page_icon="⚽", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    config = load_config()
    start_metrics_server(config.metrics_port)
    PAGE_VIEWS.labels(page_id).inc()
    st.title(title)
    return get_client()


@st.cache_resource
def get_client() -> ApiClient:
    """One shared API client per UI process."""
    config = load_config()
    return ApiClient(config.api_base_url, timeout=config.request_timeout)


def footer() -> None:
    """Data attribution shown on every page."""
    st.markdown('<div class="fiq-footer">Data: StatsBomb Open Data (2015/16 Premier League, '
                'La Liga, Serie A, Ligue 1). FootballIQ predicts roles from statistics; '
                'results are estimates, not scouting verdicts.</div>', unsafe_allow_html=True)


def show_error(error: ApiError) -> None:
    """Display an API error in plain language."""
    UI_ERRORS.labels(str(error.status or "network")).inc()
    st.error(error.message, icon="⚠️")
    for detail in error.details[:5]:
        st.caption(f"• {detail.get('field', '')}: {detail.get('message', '')}")


def call(func: Any, *args: Any, **kwargs: Any) -> Any | None:
    """Run an API call; show a friendly error and return ``None`` on failure."""
    try:
        return func(*args, **kwargs)
    except ApiError as error:
        show_error(error)
        return None


def player_label(player: dict[str, Any]) -> str:
    """Readable selection label for a player-season."""
    return (f"{player['player_name']} — {player.get('team_name') or '?'} "
            f"({player.get('competition_name', '')} {player.get('season_name', '')}, "
            f"{player['role_label']})")


def player_picker(client: ApiClient, key: str = "picker") -> str | None:
    """Search box + result list; remembers the chosen player across pages."""
    query = st.text_input("Search a player by name or team", key=f"{key}_query",
                          placeholder="e.g. Kanté, Özil, Juventus", max_chars=60)
    if not query.strip():
        remembered = st.session_state.get("player")
        if remembered:
            st.caption(f"Selected: {player_label(remembered)}")
            return remembered["player_key"]
        st.info("Type at least two letters of a player's name or team to start.")
        return None
    if len(query.strip()) < 2:
        st.warning("Please type at least two letters.")
        return None
    results = call(client.search_players, query.strip(), 25)
    if results is None:
        return None
    if not results:
        st.warning("No player found. Check the spelling or try the team name.")
        return None
    choice = st.selectbox("Choose the player", results, format_func=player_label,
                          key=f"{key}_choice")
    st.session_state["player"] = choice
    return choice["player_key"]


def role_card(prediction: dict[str, Any]) -> None:
    """Headline card with the predicted role and confidence."""
    role = prediction["predicted_role"]
    color = ROLE_COLORS.get(role, "#0E7C66")
    name = prediction.get("player_name")
    who = f"{name} plays like a" if name else "Most likely role:"
    st.markdown(
        f'<div class="fiq-card" style="--role-color:{color}"><p class="fiq-muted">{who}</p>'
        f'<h2>{prediction["role_label"]}</h2>'
        f'<p>{prediction["role_description"]}</p>'
        f'<p class="fiq-muted">Confidence: <b>{prediction["confidence"]:.0%}</b></p></div>',
        unsafe_allow_html=True)
    actual = prediction.get("actual_role")
    if actual:
        if actual == role:
            st.success(f"Matches the role this player actually played most ({actual}).")
        else:
            st.warning(f"Most minutes were actually played as {actual}; the statistics look "
                       f"more like a {prediction['role_label']}.")
    alternatives = prediction.get("alternatives") or []
    if alternatives:
        text = ", ".join(f"{a['label']} ({a['probability']:.0%})" for a in alternatives)
        st.markdown(f"**Could also play as:** {text}")


def probability_chart(prediction: dict[str, Any]) -> go.Figure:
    """Horizontal bars of role probabilities."""
    probs = list(reversed(prediction["probabilities"]))
    fig = go.Figure(go.Bar(
        x=[p["probability"] * 100 for p in probs], y=[p["label"] for p in probs],
        orientation="h", marker_color=[ROLE_COLORS.get(p["role"], "#888") for p in probs],
        text=[f"{p['probability']:.0%}" for p in probs], textposition="outside"))
    fig.update_layout(height=300, margin={"l": 10, "r": 30, "t": 10, "b": 10},
                      xaxis={"title": "probability (%)", "range": [0, 110]})
    return fig


def explanation_chart(prediction: dict[str, Any]) -> go.Figure:
    """Bars showing which statistics pushed towards (green) or against (red) the role."""
    items = list(reversed(prediction["explanation"]))
    fig = go.Figure(go.Bar(
        x=[i["contribution"] for i in items], y=[i["label"] for i in items], orientation="h",
        marker_color=["#1E8449" if i["contribution"] >= 0 else "#C0392B" for i in items],
        hovertext=[f"{i['description']}<br>value {i['value']:.2f}" for i in items]))
    fig.update_layout(height=320, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      xaxis={"title": "influence on the predicted role"})
    return fig


def explanation_sentences(prediction: dict[str, Any]) -> list[str]:
    """Plain-language reasons for the top explanation items."""
    sentences = []
    for item in prediction["explanation"][:4]:
        median = item.get("role_median")
        typical = (f" (typical {prediction['role_label']}: {median:.2f})"
                   if median is not None else "")
        verb = "points towards" if item["direction"] == "supports" else "argues against"
        sentences.append(f"**{item['label']}** = {item['value']:.2f}{typical} {verb} "
                         f"this role.")
    return sentences


def show_prediction(prediction: dict[str, Any]) -> None:
    """Full prediction result: card, probabilities and explanation."""
    role_card(prediction)
    left, right = st.columns(2)
    with left:
        st.subheader("How likely is each role?")
        st.plotly_chart(probability_chart(prediction), width="stretch")
    with right:
        st.subheader("Why this role?")
        st.plotly_chart(explanation_chart(prediction), width="stretch")
    for sentence in explanation_sentences(prediction):
        st.markdown(f"- {sentence}")
    method = prediction.get("explanation_method")
    st.caption(f"Model version {prediction.get('model_version')} · explanation method: {method}")


def radar_chart(features: list[dict[str, Any]], key: str = "percentile_all",
                name: str = "Player", compare: list[dict[str, Any]] | None = None,
                compare_name: str = "") -> go.Figure:
    """Percentile radar of a player (optionally against another player)."""
    labels = [f["label"] for f in features]
    fig = go.Figure(go.Scatterpolar(r=[f[key] for f in features] + [features[0][key]],
                                    theta=labels + [labels[0]], fill="toself", name=name,
                                    line_color="#0E7C66"))
    if compare:
        fig.add_trace(go.Scatterpolar(r=[f[key] for f in compare] + [compare[0][key]],
                                      theta=labels + [labels[0]], fill="toself",
                                      name=compare_name, line_color="#CA6F1E", opacity=0.6))
    fig.update_layout(polar={"radialaxis": {"range": [0, 100], "ticksuffix": "%"}},
                      height=430, margin={"l": 40, "r": 40, "t": 30, "b": 30},
                      showlegend=bool(compare))
    return fig


def dag_dot(dag: dict[str, Any]) -> str:
    """Graphviz DOT source of the pipeline, nodes coloured by last status."""
    lines = ["digraph pipeline {", "rankdir=LR;",
             'node [shape=box, style="rounded,filled", fontname="Helvetica"];']
    for node in dag["nodes"]:
        color = STATUS_COLORS.get(node["status"], STATUS_COLORS[None])
        label = f"{node['id']}\\n{node['status'] or 'not run'}"
        lines.append(f'"{node["id"]}" [label="{label}", fillcolor="{color}"];')
    for edge in dag["edges"]:
        lines.append(f'"{edge["source"]}" -> "{edge["target"]}";')
    lines.append("}")
    return "\n".join(lines)


def features_table(features: list[dict[str, Any]]) -> pd.DataFrame:
    """Feature table with readable column names."""
    frame = pd.DataFrame(features)
    frame["group"] = frame["group"].map(GROUP_LABELS)
    return frame
