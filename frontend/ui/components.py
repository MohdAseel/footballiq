"""Shared UI building blocks: page setup, player picker, charts and result cards."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.config import load_config
from ui.metrics import PAGE_VIEWS, UI_ERRORS, start_metrics_server

# Design tokens. Role colours encode the pitch: cool blues for defenders, greens for the
# midfield, warm oranges and reds for attackers, so a colour also says where a role plays.
INK = "#14213D"
PAPER = "#F7F8F6"
PITCH = "#1E5B3B"
PITCH_DEEP = "#163F2B"
HIGHLIGHT = "#F2C230"  # marks the predicted role only
MUTED = "#5A6472"
RULE = "#DCE1DA"
SUPPORTS = "#2E6B4F"
OPPOSES = "#A4483B"
ROLE_COLORS = {
    "CB": "#1D3F6E", "FB": "#3A7CA5", "DM": "#2E6B4F", "CM": "#5C9E6E",
    "AM": "#C0761A", "W": "#D9461F", "CF": "#9B1C31",
}
# Where each role stands in a 4-4-2-like shape on a 120 x 80 pitch (attacking to the right).
ROLE_SPOTS = {
    "CB": [(18, 30), (18, 50)], "FB": [(30, 10), (30, 70)], "DM": [(42, 40)],
    "CM": [(58, 40)], "AM": [(77, 40)], "W": [(85, 10), (85, 70)], "CF": [(101, 40)],
}
STATUS_COLORS = {"success": "#CFE6D6", "failed": "#F2C9C2", None: "#E4E7E2"}
GROUP_LABELS = {
    "attacking": "Attacking", "passing": "Passing", "possession": "Ball carrying",
    "defending": "Defending", "spatial": "Position on the pitch",
    "progression": "Moving the ball forward", "threat": "Threat created",
    "network": "Role in the passing network", "zones": "Where touches happen",
    "pressing": "Pressing", "chance": "Chance creation",
}
DOMAIN_LABELS = {"club_full": "Full league seasons", "club_team": "Single-club seasons",
                 "tournament": "International tournaments"}
# Display face for headings, role names and big numbers; body text keeps Streamlit's Source Sans.
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Big+Shoulders+Display:wght@600;700;800&display=swap');
:root {{ --fiq-display: 'Big Shoulders Display', 'Arial Narrow', 'Roboto Condensed', sans-serif; }}
.block-container {{ padding-top: 1.2rem; max-width: 1180px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.stApp h1, .stApp h2, .stApp h3 {{ font-family: var(--fiq-display); color: {INK};
  letter-spacing: 0.01em; text-wrap: balance; }}
.stApp h1 {{ font-size: 2.9rem; font-weight: 800; line-height: 1; padding-top: 0.2rem; }}
.stApp h2 {{ font-weight: 700; }}
.stApp h3 {{ font-size: 1.55rem; font-weight: 700; }}
section[data-testid="stSidebar"] {{ background: {PITCH_DEEP}; }}
section[data-testid="stSidebar"] * {{ color: #E8EFE9; }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background: rgba(242,194,48,.16); }}
.fiq-band {{ display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
  flex-wrap: wrap; background: {PITCH}; color: #F1F5EF; border-radius: 6px;
  padding: 0.55rem 1rem; margin-bottom: 0.4rem; position: relative; overflow: hidden; }}
.fiq-band::after {{ content: ""; position: absolute; right: -36px; top: 50%; width: 92px;
  height: 92px; border: 2px solid rgba(241,245,239,.25); border-radius: 50%;
  transform: translateY(-50%); }}
.fiq-mark {{ font-family: var(--fiq-display); font-size: 1.5rem; font-weight: 800;
  letter-spacing: 0.02em; }}
.fiq-tagline {{ font-size: 0.92rem; opacity: 0.85; padding-right: 3.5rem; }}
.fiq-card {{ background: #FFFFFF; border: 1px solid {RULE}; border-radius: 6px;
  padding: 1.1rem 1.25rem; border-top: 6px solid var(--role-color, {PITCH}); }}
.fiq-card .fiq-who {{ color: {MUTED}; margin: 0; }}
.fiq-card .fiq-role {{ font-family: var(--fiq-display); font-size: 3rem; font-weight: 800;
  line-height: 0.95; color: {INK}; margin: 0.15rem 0 0.4rem; }}
.fiq-card .fiq-desc {{ margin: 0 0 0.9rem; max-width: 60ch; }}
.fiq-conf {{ display: flex; align-items: baseline; gap: 0.6rem; }}
.fiq-conf b {{ font-family: var(--fiq-display); font-size: 2.1rem; font-weight: 700;
  font-variant-numeric: tabular-nums; color: {INK}; }}
.fiq-bar {{ height: 8px; background: {RULE}; border-radius: 4px; overflow: hidden;
  margin: 0.25rem 0 0.9rem; }}
.fiq-bar span {{ display: block; height: 100%; background: var(--role-color, {PITCH}); }}
.fiq-alt {{ margin: 0; padding: 0; list-style: none; display: grid; gap: 0.25rem; }}
.fiq-alt li {{ display: flex; justify-content: space-between; gap: 1rem;
  border-top: 1px solid {RULE}; padding-top: 0.25rem; }}
.fiq-alt li span:last-child {{ font-variant-numeric: tabular-nums; color: {MUTED}; }}
.fiq-muted {{ color: {MUTED}; font-size: 0.9rem; }}
.fiq-footer {{ color: {MUTED}; font-size: 0.8rem; margin-top: 2rem;
  border-top: 1px solid {RULE}; padding-top: 0.6rem; }}
</style>
"""


def _register_plot_style() -> None:
    """One Plotly template for every chart: page fonts, quiet grid, role-aware colours."""
    template = go.layout.Template(pio.templates["plotly_white"])
    template.layout.update(
        font={"family": "'Source Sans Pro', 'Source Sans 3', sans-serif", "color": INK, "size": 13},
        colorway=[INK, ROLE_COLORS["W"], *ROLE_COLORS.values()],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": RULE, "zerolinecolor": RULE, "linecolor": RULE},
        yaxis={"gridcolor": RULE, "zerolinecolor": RULE, "linecolor": RULE},
        polar={"bgcolor": "rgba(0,0,0,0)", "radialaxis": {"gridcolor": RULE},
               "angularaxis": {"gridcolor": RULE}},
        hoverlabel={"font": {"family": "'Source Sans Pro', sans-serif"}},
        legend={"bgcolor": "rgba(0,0,0,0)"})
    pio.templates["footballiq"] = template
    pio.templates.default = "footballiq"


_register_plot_style()


def setup_page(title: str, page_id: str) -> ApiClient:
    """Common page setup: config, styles, metrics, header; returns the API client."""
    st.set_page_config(page_title=f"FootballIQ · {title}",
                       page_icon=":material/sports_soccer:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    config = load_config()
    start_metrics_server(config.metrics_port)
    PAGE_VIEWS.labels(page_id).inc()
    st.markdown('<div class="fiq-band"><span class="fiq-mark">FootballIQ</span>'
                '<span class="fiq-tagline">Which role does a player really play?</span></div>',
                unsafe_allow_html=True)
    st.title(title)
    return get_client()


@st.cache_resource
def get_client() -> ApiClient:
    """One shared API client per UI process."""
    config = load_config()
    return ApiClient(config.api_base_url, timeout=config.request_timeout)


def footer() -> None:
    """Data attribution shown on every page."""
    st.markdown('<div class="fiq-footer">Data: StatsBomb Open Data (men\'s league seasons, '
                'single-club seasons and international tournaments since 2003). FootballIQ '
                'predicts roles from statistics; results are estimates, not scouting '
                'verdicts.</div>', unsafe_allow_html=True)


def show_error(error: ApiError) -> None:
    """Display an API error in plain language."""
    UI_ERRORS.labels(str(error.status or "network")).inc()
    st.error(error.message, icon=":material/error:")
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
    """Headline card: predicted role, confidence bar and the alternative roles."""
    role = prediction["predicted_role"]
    color = ROLE_COLORS.get(role, PITCH)
    name = prediction.get("player_name")
    who = f"{html.escape(name)} plays like a" if name else "Most likely role"
    confidence = float(prediction["confidence"])
    alternatives = prediction.get("alternatives") or []
    alt_items = "".join(f"<li><span>{html.escape(a['label'])}</span>"
                        f"<span>{a['probability']:.0%}</span></li>" for a in alternatives)
    alt_block = (f'<p class="fiq-muted" style="margin:0 0 .2rem">Could also play as</p>'
                 f'<ul class="fiq-alt">{alt_items}</ul>') if alternatives else ""
    st.markdown(
        f'<div class="fiq-card" style="--role-color:{color}">'
        f'<p class="fiq-who">{who}</p>'
        f'<p class="fiq-role">{html.escape(prediction["role_label"])}</p>'
        f'<p class="fiq-desc">{html.escape(prediction["role_description"])}</p>'
        f'<div class="fiq-conf"><b>{confidence:.0%}</b><span class="fiq-muted">confident</span>'
        f'</div><div class="fiq-bar"><span style="width:{confidence * 100:.1f}%"></span></div>'
        f'{alt_block}</div>',
        unsafe_allow_html=True)
    actual = prediction.get("actual_role")
    if actual:
        if actual == role:
            st.success(f"Matches the role this player actually played most ({actual}).",
                       icon=":material/check_circle:")
        else:
            st.info(f"Most minutes were actually played as {actual}; the statistics look "
                    f"more like a {prediction['role_label']}.", icon=":material/swap_horiz:")


def formation_chart(prediction: dict[str, Any]) -> go.Figure:
    """Pitch with every role at its usual spot; dot size = probability, predicted role ringed."""
    predicted = prediction["predicted_role"]
    probs = {p["role"]: float(p["probability"]) for p in prediction["probabilities"]}
    fig = go.Figure()
    for role, spots in ROLE_SPOTS.items():
        prob = probs.get(role, 0.0)
        is_pick = role == predicted
        size = 16 + 54 * prob ** 0.5
        fig.add_trace(go.Scatter(
            x=[s[0] for s in spots], y=[s[1] for s in spots], mode="markers+text",
            marker={"size": size, "color": ROLE_COLORS[role],
                    "line": {"color": HIGHLIGHT if is_pick else "#F1F5EF",
                             "width": 5 if is_pick else 1.5}},
            text=[f"<b>{role}</b>" + (f" {prob:.0%}" if prob >= 0.05 else "")] * len(spots),
            textposition="bottom center", textfont={"color": "#F1F5EF", "size": 13},
            hovertemplate=f"{role}: {prob:.0%}<extra></extra>", showlegend=False))
    fig.update_layout(
        shapes=pitch_shapes(), height=360, plot_bgcolor=PITCH,
        margin={"l": 6, "r": 6, "t": 6, "b": 6},
        xaxis={"range": [-2, 122], "visible": False, "fixedrange": True},
        yaxis={"range": [-4, 84], "visible": False, "scaleanchor": "x", "fixedrange": True},
        annotations=[{"x": 118, "y": 82, "text": "attacking →", "showarrow": False,
                      "font": {"color": "#F1F5EF", "size": 11}, "xanchor": "right"}])
    return fig


def probability_chart(prediction: dict[str, Any]) -> go.Figure:
    """Horizontal bars of role probabilities, in pitch order from defence to attack."""
    order = list(ROLE_COLORS)
    probs = sorted(prediction["probabilities"], key=lambda p: -order.index(p["role"]))
    fig = go.Figure(go.Bar(
        x=[p["probability"] * 100 for p in probs], y=[p["label"] for p in probs],
        orientation="h", marker_color=[ROLE_COLORS.get(p["role"], MUTED) for p in probs],
        text=[f"{p['probability']:.0%}" for p in probs], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    fig.update_layout(height=280, margin={"l": 10, "r": 40, "t": 10, "b": 10},
                      xaxis={"title": "probability (%)", "range": [0, 105]})
    return fig


def explanation_chart(prediction: dict[str, Any]) -> go.Figure:
    """Bars showing which statistics pushed towards or away from the predicted role."""
    items = list(reversed(prediction["explanation"]))
    fig = go.Figure(go.Bar(
        x=[i["contribution"] for i in items], y=[i["label"] for i in items], orientation="h",
        marker_color=[SUPPORTS if i["contribution"] >= 0 else OPPOSES for i in items],
        hovertext=[f"{i['description']}<br>value {i['value']:.2f}" for i in items],
        hoverinfo="text"))
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      xaxis={"title": "← points away from this role · points towards it →"})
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
    """Full prediction result: role card beside the pitch, then the reasons."""
    left, right = st.columns([5, 6], gap="large")
    with left:
        role_card(prediction)
    with right:
        st.plotly_chart(formation_chart(prediction), width="stretch",
                        config={"displayModeBar": False})
    st.subheader("Why this role?")
    reasons, chart = st.columns([5, 6], gap="large")
    with reasons:
        for sentence in explanation_sentences(prediction):
            st.markdown(f"- {sentence}")
    with chart:
        st.plotly_chart(explanation_chart(prediction), width="stretch",
                        config={"displayModeBar": False})
    with st.expander("Every role's probability"):
        st.plotly_chart(probability_chart(prediction), width="stretch",
                        config={"displayModeBar": False})
    method = prediction.get("explanation_method")
    st.caption(f"Model version {prediction.get('model_version')}, explanation method: {method}")


def radar_chart(features: list[dict[str, Any]], key: str = "percentile_all",
                name: str = "Player", compare: list[dict[str, Any]] | None = None,
                compare_name: str = "") -> go.Figure:
    """Percentile radar of a player (optionally against another player)."""
    labels = [f["label"] for f in features]
    fig = go.Figure(go.Scatterpolar(r=[f[key] for f in features] + [features[0][key]],
                                    theta=labels + [labels[0]], fill="toself", name=name,
                                    line_color=INK, fillcolor="rgba(20,33,61,0.18)"))
    if compare:
        fig.add_trace(go.Scatterpolar(r=[f[key] for f in compare] + [compare[0][key]],
                                      theta=labels + [labels[0]], fill="toself",
                                      name=compare_name, line_color=ROLE_COLORS["W"],
                                      fillcolor="rgba(217,70,31,0.18)"))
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


def pitch_shapes() -> list[dict[str, Any]]:
    """Plotly shapes for a 120 x 80 pitch: outline, halfway line, centre circle, boxes."""
    line = {"color": "#FFFFFF", "width": 2}
    shapes = [
        {"type": "rect", "x0": 0, "y0": 0, "x1": 120, "y1": 80, "line": line},
        {"type": "line", "x0": 60, "y0": 0, "x1": 60, "y1": 80, "line": line},
        {"type": "circle", "x0": 50, "y0": 30, "x1": 70, "y1": 50, "line": line},
        {"type": "rect", "x0": 0, "y0": 18, "x1": 18, "y1": 62, "line": line},
        {"type": "rect", "x0": 102, "y0": 18, "x1": 120, "y1": 62, "line": line},
        {"type": "rect", "x0": 0, "y0": 30, "x1": 6, "y1": 50, "line": line},
        {"type": "rect", "x0": 114, "y0": 30, "x1": 120, "y1": 50, "line": line},
    ]
    return [dict(shape, layer="above") for shape in shapes]


def pitch_heatmap(heatmap: dict[str, Any]) -> go.Figure:
    """Touch share per zone drawn on a pitch; the player attacks to the right."""
    bands, lanes = heatmap["bands"], heatmap["lanes"]
    band_len, lane_w = heatmap["band_length_yards"], heatmap["lane_width_yards"]
    # Heatmap z is indexed [y][x]; lane 0 is at y = 0 (the bottom edge of the drawing).
    z = [[heatmap["shares"][b][lane] * 100 for b in range(bands)] for lane in range(lanes)]
    fig = go.Figure(go.Heatmap(
        z=z, x=[band_len * (b + 0.5) for b in range(bands)],
        y=[lane_w * (lane + 0.5) for lane in range(lanes)],
        colorscale=[[0, PITCH_DEEP], [0.5, "#4F8A5B"], [1, HIGHLIGHT]],
        text=[[f"{v:.0f}%" for v in row] for row in z], texttemplate="%{text}",
        hovertemplate="%{z:.1f}% of touches<extra></extra>",
        colorbar={"title": "% touches", "ticksuffix": "%"}))
    fig.update_layout(shapes=pitch_shapes(), height=380,
                      margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      xaxis={"range": [-1, 121], "showgrid": False, "zeroline": False,
                             "showticklabels": False, "title": "attacking direction →"},
                      yaxis={"range": [-1, 81], "showgrid": False, "zeroline": False,
                             "showticklabels": False, "scaleanchor": "x"},
                      plot_bgcolor=PITCH_DEEP)
    return fig


def timeline_chart(timeline: dict[str, Any]) -> go.Figure:
    """Stacked area of role probabilities across a player's seasons."""
    seasons = timeline["seasons"]
    labels = [f"{s['season_name']} {s['competition_name']}" for s in seasons]
    roles = sorted({p["role"] for s in seasons for p in s["probabilities"]},
                   key=list(ROLE_COLORS).index)
    fig = go.Figure()
    for role in roles:
        values = [next((p["probability"] * 100 for p in s["probabilities"]
                        if p["role"] == role), 0.0) for s in seasons]
        fig.add_trace(go.Scatter(x=labels, y=values, name=role, mode="lines",
                                 stackgroup="roles", line={"color": ROLE_COLORS.get(role)},
                                 hovertemplate=f"{role}: %{{y:.0f}}%<extra></extra>"))
    fig.update_layout(height=360, yaxis={"range": [0, 100], "ticksuffix": "%",
                                         "title": "role probability"},
                      margin={"l": 10, "r": 10, "t": 20, "b": 10}, legend={"orientation": "h"})
    return fig


def probability_bars(probabilities: list[dict[str, Any]], name: str) -> go.Bar:
    """One horizontal bar trace of role probabilities (for side-by-side comparisons)."""
    ordered = sorted(probabilities, key=lambda p: list(ROLE_COLORS).index(p["role"]))
    return go.Bar(x=[p["probability"] * 100 for p in ordered], y=[p["label"] for p in ordered],
                  orientation="h", name=name, hovertemplate="%{x:.0f}%<extra></extra>")


def filter_controls(client: ApiClient, key: str) -> dict[str, str | None]:
    """Domain, competition and season selectors; returns only the filters that are set."""
    options = call(client.filters) or {"domains": [], "competitions": [], "seasons": []}
    cols = st.columns(3)
    any_value = "Any"
    domain = cols[0].selectbox("Data type", [any_value] + options["domains"],
                               format_func=lambda d: DOMAIN_LABELS.get(d, d), key=f"{key}_dom")
    competition = cols[1].selectbox("Competition", [any_value] + options["competitions"],
                                    key=f"{key}_comp")
    season = cols[2].selectbox("Season", [any_value] + options["seasons"], key=f"{key}_season")
    chosen = {"domain": domain, "competition": competition, "season": season}
    return {k: (None if v == any_value else v) for k, v in chosen.items()}
