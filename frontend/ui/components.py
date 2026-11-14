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

# Design tokens: a football sticker album. Indigo ink on a cool album page, white cards,
# foil gold only for the role badge. Role colours encode the pitch: cool blues for defenders,
# greens for the midfield, warm oranges and reds for attackers.
INK = "#1B1F3B"
PAPER = "#E9EEF4"
CARD = "#FFFFFF"
FOIL = "#E3B23C"
PITCH = "#2F7D4A"
PITCH_DEEP = "#1F5A35"
HIGHLIGHT = FOIL  # marks the predicted role only
MUTED = "#5B6377"
RULE = "#D5DCE6"
SUPPORTS = "#2F7D4A"
OPPOSES = "#B04A3C"
ROLE_COLORS = {
    "CB": "#1D3F6E", "FB": "#3A7CA5", "DM": "#2E6B4F", "CM": "#5C9E6E",
    "AM": "#C0761A", "W": "#D9461F", "CF": "#9B1C31",
}
# Where each role stands in a 4-4-2-like shape on a 120 x 80 pitch (attacking to the right).
ROLE_SPOTS = {
    "CB": [(25, 28), (25, 52)], "FB": [(36, 10), (36, 70)], "DM": [(45, 40)],
    "CM": [(62, 40)], "AM": [(78, 40)], "W": [(88, 12), (88, 68)], "CF": [(97, 40)],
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
# Archivo Expanded carries names, role codes and numbers; Rubik carries everything else.
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@125,700;125,800&family=Rubik:wght@400;500;600&display=swap');
:root {{ --fiq-display: 'Archivo', 'Arial Black', sans-serif;
  --fiq-body: 'Rubik', 'Segoe UI', sans-serif; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button p,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="tab"] p,
.stApp [data-testid="stCaptionContainer"] {{ font-family: var(--fiq-body); }}
.block-container {{ padding-top: 1.2rem; max-width: 1180px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h1 *, .stApp h2 *, .stApp h3 * {{
  font-family: var(--fiq-display); font-stretch: 125%; color: {INK}; text-wrap: balance; }}
.stApp h1 {{ font-size: 2.4rem; font-weight: 800; line-height: 1.05; letter-spacing: -0.01em; }}
.stApp h2 {{ font-size: 1.6rem; font-weight: 800; }}
.stApp h3 {{ font-size: 1.25rem; font-weight: 700; }}
section[data-testid="stSidebar"] {{ background: {INK}; }}
section[data-testid="stSidebar"] * {{ color: #E6E9F2; }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background: rgba(227,178,60,.18); }}
.fiq-band {{ display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
  flex-wrap: wrap; border-bottom: 3px solid {INK}; padding: 0.2rem 0 0.45rem;
  margin-bottom: 0.6rem; }}
.fiq-mark {{ font-family: var(--fiq-display) !important; font-stretch: 125%; font-size: 1.45rem;
  font-weight: 800; color: {INK}; }}
.fiq-mark i {{ font-style: normal; display: inline-block; width: 0.62em; height: 0.62em;
  border-radius: 50%; background: {FOIL}; margin-left: 0.2em; vertical-align: 0.05em; }}
.fiq-tagline {{ font-size: 0.95rem; color: {MUTED}; }}
.fiq-card {{ position: relative; background: {CARD}; border-radius: 14px; overflow: visible;
  box-shadow: 0 1px 0 {RULE}, 0 10px 24px -14px rgba(27,31,59,.45); margin: 0.6rem 0 1rem; }}
.fiq-card, .fiq-card p, .fiq-card li {{ font-size: 0.95rem; line-height: 1.38; }}
.fiq-kit {{ height: 46px; border-radius: 14px 14px 0 0; background:
  repeating-linear-gradient(115deg, var(--role-color) 0 22px, var(--role-tint) 22px 34px); }}
.fiq-badge {{ position: absolute; top: 6px; right: 12px; width: 62px; height: 62px;
  border-radius: 50%; display: grid; place-items: center; transform: rotate(-7deg);
  background: radial-gradient(circle at 32% 28%, #FFF3C4 0 18%, {FOIL} 46%, #B9861C 100%);
  box-shadow: 0 6px 12px -4px rgba(27,31,59,.5), inset 0 0 0 4px rgba(255,255,255,.55);
  animation: fiq-stick 420ms cubic-bezier(.2,.9,.3,1.2) both; }}
.fiq-badge span {{ font-family: var(--fiq-display) !important; font-stretch: 125%;
  font-weight: 800; font-size: 1.3rem; color: {INK}; }}
@keyframes fiq-stick {{ from {{ transform: rotate(8deg) scale(1.35); opacity: 0; }}
  to {{ transform: rotate(-7deg) scale(1); opacity: 1; }} }}
@media (prefers-reduced-motion: reduce) {{ .fiq-badge {{ animation: none; }} }}
.fiq-body {{ padding: 0.75rem 1.1rem 1rem; display: grid; gap: 0.65rem; }}
.fiq-name {{ font-family: var(--fiq-display) !important; font-stretch: 125%; font-weight: 800;
  font-size: 1.3rem !important; line-height: 1.15 !important; color: {INK}; margin: 0;
  padding-right: 64px; }}
.fiq-meta {{ color: {MUTED}; margin: 0.2rem 0 0; font-size: 0.88rem !important; }}
.fiq-role {{ border-top: 2px solid {INK}; border-bottom: 2px solid {INK}; padding: 0.4rem 0;
  display: grid; gap: 0.1rem; }}
.fiq-role b {{ font-size: 1.05rem; font-weight: 600; color: {INK}; }}
.fiq-role span {{ white-space: nowrap; }}
.fiq-role strong {{ font-family: var(--fiq-display) !important; font-stretch: 125%;
  font-size: 1.6rem; font-weight: 800; color: {INK}; font-variant-numeric: tabular-nums; }}
.fiq-role small {{ color: {MUTED}; font-size: 0.85rem; margin-left: 0.25rem; }}
.fiq-desc {{ margin: 0; color: {INK}; max-width: 60ch; }}
.fiq-card ul.fiq-stats, .fiq-card ul.fiq-alt {{ margin: 0 !important; padding: 0 !important;
  list-style: none; }}
.fiq-card ul.fiq-stats li, .fiq-card ul.fiq-alt li {{ margin: 0 !important; padding-left: 0; }}
.fiq-stats {{ display: grid; gap: 0.55rem; }}
.fiq-stats li {{ display: grid; grid-template-columns: 1fr auto; gap: 0.15rem 0.8rem; }}
.fiq-stats .v {{ font-weight: 600; font-variant-numeric: tabular-nums; color: {INK}; }}
.fiq-stats .t {{ grid-column: 1 / -1; height: 6px; background: {PAPER}; border-radius: 3px;
  overflow: hidden; }}
.fiq-stats .t span {{ display: block; height: 100%; border-radius: 3px; }}
.fiq-stats .typ {{ grid-column: 1 / -1; color: {MUTED}; font-size: 0.82rem; margin-top: -0.1rem; }}
.fiq-alt li {{ display: flex; justify-content: space-between; gap: 1rem;
  padding: 0.2rem 0 !important; border-top: 1px dashed {RULE}; }}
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
        font={"family": "Rubik, 'Segoe UI', sans-serif", "color": INK, "size": 13},
        colorway=[INK, ROLE_COLORS["W"], *ROLE_COLORS.values()],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": RULE, "zerolinecolor": RULE, "linecolor": RULE},
        yaxis={"gridcolor": RULE, "zerolinecolor": RULE, "linecolor": RULE},
        polar={"bgcolor": "rgba(0,0,0,0)", "radialaxis": {"gridcolor": RULE},
               "angularaxis": {"gridcolor": RULE}},
        hoverlabel={"font": {"family": "Rubik, sans-serif"}},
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
    st.markdown('<div class="fiq-band"><span class="fiq-mark">FootballIQ<i></i></span>'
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


def _tint(hex_color: str, amount: float = 0.55) -> str:
    """Mix a hex colour with white; used for the second stripe of the kit band."""
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02X}" for c in rgb)


def _card_meta(prediction: dict[str, Any]) -> str:
    """Team, competition and season of the picked player, when the card shows one."""
    picked = st.session_state.get("player") or {}
    if not prediction.get("player_key") or picked.get("player_key") != prediction["player_key"]:
        return "Statistics entered by hand"
    parts = [picked.get("team_name"), picked.get("competition_name"), picked.get("season_name")]
    return ", ".join(html.escape(str(x)) for x in parts if x)


def _stat_rows(prediction: dict[str, Any], limit: int = 4) -> str:
    """Card stat rows: the statistics that weighed most, against the role's typical value."""
    rows = []
    for item in prediction["explanation"][:limit]:
        value, median = float(item["value"]), item.get("role_median")
        scale = max(abs(value), abs(median or 0.0), 1e-9) * 1.25
        color = SUPPORTS if item["direction"] == "supports" else OPPOSES
        typical = (f'<span class="typ">Typical {html.escape(prediction["role_label"].lower())}: '
                   f'{median:.2f}</span>') if median is not None else ""
        rows.append(f'<li><span>{html.escape(item["label"])}</span><span class="v">{value:.2f}'
                    f'</span><span class="t"><span style="width:{abs(value) / scale * 100:.0f}%;'
                    f'background:{color}"></span></span>{typical}</li>')
    return "".join(rows)


def role_card(prediction: dict[str, Any]) -> None:
    """The result as a trading card: kit stripe, foil role badge, match score, stat rows."""
    role = prediction["predicted_role"]
    color = ROLE_COLORS.get(role, PITCH)
    name = html.escape(prediction.get("player_name") or "Your player")
    alternatives = prediction.get("alternatives") or []
    alt_items = "".join(f"<li><span>{html.escape(a['label'])}</span>"
                        f"<span>{a['probability']:.0%}</span></li>" for a in alternatives)
    alt_block = (f'<div><p class="fiq-muted" style="margin:0 0 .15rem">Could also play</p>'
                 f'<ul class="fiq-alt">{alt_items}</ul></div>') if alternatives else ""
    st.markdown(
        f'<div class="fiq-card" style="--role-color:{color};--role-tint:{_tint(color)}">'
        f'<div class="fiq-kit"></div>'
        f'<div class="fiq-badge" aria-hidden="true"><span>{html.escape(role)}</span></div>'
        f'<div class="fiq-body">'
        f'<div><p class="fiq-name">{name}</p><p class="fiq-meta">{_card_meta(prediction)}</p></div>'
        f'<div class="fiq-role"><b>{html.escape(prediction["role_label"])}</b>'
        f'<span><strong>{float(prediction["confidence"]):.0%}</strong><small>match</small></span>'
        f'</div>'
        f'<p class="fiq-desc">{html.escape(prediction["role_description"])}</p>'
        f'<ul class="fiq-stats">{_stat_rows(prediction)}</ul>'
        f'{alt_block}</div></div>',
        unsafe_allow_html=True)
    actual = prediction.get("actual_role")
    if actual:
        if actual == role:
            st.success(f"Matches the role this player actually played most ({actual}).")
        else:
            st.info(f"Most minutes were actually played as {actual}; the statistics look "
                    f"more like a {prediction['role_label']}.")


def formation_chart(prediction: dict[str, Any]) -> go.Figure:
    """Pitch with every role at its usual spot; dot size = probability, predicted role ringed."""
    predicted = prediction["predicted_role"]
    probs = {p["role"]: float(p["probability"]) for p in prediction["probabilities"]}
    fig = go.Figure()
    for role, spots in ROLE_SPOTS.items():
        prob = probs.get(role, 0.0)
        is_pick = role == predicted
        fig.add_trace(go.Scatter(
            x=[s[0] for s in spots], y=[s[1] for s in spots], mode="markers+text",
            marker={"size": 24 + 22 * prob ** 0.5, "color": ROLE_COLORS[role],
                    "line": {"color": HIGHLIGHT if is_pick else "#FFFFFF",
                             "width": 4 if is_pick else 1.5}},
            text=[role] * len(spots), textposition="middle center",
            textfont={"color": "#FFFFFF", "size": 11, "family": "Rubik, sans-serif"},
            hovertemplate=f"{role}: {prob:.0%}<extra></extra>", showlegend=False))
    grass = {"type": "rect", "x0": -3, "y0": -3, "x1": 123, "y1": 83, "fillcolor": PITCH,
             "line": {"width": 0}, "layer": "below"}
    fig.update_layout(
        shapes=[grass, *pitch_shapes()], height=300, plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 0, "b": 22},
        xaxis={"range": [-4, 124], "visible": False, "fixedrange": True},
        yaxis={"range": [-4, 84], "visible": False, "scaleanchor": "x", "fixedrange": True},
        annotations=[{"x": 124, "y": -4, "yanchor": "top", "xanchor": "right",
                      "text": "attacking direction →", "showarrow": False,
                      "font": {"color": MUTED, "size": 11}}])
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
                                    line_color=INK, fillcolor="rgba(27,31,59,0.16)"))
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
