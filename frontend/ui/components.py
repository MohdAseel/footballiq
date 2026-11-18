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
from ui.keepy import sidebar_mascot
from ui.metrics import PAGE_VIEWS, UI_ERRORS, start_metrics_server
from ui.moves import MOVES_CSS, move_scene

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
    "CM": [(60, 25), (60, 55)], "AM": [(78, 40)], "W": [(88, 12), (88, 68)], "CF": [(97, 40)],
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
# Classic football: white ball, central black pentagon, seams out to five edge patches.
BALL_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E"
    "%3Ccircle cx='50' cy='50' r='46' fill='%23fff' stroke='%231B1F3B' stroke-width='4'/%3E"
    "%3Cpolygon points='50,31 68,44 61,65 39,65 32,44' fill='%231B1F3B'/%3E"
    "%3Cg stroke='%231B1F3B' stroke-width='3.5' fill='none'%3E"
    "%3Cpath d='M50 31V12M68 44l18-6M61 65l11 16M39 65L28 81M32 44l-18-6'/%3E%3C/g%3E"
    "%3Cg fill='%231B1F3B'%3E%3Cpath d='M41 6l9-2 9 2-9 7z'/%3E"
    "%3Cpath d='M92 34l2 10-4 9-4-12z'/%3E%3Cpath d='M78 87l-9 6-9 1 8-9z'/%3E"
    "%3Cpath d='M22 87l9 6 9 1-8-9z'/%3E%3Cpath d='M8 34L6 44l4 9 4-12z'/%3E%3C/g%3E%3C/svg%3E"
)
# Fonts are bundled in ui/static/fonts and served by Streamlit, so the UI works offline.
# Every page is printed in one colour taken from the role palette (an album page header);
# Role Explorer covers all roles, so it carries every role colour as kit stripes.
PAGE_ACCENTS = {
    "role_finder": PITCH_DEEP, "player_profile": "#2F6E95", "similar_players": "#A5581A",
    "compare_players": "#C2401C", "out_of_position": "#9B1C31", "role_explorer": INK,
    "pipeline_console": "#3B4A8F", "help": "#4A5568",
}
NAV_ORDER = ["role_finder", "player_profile", "similar_players", "compare_players",
             "out_of_position", "role_explorer", "pipeline_console", "help"]


def _role_stripes() -> str:
    """Seven diagonal bands, one per role colour, for the Role Explorer banner and swatch."""
    colours = list(ROLE_COLORS.values())
    step = 100 / len(colours)
    stops = ", ".join(f"{c} {i * step:.1f}% {(i + 1) * step:.1f}%" for i, c in enumerate(colours))
    return f"linear-gradient(115deg, {stops})"


ROLE_STRIPES = _role_stripes()
NAV_SWATCH_CSS = "\n".join(
    f'section[data-testid="stSidebar"] [data-testid="stSidebarNavItems"] li:nth-child({i}) '
    f"{{ --swatch: {ROLE_STRIPES if page == 'role_explorer' else PAGE_ACCENTS[page]}; }}"
    for i, page in enumerate(NAV_ORDER, start=1))
STATIC_URL = "app/static"  # files in ui/static, served by Streamlit static serving
FONT_URL = f"{STATIC_URL}/fonts"
# Archivo Expanded carries names, role codes and numbers; Rubik carries everything else.
CSS = f"""
<style>
@font-face {{ font-family: 'Archivo'; font-weight: 700 800; font-stretch: 125%;
  font-display: swap; src: url('{FONT_URL}/archivo-latin-ext.woff2') format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+1D00-1DBF,
  U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F,
  U+A720-A7FF; }}
@font-face {{ font-family: 'Archivo'; font-weight: 700 800; font-stretch: 125%;
  font-display: swap; src: url('{FONT_URL}/archivo-latin.woff2') format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304,
  U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215,
  U+FEFF, U+FFFD; }}
@font-face {{ font-family: 'Rubik'; font-weight: 400 600; font-stretch: 100%;
  font-display: swap; src: url('{FONT_URL}/rubik-latin-ext.woff2') format('woff2');
  unicode-range: U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+1D00-1DBF,
  U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F,
  U+A720-A7FF; }}
@font-face {{ font-family: 'Rubik'; font-weight: 400 600; font-stretch: 100%;
  font-display: swap; src: url('{FONT_URL}/rubik-latin.woff2') format('woff2');
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304,
  U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215,
  U+FEFF, U+FFFD; }}
:root {{ --fiq-display: 'Archivo', 'Arial Black', sans-serif;
  --fiq-body: 'Rubik', 'Segoe UI', sans-serif; }}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button p,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="tab"] p,
.stApp [data-testid="stCaptionContainer"] {{ font-family: var(--fiq-body); }}
.block-container {{ padding-top: 1rem; padding-bottom: 2.5rem; max-width: 1180px; }}
/* Tighter rhythm between blocks so pages need less scrolling. */
.stMainBlockContainer [data-testid="stVerticalBlock"] {{ gap: 0.7rem; }}
.stApp h3 {{ padding: 0.3rem 0 0.1rem; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h1 *, .stApp h2 *, .stApp h3 * {{
  font-family: var(--fiq-display); font-stretch: 125%; color: {INK}; text-wrap: balance; }}
.stApp h1 {{ font-size: 2.4rem; font-weight: 800; line-height: 1.05; letter-spacing: -0.01em; }}
.stApp h2 {{ font-size: 1.6rem; font-weight: 800; }}
.stApp h3 {{ font-size: 1.25rem; font-weight: 700; }}
section[data-testid="stSidebar"] {{ background: {INK}; }}
section[data-testid="stSidebar"] * {{ color: #E6E9F2; }}
section[data-testid="stSidebar"] a[aria-current="page"] {{ background: rgba(255,255,255,.09);
  box-shadow: inset 3px 0 0 {FOIL}; }}
section[data-testid="stSidebar"] a:hover {{ background: rgba(255,255,255,.06); }}
[data-testid="stAlertContainer"] {{ background: {CARD}; border: 1px solid {RULE};
  border-left: 5px solid {FOIL}; border-radius: 10px; color: {INK}; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
  border-left-color: {PITCH}; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
  border-left-color: {OPPOSES}; }}
[data-testid="stAlertContainer"] p {{ color: {INK}; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"]::before {{
  content: "FootballIQ"; display: block; font-family: var(--fiq-display); font-stretch: 125%;
  font-weight: 800; font-size: 1.45rem; color: #FFFFFF; padding: 0.4rem 1rem 0.1rem;
  order: -2; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"]::after {{
  content: "Which role does a player really play?"; display: block; color: #AEB4C8;
  font-size: 0.85rem; padding: 0 1rem 0.9rem; border-bottom: 1px solid rgba(255,255,255,.12);
  margin-bottom: 0.6rem; order: -1; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{ display: flex;
  flex-direction: column; }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] ul {{ order: 1; }}
/* Faint pitch markings in the sidebar: half of the centre circle on the halfway line. */
section[data-testid="stSidebar"] > div:first-child {{ background: radial-gradient(
  circle at 50% 100%, transparent 0 88px, rgba(255,255,255,.07) 89px 91px, transparent 92px)
  no-repeat; }}
section[data-testid="stSidebar"] > div:first-child::after {{ content: ""; position: absolute;
  left: 0; right: 0; bottom: 0; height: 2px; background: rgba(255,255,255,.07); }}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"]::before {{
  background: url("{BALL_SVG}") left 1rem center / 1.15rem no-repeat;
  padding-left: 2.6rem !important; }}
[data-testid="stSpinnerIcon"], [data-testid="stStatusWidgetRunningIcon"] {{
  border: 0 !important; border-radius: 0 !important; width: 1.6rem !important;
  height: 1.6rem !important; background: url("{BALL_SVG}") center / contain no-repeat !important;
  animation: fiq-ball-spin 0.9s linear infinite, fiq-ball-hop 0.45s ease-in-out infinite
  alternate !important; }}
[data-testid="stSpinnerIcon"] *, [data-testid="stStatusWidgetRunningIcon"] * {{
  visibility: hidden; }}
@keyframes fiq-ball-spin {{ to {{ rotate: 360deg; }} }}
@keyframes fiq-ball-hop {{ from {{ translate: 0 0; }} to {{ translate: 0 -5px; }} }}
.fiq-intro {{ position: fixed; inset: 0; z-index: 1000000; background: {PITCH};
  pointer-events: none; display: grid; place-items: center; overflow: hidden;
  animation: fiq-intro-out 0.55s ease 2s forwards; }}
.fiq-intro::before {{ content: ""; position: absolute; width: 230px; height: 230px;
  border: 3px solid rgba(255,255,255,.55); border-radius: 50%; }}
.fiq-intro::after {{ content: ""; position: absolute; top: 0; bottom: 0; left: 50%; width: 3px;
  background: rgba(255,255,255,.55); }}
.fiq-intro-ball {{ position: absolute; width: 74px; height: 74px; z-index: 1;
  background: url("{BALL_SVG}") center / contain no-repeat;
  filter: drop-shadow(0 10px 8px rgba(0,0,0,.35));
  animation: fiq-kickoff 1.25s cubic-bezier(.2,.75,.35,1) both,
             fiq-settle 0.5s ease-out 1.25s both; }}
.fiq-intro-word {{ position: absolute; z-index: 1; translate: 0 92px; color: #FFFFFF;
  font-family: var(--fiq-display); font-stretch: 125%; font-weight: 800; font-size: 2.4rem;
  animation: fiq-word 0.5s ease-out 1.15s both; }}
@keyframes fiq-kickoff {{ from {{ transform: translateX(-62vw) rotate(-540deg); }}
  to {{ transform: translateX(0) rotate(0deg); }} }}
@keyframes fiq-settle {{ 0% {{ translate: 0 0; }} 40% {{ translate: 0 -26px; }}
  70% {{ translate: 0 0; }} 85% {{ translate: 0 -7px; }} 100% {{ translate: 0 0; }} }}
@keyframes fiq-word {{ from {{ opacity: 0; translate: 0 110px; }}
  to {{ opacity: 1; translate: 0 92px; }} }}
@keyframes fiq-intro-out {{ to {{ opacity: 0; visibility: hidden; }} }}
@media (prefers-reduced-motion: reduce) {{
  .fiq-intro {{ display: none; }}
  [data-testid="stSpinnerIcon"], [data-testid="stStatusWidgetRunningIcon"] {{
    animation: none !important; }} }}
.stApp h3::before {{ content: ""; display: inline-block; width: 0.78em; height: 0.78em;
  margin-right: 0.45em; vertical-align: -0.04em;
  background: url("{BALL_SVG}") center / contain no-repeat; }}
.fiq-empty {{ display: flex; align-items: center; gap: 1.2rem;
  background: color-mix(in srgb, var(--page, {PITCH}) 7%, {CARD});
  border: 2px dashed color-mix(in srgb, var(--page, {PITCH}) 40%, transparent);
  border-radius: 14px; padding: 1rem 1.3rem; margin: 0.4rem 0; }}
.fiq-empty b {{ display: block; color: {INK}; font-size: 1.05rem; }}
.fiq-empty span {{ color: {MUTED}; }}
.fiq-juggle {{ position: relative; flex: 0 0 52px; height: 64px; }}
.fiq-juggle::before {{ content: ""; position: absolute; left: 10px; top: 0; width: 32px;
  height: 32px; background: url("{BALL_SVG}") center / contain no-repeat;
  animation: fiq-juggle 0.9s cubic-bezier(.5,0,.5,1) infinite alternate; }}
.fiq-juggle::after {{ content: ""; position: absolute; left: 12px; bottom: 2px; width: 28px;
  height: 6px; border-radius: 50%; background: rgba(27,31,59,.18);
  animation: fiq-shadow 0.9s cubic-bezier(.5,0,.5,1) infinite alternate; }}
@keyframes fiq-juggle {{ from {{ transform: translateY(0) rotate(0deg); }}
  to {{ transform: translateY(26px) rotate(200deg); }} }}
@keyframes fiq-shadow {{ from {{ transform: scaleX(0.55); opacity: 0.5; }}
  to {{ transform: scaleX(1); opacity: 1; }} }}
.fiq-formation {{ width: 100%; height: auto; display: block; border-radius: 10px;
  margin-top: 0.25rem; }}
.fiq-f-player {{ animation: fiq-run 1s cubic-bezier(.2,.8,.3,1) both;
  animation-delay: var(--d); }}
@keyframes fiq-run {{ from {{ transform: translate(var(--sx), var(--sy)); opacity: 0; }}
  25% {{ opacity: 1; }} }}
.fiq-f-ball {{ transform: translate(var(--bx), var(--by));
  animation: fiq-pass 0.7s cubic-bezier(.3,.7,.4,1) 1.85s both; }}
@keyframes fiq-pass {{ from {{ transform: translate(60px, 40px) rotate(-360deg); }}
  to {{ transform: translate(var(--bx), var(--by)) rotate(0deg); }} }}
.fiq-f-ring {{ transform-box: fill-box; transform-origin: center; fill: none;
  stroke: {FOIL}; stroke-width: 0.9; opacity: 0;
  animation: fiq-ring 1.5s ease-out 2.5s 3; }}
@keyframes fiq-ring {{ from {{ transform: scale(1); opacity: 0.9; }}
  to {{ transform: scale(1.9); opacity: 0; }} }}
@media (prefers-reduced-motion: reduce) {{
  .fiq-f-player, .fiq-f-ball, .fiq-f-ring, .fiq-juggle::before, .fiq-juggle::after {{
    animation: none !important; }} }}
.fiq-sub {{ color: {MUTED}; font-size: 1rem; margin: -0.4rem 0 0.4rem; max-width: 70ch; }}
/* Page banner: the album page header, printed in the page's colour (halftone + kit stripes). */
.st-key-fiq_banner {{ position: relative; overflow: hidden; isolation: isolate;
  background: var(--page); border-radius: 16px; padding: 1rem 1.6rem 0.95rem; gap: 0.3rem;
  margin-bottom: 0.4rem; box-shadow: 0 16px 30px -24px rgba(27,31,59,.9); }}
.st-key-fiq_banner::before {{ content: ""; position: absolute; inset: 0; z-index: -1;
  background-image: radial-gradient(rgba(255,255,255,.2) 1.3px, transparent 1.7px);
  background-size: 9px 9px; pointer-events: none;
  -webkit-mask-image: linear-gradient(100deg, transparent 30%, #000 80%);
  mask-image: linear-gradient(100deg, transparent 30%, #000 80%); }}
.st-key-fiq_banner::after {{ content: ""; position: absolute; top: 0; bottom: 0; right: 0;
  width: min(30%, 220px); z-index: -1; pointer-events: none; background: var(--page-stripes,
  repeating-linear-gradient(115deg, rgba(255,255,255,.2) 0 16px, transparent 16px 34px));
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 55%);
  mask-image: linear-gradient(90deg, transparent, #000 55%); }}
.stApp .st-key-fiq_banner h1, .stApp .st-key-fiq_banner h1 * {{ color: #FFFFFF; }}
.stApp .st-key-fiq_banner h1 {{ padding: 0; line-height: 1.12; font-size: 2rem;
  text-shadow: 0 2px 0 rgba(0,0,0,.18); }}
.st-key-fiq_banner .fiq-sub {{ color: rgba(255,255,255,.9); margin: 0; }}
.st-key-fiq_banner [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
@media (max-width: 640px) {{ .st-key-fiq_banner {{ padding: 1.1rem 1.1rem 1rem; }}
  .stApp .st-key-fiq_banner h1 {{ font-size: 1.8rem; }} }}
/* Section headings carry the page colour (deepened slightly with ink for contrast). */
.stApp h3, .stApp h3 * {{ color: color-mix(in srgb, var(--page, {PITCH}) 82%, {INK}); }}
/* Tabs follow the page colour. */
.stApp [data-baseweb="tab"][aria-selected="true"] p {{ color: var(--page, {PITCH});
  font-weight: 600; }}
.stApp [data-baseweb="tab-highlight"] {{ background-color: var(--page, {PITCH}); height: 3px; }}
/* Primary action: a gold foil sticker. */
.stApp [data-testid="stBaseButton-primary"],
.stApp [data-testid="stBaseButton-primaryFormSubmit"] {{ color: {INK}; border: 1px solid #B9861C;
  background: linear-gradient(180deg, #F3D06A 0%, {FOIL} 52%, #CF9B2C 100%);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.65), 0 8px 16px -10px rgba(140,98,16,.9); }}
.stApp [data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stBaseButton-primaryFormSubmit"] p {{ color: {INK}; font-weight: 600; }}
.stApp [data-testid="stBaseButton-primary"]:hover,
.stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover {{ border-color: #9C7016; color: {INK};
  background: linear-gradient(180deg, #F7DA82 0%, #E9BD4E 52%, #D6A535 100%); }}
.stApp [data-testid="stBaseButton-primary"]:focus-visible,
.stApp [data-testid="stBaseButton-primaryFormSubmit"]:focus-visible {{ outline: 3px solid {INK};
  outline-offset: 2px; }}
/* Menu: each page carries its colour swatch, so the menu doubles as a colour key. */
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]::before {{ content: "";
  flex: none; width: 10px; height: 10px; border-radius: 3px; margin-right: 0.65rem;
  background: var(--swatch, #AEB4C8); box-shadow: 0 0 0 1.5px rgba(255,255,255,.18); }}
{NAV_SWATCH_CSS}
[data-testid="stMetricValue"] {{ font-family: var(--fiq-display); font-stretch: 125%;
  font-weight: 800; color: {INK}; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}
.fiq-facts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0; background: {CARD}; border-radius: 14px; margin: 0.4rem 0 1.2rem;
  box-shadow: 0 1px 0 {RULE}, 0 10px 24px -16px rgba(27,31,59,.45); overflow: hidden; }}
.fiq-facts div {{ padding: 0.6rem 1rem; border-left: 1px solid {RULE}; }}
.fiq-facts div:first-child {{ border-left: 6px solid var(--role-color, {PITCH}); }}
.fiq-facts span {{ display: block; color: {MUTED}; font-size: 0.85rem; }}
.fiq-facts b {{ font-family: var(--fiq-display); font-stretch: 125%; font-weight: 800;
  font-size: 1.12rem; line-height: 1.25; color: {INK}; }}
.fiq-card {{ position: relative; background: {CARD}; border-radius: 14px;
  box-shadow: 0 1px 0 {RULE}, 0 14px 28px -18px rgba(27,31,59,.55); }}
.fiq-card, .fiq-card p, .fiq-card li {{ font-size: 0.95rem; line-height: 1.38; }}
.fiq-kit {{ height: 38px; border-radius: 14px 14px 0 0; background:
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
.fiq-body {{ padding: 0.65rem 1.1rem 0.85rem; display: grid; gap: 0.5rem; }}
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
.fiq-stats {{ display: grid; gap: 0.4rem; }}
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
.fiq-footer {{ position: relative; color: {MUTED}; font-size: 0.8rem; margin-top: 1rem;
  border-top: 1px solid {RULE}; padding-top: 0.6rem; }}
/* A ball rolls along the footer line every 14 s. */
.fiq-footer::before {{ content: ""; position: absolute; top: -15px; left: 0; width: 14px;
  height: 14px; background: url("{BALL_SVG}") center / contain no-repeat; opacity: 0;
  animation: fiq-roll 14s linear 3s infinite; }}
@keyframes fiq-roll {{ 0% {{ left: 0; rotate: 0deg; opacity: 0; }}
  2% {{ opacity: 1; }} 30% {{ opacity: 1; }}
  32% {{ left: calc(100% - 14px); rotate: 1440deg; opacity: 0; }}
  100% {{ left: calc(100% - 14px); opacity: 0; }} }}
/* Faint mowing stripes, like a real pitch. */
.stApp [data-testid="stMain"] {{ background: repeating-linear-gradient(90deg,
  rgba(255,255,255,.28) 0 90px, transparent 90px 180px); }}
@media (prefers-reduced-motion: reduce) {{ .fiq-footer::before {{ animation: none; }} }}
/* What the model did, above every result. */
.fiq-model-note {{ margin: 0.2rem 0 0.2rem; padding: 0.55rem 0.9rem; border-radius: 10px;
  background: {CARD}; border-left: 4px solid var(--page, {PITCH}); color: {INK};
  font-size: 0.95rem; max-width: 95ch; scroll-margin-top: 4rem; }}
[class*="fiq-anchor-"] {{ scroll-margin-top: 4rem; }}
.fiq-latency {{ display: inline-block; margin-left: 0.4rem; padding: 0.05rem 0.55rem;
  border-radius: 999px; background: {PAPER}; color: {INK}; font-size: 0.85rem;
  font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }}
/* Search results: an open, scrollable list of rows instead of a dropdown. */
.stApp [class*="st-key-fiq_results_"] {{ background: {CARD}; border-radius: 12px; }}
.stApp [class*="st-key-fiq_results_"] [role="radiogroup"] {{ gap: 0.1rem; }}
.stApp [class*="st-key-fiq_results_"] [role="radiogroup"] > div {{ width: 100%; margin: 0;
  padding: 0.3rem 0.55rem; border-radius: 8px; cursor: pointer;
  position: relative; align-self: stretch; box-sizing: border-box; }}
/* The whole row, caption included, selects the player. */
.stApp [class*="st-key-fiq_results_"] [role="radiogroup"] > div > label::after {{ content: "";
  position: absolute; inset: 0; z-index: 1; }}
.stApp [class*="st-key-fiq_results_"] [role="radiogroup"] > div:hover {{
  background: color-mix(in srgb, var(--page, {PITCH}) 8%, {CARD}); }}
.stApp [class*="st-key-fiq_results_"] [role="radiogroup"] > div:has(input:checked) {{
  background: color-mix(in srgb, var(--page, {PITCH}) 15%, {CARD});
  box-shadow: inset 3px 0 0 var(--page, {PITCH}); }}
{MOVES_CSS}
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


PAGE_SUBTITLES = {
    "role_finder": "Pick a player, or type in statistics, to see the role they fit best "
                   "and why.",
    "player_profile": "One player's season at a glance: strengths, touch map and role "
                      "over time.",
    "similar_players": "Players whose statistics look most like the one you pick.",
    "compare_players": "Two players side by side: profile, likely roles and the biggest "
                       "differences.",
    "out_of_position": "Players whose statistics point to a different role from the one "
                       "they played.",
    "role_explorer": "What a typical player in each role does, per 90 minutes.",
    "pipeline_console": "Data pipeline runs, model versions, drift and live dashboards.",
    "help": "How to use FootballIQ and what the numbers mean.",
}


def kickoff_intro() -> None:
    """Show the kick-off animation once per session (a ball rolls to the centre spot)."""
    if st.session_state.get("intro_shown"):
        st.empty()      # keep the slot, so later elements keep their place and their state
        return
    st.session_state["intro_shown"] = True
    st.markdown('<div class="fiq-intro" aria-hidden="true"><div class="fiq-intro-ball"></div>'
                '<div class="fiq-intro-word">FootballIQ</div></div>', unsafe_allow_html=True)


def setup_page(title: str, page_id: str) -> ApiClient:
    """Common page setup: config, styles, metrics, header; returns the API client."""
    st.set_page_config(page_title=f"FootballIQ · {title}",
                       page_icon=":material/sports_soccer:", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    config = load_config()
    start_metrics_server(config.metrics_port)
    PAGE_VIEWS.labels(page_id).inc()
    kickoff_intro()
    sidebar_mascot()
    accent = PAGE_ACCENTS.get(page_id, PITCH_DEEP)
    stripes = f"--page-stripes: {ROLE_STRIPES};" if page_id == "role_explorer" else ""
    st.markdown(f"<style>:root {{ --page: {accent}; {stripes} }}</style>", unsafe_allow_html=True)
    with st.container(key="fiq_banner"):
        st.title(title)
        subtitle = PAGE_SUBTITLES.get(page_id)
        if subtitle:
            st.markdown(f'<p class="fiq-sub">{html.escape(subtitle)}</p>',
                        unsafe_allow_html=True)
    return get_client()


@st.cache_resource
def get_client() -> ApiClient:
    """One shared API client per UI process."""
    config = load_config()
    return ApiClient(config.api_base_url, timeout=config.request_timeout)


def chart(fig: go.Figure) -> None:
    """Render a Plotly figure with the FootballIQ template (not Streamlit's chart theme)."""
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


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


def _result_titles(results: list[dict[str, Any]]) -> list[str]:
    """One unique line per search result: name, team, competition and season.

    Streamlit tells radio options apart by their text, so two equal titles would select the
    wrong player; a rare repeat gets a number.
    """
    titles: list[str] = []
    for r in results:
        where = ", ".join(str(x) for x in (r.get("team_name"), r.get("competition_name"),
                                           r.get("season_name")) if x)
        title = f"{r['player_name']} — {where}"
        repeat = sum(t == title or t.startswith(f"{title} (") for t in titles)
        titles.append(f"{title} ({repeat + 1})" if repeat else title)
    return titles


def choose_player(results: list[dict[str, Any]], key: str, query: str,
                  remembered: str | None = None) -> dict[str, Any] | None:
    """Show every search result as an open list to click; nothing is pre-selected.

    A single match is selected straight away. The widget key includes the query, so a new
    search starts with a fresh choice, while a player chosen earlier stays selected.
    """
    first_seen: dict[str, int] = {}
    for r in results:                      # keep the search order of names, newest season first
        first_seen.setdefault(r["player_name"], len(first_seen))
    results = sorted(sorted(results, key=lambda r: str(r.get("season_name", "")), reverse=True),
                     key=lambda r: first_seen[r["player_name"]])
    titles = _result_titles(results)
    keys = [r["player_key"] for r in results]
    index = keys.index(remembered) if remembered in keys else (0 if len(results) == 1 else None)
    count = f"{len(results)} players found" if len(results) > 1 else "1 player found"
    with st.container(key=f"fiq_results_{key}", height=min(300, 58 + 50 * len(results))):
        position = st.radio(f"{count}: click one to choose it", range(len(results)),
                            index=index, format_func=lambda i: titles[i],
                            captions=[f"Played as {r['role_label']}" for r in results],
                            key=f"{key}_choice_{query.strip().lower()}")
    return None if position is None else results[position]


def player_picker(client: ApiClient, key: str = "picker") -> str | None:
    """Search box + open result list; remembers the chosen player across pages."""
    search_col, choice_col = st.columns([2, 3], vertical_alignment="top")
    query = search_col.text_input("Search a player by name or team", key=f"{key}_query",
                                  placeholder="e.g. Kanté, Özil, Juventus", max_chars=60)
    if not query.strip():
        remembered = st.session_state.get("player")
        if remembered:
            st.caption(f"Selected: {player_label(remembered)}")
            return remembered["player_key"]
        st.markdown('<div class="fiq-empty"><div class="fiq-juggle"></div><div>'
                    '<b>Search for a player to kick off</b><span>Type at least two letters '
                    'of a name or a team, for example Kanté or Barcelona.</span></div></div>',
                    unsafe_allow_html=True)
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
    remembered = (st.session_state.get("player") or {}).get("player_key")
    with choice_col:
        choice = choose_player(results, key, query, remembered)
    if choice is None:
        return None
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
        return ""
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
    name = html.escape(prediction.get("player_name") or "")
    meta = _card_meta(prediction)
    # Typed-in statistics have no player: show the name only if one was given, no filler text.
    heading = ((f'<div><p class="fiq-name">{name}</p>'
                + (f'<p class="fiq-meta">{meta}</p>' if meta else "") + "</div>") if name else "")
    alternatives = prediction.get("alternatives") or []
    alt_items = "".join(f"<li><span>{html.escape(a['label'])}</span>"
                        f"<span>{a['probability']:.0%}</span></li>" for a in alternatives)
    alt_block = (f'<div><p class="fiq-muted" style="margin:0 0 .15rem">Could also play</p>'
                 f'<ul class="fiq-alt">{alt_items}</ul></div>') if alternatives else ""
    scene = move_scene(role, color, _tint(color, 0.86))
    kit_class = "fiq-kit mv-has" if scene else "fiq-kit"
    st.markdown(
        f'<div class="fiq-card" style="--role-color:{color};--role-tint:{_tint(color)}">'
        f'<div class="{kit_class}">{scene}</div>'
        f'<div class="fiq-badge" aria-hidden="true"><span>{html.escape(role)}</span></div>'
        f'<div class="fiq-body">'
        f'{heading}'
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


def formation_svg(prediction: dict[str, Any]) -> str:
    """Animated formation: players run out from the centre spot to their usual positions,
    then the ball is passed to the predicted role. Dot size = probability of that role."""
    predicted = prediction["predicted_role"]
    probs = {p["role"]: float(p["probability"]) for p in prediction["probabilities"]}
    line = 'stroke="#FFFFFF" stroke-opacity="0.85" stroke-width="0.5" fill="none"'
    parts = [
        f'<rect x="-4" y="-4" width="128" height="88" rx="2" fill="{PITCH}"/>',
        f'<rect x="0" y="0" width="120" height="80" {line}/>',
        f'<line x1="60" y1="0" x2="60" y2="80" {line}/>',
        f'<circle cx="60" cy="40" r="10" {line}/>',
        '<circle cx="60" cy="40" r="0.7" fill="#FFFFFF"/>',
        f'<rect x="0" y="18" width="18" height="44" {line}/>',
        f'<rect x="102" y="18" width="18" height="44" {line}/>',
        f'<rect x="0" y="30" width="6" height="20" {line}/>',
        f'<rect x="114" y="30" width="6" height="20" {line}/>',
    ]
    ball_at = (60.0, 40.0)
    order = 0
    for role, spots in ROLE_SPOTS.items():
        prob = probs.get(role, 0.0)
        radius = 3.2 + 3.4 * prob ** 0.5
        is_pick = role == predicted
        stroke = FOIL if is_pick else "#FFFFFF"
        for x, y in spots:
            share = f"{prob:.0%}" if prob >= 0.005 else "<1%"   # every role gets its number
            label = (f'<text x="{x}" y="{y + radius + 3.4:.1f}" font-size="2.7" fill="#FFFFFF" '
                     f'fill-opacity="{1 if prob >= 0.05 else 0.8}" text-anchor="middle" '
                     f'stroke="{PITCH_DEEP}" stroke-width="0.7" paint-order="stroke" '
                     f'font-weight="600">{html.escape(share)}</text>')
            ring = (f'<circle class="fiq-f-ring" cx="{x}" cy="{y}" r="{radius:.1f}"/>'
                    if is_pick else "")
            parts.append(
                f'<g class="fiq-f-player" style="--sx:{60 - x}px;--sy:{40 - y}px;'
                f'--d:{order * 0.08:.2f}s"><title>{html.escape(role)}: {prob:.0%}</title>'
                f'{ring}<circle cx="{x}" cy="{y}" r="{radius:.1f}" fill="{ROLE_COLORS[role]}" '
                f'stroke="{stroke}" stroke-width="{1.1 if is_pick else 0.45}"/>'
                f'<text x="{x}" y="{y + 0.95}" font-size="2.6" fill="#FFFFFF" '
                f'text-anchor="middle" font-weight="700">{html.escape(role)}</text>{label}</g>')
            order += 1
            if is_pick and ball_at == (60.0, 40.0):
                ball_at = (x + radius * 0.8, y + radius * 0.8)
    parts.append(
        f'<g class="fiq-f-ball" style="--bx:{ball_at[0]:.1f}px;--by:{ball_at[1]:.1f}px">'
        f'<image href="{BALL_SVG}" x="-2.1" y="-2.1" width="4.2" height="4.2"/></g>')
    summary = html.escape(f"Formation: predicted role {prediction['role_label']}, "
                          f"{float(prediction['confidence']):.0%}")
    return (f'<svg class="fiq-formation" viewBox="-4 -4 128 88" role="img" '
            f'aria-label="{summary}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}'
            f'</svg><p class="fiq-muted" style="text-align:right;margin:.2rem 0 0;'
            f'font-size:.8rem">'
            f'attacking direction →</p>')


def probability_chart(prediction: dict[str, Any]) -> go.Figure:
    """Horizontal bars of role probabilities, in pitch order from defence to attack."""
    order = list(ROLE_COLORS)
    probs = sorted(prediction["probabilities"], key=lambda p: -order.index(p["role"]))
    fig = go.Figure(go.Bar(
        x=[p["probability"] * 100 for p in probs], y=[p["label"] for p in probs],
        orientation="h", marker_color=[ROLE_COLORS.get(p["role"], MUTED) for p in probs],
        text=[f"{p['probability']:.0%}" if p["probability"] >= 0.01 else "" for p in probs],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
    fig.update_layout(height=215, margin={"l": 10, "r": 44, "t": 4, "b": 4}, bargap=0.3,
                      xaxis={"visible": False, "range": [0, 108]},
                      yaxis={"tickfont": {"size": 13}})
    return fig


def explanation_chart(prediction: dict[str, Any]) -> go.Figure:
    """Bars showing which statistics pushed towards or away from the predicted role."""
    items = list(reversed(prediction["explanation"]))
    fig = go.Figure(go.Bar(
        x=[i["contribution"] for i in items], y=[i["label"] for i in items], orientation="h",
        marker_color=[SUPPORTS if i["contribution"] >= 0 else OPPOSES for i in items],
        hovertext=[f"{i['description']}<br>value {i['value']:.2f}" for i in items],
        hoverinfo="text"))
    fig.update_layout(height=max(260, 34 * len(items)), bargap=0.3,
                      margin={"l": 10, "r": 20, "t": 6, "b": 30},
                      yaxis={"tickfont": {"size": 13}},
                      xaxis={"title": "influence on the prediction", "zeroline": True,
                             "zerolinecolor": INK, "zerolinewidth": 1.5})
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


def model_note(prediction: dict[str, Any], n_features: int | None, manual: bool,
               latency_ms: float | None = None) -> str:
    """What the model did, shown above the result, with the time the answer took."""
    count = f"{n_features} " if n_features else ""
    version = prediction.get("model_version")
    model = f"FootballIQ's role model (version {version})" if version else "FootballIQ's role model"
    timing = (f' <span class="fiq-latency">Answered in {latency_ms:,.0f} ms</span>'
              if latency_ms is not None else "")
    if manual:
        return (f"{model} predicted this role from the {count}statistics entered above, "
                f"all per 90 minutes.{timing}")
    name = html.escape(prediction.get("player_name") or "this player")
    return (f"{model} predicted this role from {name}'s {count}season statistics, all per 90 "
            "minutes. The position the player was listed in is not an input; it is shown only "
            f"for comparison.{timing}")


SCROLL_SCRIPT = """
(() => {
  const go = () => {
    const target = document.querySelector(".fiq-anchor-%s");
    if (target) target.scrollIntoView({behavior: "smooth", block: "start"});
  };
  setTimeout(go, 250);   // after the result has been laid out and the clicked button settles
})();
"""


def show_prediction(prediction: dict[str, Any], anchor: str = "result", note: str = "",
                    scroll: bool = False) -> None:
    """Full result in two balanced columns: card and role chances | pitch and reasons.

    ``note`` says what the model used; ``scroll`` brings the result into view once, right
    after a new prediction (the script is a fixed string, so it passes the HTML sanitiser).
    """
    st.markdown(f'<div class="fiq-anchor-{anchor}"></div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<p class="fiq-model-note">{note}</p>', unsafe_allow_html=True)
    if scroll:
        nonce = st.session_state.get("scroll_nonce", 0) + 1
        st.session_state["scroll_nonce"] = nonce
        st.html(f'<span hidden data-nonce="{nonce}"></span>'
                f"<script>{SCROLL_SCRIPT % anchor}</script>", unsafe_allow_javascript=True)
    left, right = st.columns([5, 7], gap="large")
    with left:
        role_card(prediction)
        st.subheader("Chance of each role")
        chart(probability_chart(prediction))
    with right:
        st.subheader("Where the statistics place this player")
        st.markdown(formation_svg(prediction), unsafe_allow_html=True)
        st.subheader("Why this role?")
        st.markdown('<p class="fiq-sub">Green bars point towards the predicted role, red bars '
                    'away from it; longer bars matter more.</p>', unsafe_allow_html=True)
        chart(explanation_chart(prediction))
    method = prediction.get("explanation_method")
    st.caption(f"Model version {prediction.get('model_version')}, explanation method: {method}")


def wrap_label(text: str, width: int = 14) -> str:
    """Break a long axis label onto two lines at the space nearest the middle."""
    if len(text) <= width or " " not in text:
        return text
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    cut = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return f"{text[:cut]}<br>{text[cut + 1:]}"


def radar_chart(features: list[dict[str, Any]], key: str = "percentile_all",
                name: str = "Player", compare: list[dict[str, Any]] | None = None,
                compare_name: str = "") -> go.Figure:
    """Percentile radar of a player (optionally against another player)."""
    labels = [wrap_label(f["label"]) for f in features]
    fig = go.Figure(go.Scatterpolar(r=[f[key] for f in features] + [features[0][key]],
                                    theta=labels + [labels[0]], fill="toself", name=name,
                                    line_color=INK, fillcolor="rgba(27,31,59,0.16)"))
    if compare:
        fig.add_trace(go.Scatterpolar(r=[f[key] for f in compare] + [compare[0][key]],
                                      theta=labels + [labels[0]], fill="toself",
                                      name=compare_name, line_color=ROLE_COLORS["W"],
                                      fillcolor="rgba(217,70,31,0.18)"))
    fig.update_layout(polar={"radialaxis": {"range": [0, 100], "showticklabels": False,
                                            "ticks": ""},
                             "angularaxis": {"tickfont": {"size": 12}}},
                      height=360, margin={"l": 90, "r": 90, "t": 24, "b": 24},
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
        hovertemplate="%{z:.1f}% of touches<extra></extra>", showscale=False,
        textfont={"size": 12}))
    fig.update_layout(shapes=pitch_shapes(), height=300,
                      margin={"l": 0, "r": 0, "t": 0, "b": 22},
                      xaxis={"range": [0, 120], "visible": False, "fixedrange": True},
                      yaxis={"range": [0, 80], "visible": False, "scaleanchor": "x",
                             "fixedrange": True},
                      annotations=[{"x": 120, "y": 0, "yanchor": "top", "xanchor": "right",
                                    "text": "attacking direction →", "showarrow": False,
                                    "font": {"color": MUTED, "size": 11}}])
    return fig


def short_season(season: str) -> str:
    """``2015/2016`` -> ``15/16``; single-year seasons stay as they are."""
    if "/" in season:
        start, end = season.split("/", 1)
        return f"{start[-2:]}/{end[-2:]}"
    return season


def timeline_chart(timeline: dict[str, Any]) -> go.Figure:
    """One stacked bar per season: how strongly that season's statistics point to each role."""
    seasons = timeline["seasons"]
    labels = [f"{short_season(s['season_name'])}<br>{s['competition_name'][:14]}"
              for s in seasons]
    roles = [r for r in ROLE_COLORS
             if any(p["role"] == r and p["probability"] >= 0.02
                    for s in seasons for p in s["probabilities"])]
    fig = go.Figure()
    for role in roles:
        values = [next((p["probability"] * 100 for p in s["probabilities"]
                        if p["role"] == role), 0.0) for s in seasons]
        fig.add_trace(go.Bar(x=labels, y=values, name=role, marker_color=ROLE_COLORS[role],
                             hovertemplate=f"{role}: %{{y:.0f}}%<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.35, height=330, showlegend=True,
                      yaxis={"range": [0, 100], "ticksuffix": "%"},
                      xaxis={"tickangle": 0, "tickfont": {"size": 11}},
                      margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      legend={"orientation": "h", "y": -0.25, "x": 0})
    return fig


def role_minutes_chart(role_minutes: dict[str, float]) -> go.Figure:
    """Minutes the player spent in each role, coloured by role."""
    order = [r for r in ROLE_COLORS if r in role_minutes]
    fig = go.Figure(go.Bar(
        x=[role_minutes[r] for r in order][::-1], y=order[::-1], orientation="h",
        marker_color=[ROLE_COLORS[r] for r in order][::-1],
        text=[f"{role_minutes[r]:.0f}" for r in order][::-1], textposition="outside",
        cliponaxis=False, hovertemplate="%{y}: %{x:.0f} minutes<extra></extra>"))
    fig.update_layout(height=60 + 38 * len(order), bargap=0.35, xaxis={"visible": False},
                      yaxis={"tickfont": {"size": 13}},
                      margin={"l": 10, "r": 50, "t": 6, "b": 6})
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
