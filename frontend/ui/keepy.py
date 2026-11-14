"""Sidebar mascot with a keepy-up mini game.

The footballer (``static/freestyler.svg``) juggles on his own; tapping the ball starts a short
keepy-up game run by ``static/keepy.js`` in the browser. Nothing is sent to the backend, so the
game adds no server load. Both files are inlined because ``st.html`` renders into the page itself.
"""

from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from pathlib import Path

import streamlit as st

STATIC = Path(__file__).resolve().parent / "static"
STAGE_HEIGHT = 250  # px; the stage spans the sidebar width so the ball can travel sideways
TAG_LIKE = re.compile(r"<[/\w!]")  # script text that the sanitiser treats as markup

CSS = f"""
<style>
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.fiq-keepy) {{
  position: absolute; left: 0; right: 0; bottom: 0; z-index: 1; margin: 0; }}
@media (max-height: 720px) {{
  section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.fiq-keepy) {{
    display: none; }} }}
.fiq-keepy {{ position: relative; user-select: none; -webkit-user-select: none; }}
.fiq-keepy .fk-stage {{ position: relative; height: {STAGE_HEIGHT}px; touch-action: manipulation;
  cursor: pointer; outline: none; }}
.fiq-keepy .fk-stage:focus-visible {{ box-shadow: inset 0 0 0 2px #E3B23C; border-radius: 8px; }}
.fiq-keepy .fk-stage > svg {{ position: absolute; left: 50%; bottom: 2px; width: 128px;
  height: 176px;
  translate: -50% 0; overflow: visible; pointer-events: none; }}
.fiq-keepy .fk-hud {{ position: absolute; top: 4px; left: 0; right: 0; text-align: center;
  pointer-events: none; line-height: 1.1; }}
.fiq-keepy .fk-score {{ display: block; font-family: var(--fiq-display, sans-serif);
  font-stretch: 125%; font-weight: 800; font-size: 1.9rem; color: #FFFFFF;
  font-variant-numeric: tabular-nums; min-height: 0; }}
.fiq-keepy .fk-score:empty {{ display: none; }}
.fiq-keepy .fk-label {{ display: block; font-size: 0.76rem; color: #AEB4C8 !important;
  letter-spacing: 0.02em; }}
.fiq-keepy .fk-msg {{ position: absolute; top: 58px; left: 0; right: 0; text-align: center;
  font-weight: 600; font-size: 0.85rem; color: #E3B23C !important; opacity: 0;
  pointer-events: none; }}
.fiq-keepy .fk-msg.fk-pop {{ animation: fk-pop 1.6s ease-out both; }}
@media (prefers-reduced-motion: reduce) {{ .fiq-keepy .fk-msg.fk-pop {{ opacity: 1; }} }}
@keyframes fk-pop {{ 0% {{ opacity: 0; translate: 0 8px; scale: 0.8; }}
  15% {{ opacity: 1; translate: 0 0; scale: 1.08; }} 25% {{ scale: 1; }}
  75% {{ opacity: 1; }} 100% {{ opacity: 0; translate: 0 -10px; }} }}
.fiq-keepy .fk-game-ball {{ position: absolute; left: 0; top: 0; width: 18px; height: 18px;
  pointer-events: none; will-change: transform; }}
.fiq-keepy .fk-game-ball[hidden] {{ display: none; }}
.fiq-keepy .fk-game-ball svg {{ display: block; width: 18px; height: 18px; }}
/* Game mode: freeze the freestyle loop, hide its ball, stand ready. */
.fiq-keepy.fk-game svg [class^="fk-"] {{ animation: none; }}
.fiq-keepy.fk-game .fk-ball, .fiq-keepy.fk-game .fk-shadow {{ display: none; }}
.fiq-keepy.fk-game .fk-thigh {{ transform: rotate(-3deg); }}
.fiq-keepy.fk-game .fk-shin {{ transform: rotate(5deg); }}
.fiq-keepy.fk-game .fk-head {{ transform: rotate(-6deg); }}
.fiq-keepy.fk-r-foot svg .fk-thigh {{ animation: fk-k-thigh-foot 0.36s ease-out; }}
.fiq-keepy.fk-r-foot svg .fk-shin {{ animation: fk-k-shin-foot 0.36s ease-out; }}
.fiq-keepy.fk-r-knee svg .fk-thigh {{ animation: fk-k-thigh-knee 0.4s ease-out; }}
.fiq-keepy.fk-r-knee svg .fk-shin {{ animation: fk-k-shin-knee 0.4s ease-out; }}
.fiq-keepy.fk-r-head svg .fk-head {{ animation: fk-k-head 0.4s ease-out; }}
@keyframes fk-k-thigh-foot {{ 40% {{ transform: rotate(-50deg); }} }}
@keyframes fk-k-shin-foot {{ 40% {{ transform: rotate(40deg); }} }}
@keyframes fk-k-thigh-knee {{ 40% {{ transform: rotate(-90deg); }} }}
@keyframes fk-k-shin-knee {{ 40% {{ transform: rotate(90deg); }} }}
@keyframes fk-k-head {{ 35% {{ transform: rotate(-22deg); }} }}
</style>
"""

GAME_BALL = (
    '<svg class="fk-game-ball-svg" viewBox="-9 -9 18 18" width="18" height="18" aria-hidden="true">'
    '<circle r="8.2" fill="#FFFFFF" stroke="#1B1F3B" stroke-width="1.2"/>'
    '<path d="M0 -3.2 L3 -1 L1.9 2.6 L-1.9 2.6 L-3 -1 Z" fill="#1B1F3B"/>'
    '<path d="M0 -3.2 L0 -7.8 M3 -1 L7.4 -2.4 M1.9 2.6 L4.6 6.3 M-1.9 2.6 L-4.6 6.3 '
    'M-3 -1 L-7.4 -2.4" stroke="#1B1F3B" stroke-width="1.1"/></svg>'
)


@lru_cache(maxsize=1)
def keepy_html() -> str:
    """Return the self-contained widget: styles, an empty stage and the game script.

    Streamlit's HTML sanitiser removes inline SVG and any script whose text looks like markup, so
    the player and the ball travel base64-encoded and the script inserts them when it starts.
    """
    svg = (STATIC / "freestyler.svg").read_text(encoding="utf-8")
    svg = svg.replace("<svg ", '<svg aria-hidden="true" focusable="false" ', 1)
    assets = base64.b64encode(json.dumps({"player": svg, "ball": GAME_BALL}).encode()).decode()
    script = (STATIC / "keepy.js").read_text(encoding="utf-8")
    if TAG_LIKE.search(script):
        raise ValueError("keepy.js must not contain tag-like text; the sanitiser would drop it")
    return (
        f"{CSS}"
        '<div class="fiq-keepy">'
        '<div class="fk-stage" tabindex="0" role="button" '
        'aria-label="Keepy-up mini game: tap the ball, or press Space, to keep it in the air">'
        '<div class="fk-hud"><span class="fk-score" aria-live="polite"></span>'
        '<span class="fk-label">Tap the ball to play</span></div>'
        '<div class="fk-msg" aria-live="polite"></div>'
        '<div class="fk-game-ball" hidden></div>'
        "</div></div>"
        f'<script>window.FIQ_KEEPY_B64 = "{assets}";\n{script}</script>'
    )


def sidebar_mascot() -> None:
    """Render the mascot and mini game at the bottom of the sidebar."""
    with st.sidebar:
        st.html(keepy_html(), unsafe_allow_javascript=True)
