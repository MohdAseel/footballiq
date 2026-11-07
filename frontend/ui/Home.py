"""Role Finder: predict the role of an existing player or of manually entered statistics."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ui.api_client import ApiClient
from ui.components import GROUP_LABELS, call, footer, player_picker, setup_page, show_prediction

SLIDER_FEATURES = {"avg_x", "avg_width", "std_x", "std_y", "pass_completion", "dribble_success"}


@st.cache_data(ttl=600, show_spinner=False)
def load_features(_client: ApiClient) -> list[dict[str, Any]]:
    """Feature metadata (labels, ranges, defaults); cached for 10 minutes."""
    return _client.features()


@st.cache_data(ttl=600, show_spinner=False)
def load_roles(_client: ApiClient) -> list[dict[str, Any]]:
    """Role list; cached for 10 minutes."""
    return _client.roles()


@st.cache_data(ttl=600, show_spinner=False)
def load_role_profile(_client: ApiClient, role: str) -> dict[str, Any]:
    """Role profile; cached for 10 minutes."""
    return _client.role_profile(role)


def existing_player_tab(client: ApiClient) -> None:
    """Pick a player from the database and predict the role."""
    key = player_picker(client, key="finder")
    if key and st.button("Find this player's role", type="primary", key="predict_existing"):
        with st.spinner("Analysing the player's statistics..."):
            prediction = call(client.predict_player, key)
        if prediction:
            st.session_state["last_prediction"] = prediction
    prediction = st.session_state.get("last_prediction")
    if prediction and prediction.get("player_key") == key:
        show_prediction(prediction)


def _apply_template(features: list[dict[str, Any]], values: dict[str, float]) -> None:
    """Pre-fill the manual form, clamping each value into the allowed range."""
    for f in features:
        value = values.get(f["feature"], f["default"])
        st.session_state[f"in_{f['feature']}"] = float(min(max(value, f["min"]), f["max"]))


def manual_tab(client: ApiClient) -> None:
    """Form with every model input, pre-filled from a template player."""
    features = call(load_features, client)
    roles = call(load_roles, client)
    if not features or roles is None:
        return
    options = ["Average player"] + [f"Typical {r['label']}" for r in roles]
    template = st.selectbox("Start from", options, help="Pre-fills the form. Then adjust the "
                            "numbers you know about the player.")
    if st.session_state.get("template") != template or "in_avg_x" not in st.session_state:
        values: dict[str, float] = {}
        if template != "Average player":
            role = roles[options.index(template) - 1]["role"]
            profile = call(load_role_profile, client, role)
            if profile:
                values = {f["feature"]: f["median"] for f in profile["features"]}
        _apply_template(features, values)
        st.session_state["template"] = template

    with st.form("manual_form"):
        name = st.text_input("Player name (optional)", max_chars=100)
        for group, label in GROUP_LABELS.items():
            items = [f for f in features if f["group"] == group]
            with st.expander(label, expanded=group in ("attacking", "spatial")):
                cols = st.columns(2)
                for i, f in enumerate(items):
                    widget = cols[i % 2]
                    kwargs = {"min_value": float(f["min"]), "max_value": float(f["max"]),
                              "key": f"in_{f['feature']}",
                              "help": f"{f['description']}. Usual range "
                                      f"{f['typical_low']:.2f}–{f['typical_high']:.2f}."}
                    if f["feature"] in SLIDER_FEATURES:
                        widget.slider(f["label"], step=0.01, **kwargs)
                    else:
                        widget.number_input(f["label"], step=0.05, format="%.2f", **kwargs)
        submitted = st.form_submit_button("Find the role", type="primary")
    if submitted:
        stats = {f["feature"]: float(st.session_state[f"in_{f['feature']}"]) for f in features}
        with st.spinner("Analysing the statistics..."):
            prediction = call(client.predict, stats, name.strip() or None)
        if prediction:
            st.session_state["manual_prediction"] = prediction
    if st.session_state.get("manual_prediction"):
        show_prediction(st.session_state["manual_prediction"])


def main() -> None:
    """Render the Role Finder page."""
    client = setup_page("Role Finder", "role_finder")
    st.markdown("Find out which **tactical role** a footballer's statistics fit best — "
                "with a confidence score, alternative roles and the reasons behind it.")
    existing, manual = st.tabs(["🔎 Existing player", "✍️ Enter statistics"])
    with existing:
        existing_player_tab(client)
    with manual:
        manual_tab(client)
    footer()


main()
