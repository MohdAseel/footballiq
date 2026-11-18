"""Role Finder: predict the role of an existing player or of manually entered statistics."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from ui.api_client import ApiClient
from ui.components import (
    GROUP_LABELS,
    call,
    footer,
    model_note,
    player_picker,
    setup_page,
    show_prediction,
)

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


def _feature_count(client: ApiClient) -> int | None:
    """Number of model inputs, for the sentence that explains the prediction."""
    features = call(load_features, client)
    return len(features) if features else None


def _timed(func: Any, *args: Any) -> tuple[Any, float]:
    """Run an API call and return its result with the time it took, in milliseconds."""
    start = time.perf_counter()
    result = call(func, *args)
    return result, (time.perf_counter() - start) * 1000


def existing_player_tab(client: ApiClient) -> None:
    """Pick a player from the list; the role is predicted as soon as the player is clicked."""
    before = (st.session_state.get("player") or {}).get("player_key")
    key = player_picker(client, key="finder")
    if not key:
        return
    prediction = st.session_state.get("last_prediction")
    scroll = False
    if not prediction or prediction.get("player_key") != key:
        with st.spinner("The model is reading the player's statistics..."):
            prediction, latency = _timed(client.predict_player, key)
        if not prediction:
            return
        st.session_state["last_prediction"] = prediction
        st.session_state["last_latency_ms"] = latency
        scroll = key != before                     # a new click: bring the result into view
    show_prediction(prediction, anchor="existing", scroll=scroll,
                    note=model_note(prediction, _feature_count(client), manual=False,
                                    latency_ms=st.session_state.get("last_latency_ms")))


def _apply_template(features: list[dict[str, Any]], values: dict[str, float]) -> None:
    """Pre-fill the manual form, clamping each value into the allowed range."""
    for f in features:
        value = values.get(f["feature"], f["default"])
        st.session_state[f"in_{f['feature']}"] = float(min(max(value, f["min"]), f["max"]))


def _predict_manual(client: ApiClient, features: list[dict[str, Any]], name: str) -> None:
    """Send the form values to the model and keep the result for the page."""
    stats = {f["feature"]: float(st.session_state[f"in_{f['feature']}"]) for f in features}
    with st.spinner("The model is reading the statistics..."):
        prediction, latency = _timed(client.predict, stats, name.strip() or None)
    if prediction:
        st.session_state["manual_prediction"] = prediction
        st.session_state["manual_latency_ms"] = latency
        st.session_state["manual_scroll"] = True
        st.session_state["manual_runs"] = st.session_state.get("manual_runs", 0) + 1


def _stat_inputs(features: list[dict[str, Any]]) -> None:
    """Every model input, one tab per group (all tabs stay rendered, so no value is lost)."""
    groups = [(g, label) for g, label in GROUP_LABELS.items()
              if any(f["group"] == g for f in features)]
    for (group, _), tab in zip(groups, st.tabs([label for _, label in groups]), strict=True):
        items = [f for f in features if f["group"] == group]
        cols = tab.columns(2)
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


def manual_tab(client: ApiClient) -> None:
    """Pick a starting player (the role is predicted at once), then adjust and predict again."""
    features = call(load_features, client)
    roles = call(load_roles, client)
    if not features or roles is None:
        return
    options = ["Average player"] + [f"Typical {r['label']}" for r in roles]
    template = st.selectbox("Start from", options, index=None,
                            placeholder="Choose a starting player, e.g. Average player",
                            help="Fills in every statistic and shows the predicted role straight "
                                 "away. Then adjust the numbers you know and find the role again.")
    if "in_avg_x" not in st.session_state:
        _apply_template(features, {})                 # average values until a template is chosen
    if template is not None and st.session_state.get("template") != template:
        values: dict[str, float] = {}
        if template != "Average player":
            role = roles[options.index(template) - 1]["role"]
            profile = call(load_role_profile, client, role)
            if profile:
                values = {f["feature"]: f["median"] for f in profile["features"]}
        _apply_template(features, values)
        st.session_state["template"] = template
        _predict_manual(client, features, "")

    has_result = bool(st.session_state.get("manual_prediction"))
    with st.form("manual_form"):
        name_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
        name = name_col.text_input("Player name (optional)", max_chars=100)
        submitted = button_col.form_submit_button("Find the role", type="primary",
                                                  icon=":material/sports_soccer:",
                                                  width="stretch")
        label = ("Statistics used (open to adjust them)" if has_result
                 else "Statistics (adjust the numbers you know)")
        # A new key per prediction: the panel starts folded after each result, while the
        # statistics keep their own keys and values.
        with st.expander(label, expanded=not has_result,
                         key=f"manual_stats_{st.session_state.get('manual_runs', 0)}"):
            _stat_inputs(features)
    if submitted:
        _predict_manual(client, features, name)
        if st.session_state.get("manual_scroll"):
            st.rerun()                                 # redraw with the panel collapsed
    prediction = st.session_state.get("manual_prediction")
    if prediction:
        show_prediction(prediction, anchor="manual",
                        scroll=st.session_state.pop("manual_scroll", False),
                        note=model_note(prediction, len(features), manual=True,
                                        latency_ms=st.session_state.get("manual_latency_ms")))


def main() -> None:
    """Render the Role Finder page."""
    client = setup_page("Role Finder", "role_finder")
    existing, manual = st.tabs(["Existing player", "Enter statistics"], key="finder_tabs")
    with existing:
        existing_player_tab(client)
    with manual:
        manual_tab(client)
    footer()


main()
