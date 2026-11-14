"""UI tests: API client error mapping and rendering of every page against the fake backend."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui.api_client import UNREACHABLE, ApiClient, ApiError
from ui.components import STATUS_COLORS, dag_dot

UI = Path(__file__).resolve().parents[1] / "ui"
PAGES = ["Home.py", "pages/1_Player_Profile.py", "pages/2_Similar_Players.py",
         "pages/3_Compare_Players.py", "pages/4_Out_of_Position.py",
         "pages/5_Role_Explorer.py", "pages/6_Pipeline_Console.py", "pages/7_Help.py"]


def _client(handler) -> ApiClient:
    return ApiClient("http://api/api/v1", transport=httpx.MockTransport(handler))


def test_client_success() -> None:
    client = _client(lambda r: httpx.Response(200, json={"results": [{"player_key": "1"}]}))
    assert client.search_players("x") == [{"player_key": "1"}]


def test_client_maps_validation_errors() -> None:
    body = {"error": {"code": "validation_error", "message": "Some inputs are out of range.",
                      "details": [{"field": "stats.avg_x", "message": "too big"}]}}
    client = _client(lambda r: httpx.Response(422, json=body))
    with pytest.raises(ApiError) as caught:
        client.predict({"avg_x": 500})
    assert caught.value.status == 422
    assert caught.value.message == "Some inputs are out of range."
    assert caught.value.details[0]["field"] == "stats.avg_x"


def test_client_network_failure_is_friendly() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as caught:
        _client(down).roles()
    assert caught.value.message == UNREACHABLE


def test_client_non_json_error() -> None:
    client = _client(lambda r: httpx.Response(502, text="bad gateway"))
    with pytest.raises(ApiError, match="502"):
        client.model_info()


def test_dag_dot_colours() -> None:
    dot = dag_dot({"nodes": [{"id": "train", "status": "failed"}], "edges": []})
    assert '"train"' in dot and STATUS_COLORS["failed"] in dot


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_without_errors(page: str) -> None:
    app = AppTest.from_file(str(UI / page), default_timeout=30).run()
    assert not app.exception, app.exception
    assert app.title[0].value


def test_role_finder_existing_player_flow() -> None:
    app = AppTest.from_file(str(UI / "Home.py"), default_timeout=30).run()
    app.text_input(key="finder_query").input("test").run()
    app.button(key="predict_existing").click().run()
    assert not app.exception
    assert any("Matches the role" in s.value for s in app.success)


def test_role_finder_manual_flow() -> None:
    app = AppTest.from_file(str(UI / "Home.py"), default_timeout=30).run()
    app.selectbox[0].select("Typical Centre-Forward").run()
    assert app.session_state["in_avg_x"] == 90.0         # template pre-filled
    form_submit = [b for b in app.button if "Find the role" in b.label]
    form_submit[0].click().run()
    assert not app.exception
    assert app.session_state["manual_prediction"]["predicted_role"] == "CB"


def test_compare_page_flow() -> None:
    app = AppTest.from_file(str(UI / "pages/3_Compare_Players.py"), default_timeout=30).run()
    app.text_input(key="cmp_a_query").input("test").run()
    app.text_input(key="cmp_b_query").input("other").run()
    app.selectbox(key="cmp_b_choice").select_index(1).run()
    assert not app.exception
    assert any("Statistical similarity" in m.label for m in app.metric)


def test_profile_shows_heatmap_and_timeline() -> None:
    app = AppTest.from_file(str(UI / "pages/1_Player_Profile.py"), default_timeout=30).run()
    app.text_input(key="profile_query").input("test").run()
    assert not app.exception
    headers = [h.value for h in app.subheader]
    assert "Where the player touches the ball" in headers and "Role across seasons" in headers


def test_client_drops_unset_filters() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        return httpx.Response(200, json={"results": []})

    _client(handler).search_players("ab", 5, domain=None, competition="La Liga", season="")
    assert seen == {"query": "ab", "limit": "5", "competition": "La Liga"}


def test_keepy_widget_is_self_contained() -> None:
    """The mascot game needs no network, and its script survives Streamlit's sanitiser."""
    import base64
    import json
    import re

    from ui.keepy import TAG_LIKE, keepy_html

    page = keepy_html()
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    assert not TAG_LIKE.search(script)
    encoded = re.search(r'FIQ_KEEPY_B64 = "([A-Za-z0-9+/=]+)"', script).group(1)
    assets = json.loads(base64.b64decode(encoded))
    assert assets["player"].startswith("<svg") and "fk-thigh" in assets["player"]
    urls = re.findall(r"https?://[^\s\"')]+", page + assets["player"])
    assert set(urls) <= {"http://www.w3.org/2000/svg"}
