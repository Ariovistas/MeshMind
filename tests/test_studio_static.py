"""Static checks on the studio: every element the scripts look up exists, and the page stays CSP-clean."""
import re
from importlib import resources

import pytest

from meshmind.api import STATIC_FILES

STATIC = resources.files("meshmind").joinpath("static")
HTML = STATIC.joinpath("index.html").read_text(encoding="utf-8")
SCRIPTS = {n: STATIC.joinpath(n).read_text(encoding="utf-8") for n in STATIC_FILES if n.endswith(".js")}
IDS = set(re.findall(r'\bid="([^"]+)"', HTML))


def test_every_static_file_is_packaged():
    for name in STATIC_FILES:
        assert STATIC.joinpath(name).is_file(), name


def test_ids_are_unique():
    ids = re.findall(r'\bid="([^"]+)"', HTML)
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_script_lookups_exist(name):
    wanted = set(re.findall(r'\$\("#([A-Za-z][\w-]*)"\)', SCRIPTS[name]))
    wanted |= set(re.findall(r'getElementById\("([\w-]+)"\)', SCRIPTS[name]))
    missing = sorted(wanted - IDS)
    assert not missing, missing


def test_no_inline_script_or_handlers():
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", HTML)
    assert not re.search(r"\son[a-z]+=", HTML)
    for src in SCRIPTS.values():
        assert "eval(" not in src and "new Function" not in src


def test_no_inline_style_attributes():
    assert ' style="' not in HTML
    for src in SCRIPTS.values():
        assert ".style.cssText" not in src and 'setAttribute("style"' not in src


def test_scripts_load_in_dependency_order():
    order = re.findall(r'<script src="/static/([\w.]+)"', HTML)
    assert order == ["api.js", "viewer.js", "panels.js", "app.js"]


def test_no_external_resources():
    for text in [HTML, *SCRIPTS.values(), STATIC.joinpath("style.css").read_text(encoding="utf-8")]:
        assert "http://" not in text.replace("http://127.0.0.1", "")
        assert not re.search(r"https://(?!www\.w3\.org)", text)


def test_token_only_sent_on_writes():
    api = SCRIPTS["api.js"]
    assert "X-MeshMind-Token" in api
    assert re.search(r'method\s*!==\s*"GET"', api)


def test_fixture_options_are_real_fixtures():
    from meshmind import fixtures
    select = re.search(r'<select name="fixture">(.*?)</select>', HTML, re.S)
    assert select, "fixture select missing"
    opts = set(re.findall(r'<option value="([a-z_]+)"', select.group(1)))
    known = {"crate", "barrel", "rock", *fixtures.DEFECT_FIXTURES}
    assert opts and opts <= known
    assert {"crate", "intersecting_shells"} <= opts


def test_api_serves_each_static_file(tmp_path):
    from fastapi.testclient import TestClient

    from meshmind.api import create_app
    client = TestClient(create_app(str(tmp_path / "ws")), base_url="http://127.0.0.1")
    for name in STATIC_FILES:
        r = client.get(f"/static/{name}")
        assert r.status_code == 200 and r.content
    assert client.get("/static/../pyproject.toml").status_code in (404, 400)
    assert client.get("/static/nope.js").status_code == 404


@pytest.mark.parametrize("host,status", [("127.0.0.1:8765", 200), ("localhost:8765", 200), ("[::1]:8765", 200),
                                         ("testserver", 400), ("evil.example", 400), ("127.0.0.1.evil.example", 400)])
def test_host_header_allow_list(tmp_path, host, status):
    from fastapi.testclient import TestClient

    from meshmind.api import create_app
    client = TestClient(create_app(str(tmp_path / "ws")), base_url="http://127.0.0.1")
    assert client.get("/v1/health", headers={"Host": host}).status_code == status


def test_scripts_never_write_html_strings():
    for name, src in SCRIPTS.items():
        assert "innerHTML" not in src and "outerHTML" not in src and "insertAdjacentHTML" not in src, name
        assert "document.write" not in src, name
