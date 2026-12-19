"""Examples, packaging and container files stay in step with the code."""
import importlib.util
import json
import re
import tomllib
from pathlib import Path

import pytest

from meshmind import registry, styles
from meshmind.api import _is_loopback, serve
from meshmind.errors import InvalidInput
from meshmind.store import Workspace

ROOT = Path(__file__).resolve().parents[1]


def test_style_example_saves(ws):
    body = json.loads((ROOT / "examples/styles/moss-stone.json").read_text())
    st = styles.save(ws, "moss-stone", body)
    assert st["version"] == 1 and st["name"] == "moss-stone"


def test_model_example_is_blocked_with_reasons(tmp_path):
    ws = Workspace.open(tmp_path / "ws")
    (Path(ws.root) / "models").mkdir(exist_ok=True)
    (Path(ws.root) / "models/local-trellis-test.json").write_text((ROOT / "examples/models/local-trellis-test.json").read_text())
    profiles = registry.load_profiles(ws)
    assert "local-trellis-test" in profiles
    r = registry.readiness(profiles["local-trellis-test"])
    assert not r["ready"]
    codes = {b["code"] for b in r["blockers"]}
    assert "license.not_cleared" in codes and "weights.unpinned" in codes


def test_reference_example_is_a_png():
    assert (ROOT / "examples/reference-rock.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_seed_showcase_builds_the_screenshot_project(tmp_path):
    spec = importlib.util.spec_from_file_location("seed_showcase", ROOT / "examples/seed_showcase.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ws = mod.seed(str(tmp_path / "show"))
    assets = {a["title"]: a for a in ws.list_assets()}
    assert {"Treasure chest", "Anvil", "Supply crate (mirrored)"} <= set(assets)
    chest = ws.get_revision(assets["Treasure chest"]["active_revision"])
    assert chest["source_kind"] == "lod"
    con = ws.connect()
    try:
        assert con.execute("SELECT COUNT(*) FROM export").fetchone()[0] == 1
    finally:
        con.close()


@pytest.mark.parametrize("host,ok", [("127.0.0.1", True), ("localhost", True), ("::1", True),
                                      ("0.0.0.0", False), ("192.168.1.20", False), ("example.com", False)])
def test_is_loopback(host, ok):
    assert _is_loopback(host) is ok


def test_serve_refuses_public_bind_outside_container(tmp_path):
    with pytest.raises(InvalidInput):
        serve(str(tmp_path / "ws"), host="0.0.0.0", port=0)
    with pytest.raises(InvalidInput):
        serve(str(tmp_path / "ws"), host="10.0.0.5", port=0, container=True)


def test_version_matches_package():
    import meshmind
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["version"] == meshmind.__version__
    assert meta["project"]["license"]["text"] == "Apache-2.0"
    assert "Apache License" in (ROOT / "LICENSE").read_text()


def test_package_data_covers_runtime_files():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    data = meta["tool"]["setuptools"]["package-data"]["meshmind"]
    assert {"static/*", "models/*.json", "engine_scripts/*"} <= set(data)


def test_dockerfile_and_compose_are_consistent():
    docker = (ROOT / "Dockerfile").read_text()
    compose = (ROOT / "compose.yaml").read_text()
    assert "MESHMIND_CONTAINER=1" in docker and "/v1/health" in docker
    assert "USER mesh" in docker
    assert re.search(r'"127\.0\.0\.1:8765:8765"', compose), "publish the studio on loopback only"
    assert "examples/seed_showcase.py" in compose


def test_ci_runs_lint_tests_demo_and_docker():
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    for needle in ("ruff check", "pytest -q", "demo --out", "meshmind evaluate", "docker build"):
        assert needle in ci


def test_no_secret_looking_strings_in_repo():
    pattern = re.compile(r"(AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|xox[bap]-[A-Za-z0-9-]{10,}|"
                         r"-----BEGIN [A-Z ]*PRIVATE KEY-----)")
    for path in ROOT.rglob("*"):
        if path.is_dir() or any(p in path.parts for p in (".git", "__pycache__", ".pytest_cache", ".ruff_cache")):
            continue
        if path.suffix in {".png", ".zip", ".glb"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert not pattern.search(text), path
