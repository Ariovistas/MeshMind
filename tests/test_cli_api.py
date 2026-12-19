import json
import time

import pytest
from fastapi.testclient import TestClient

from meshmind import fixtures
from meshmind.api import create_app
from meshmind.cli import main
from meshmind.glb import write_glb


def run(capsys, *args):
    code = main(["--json", *args])
    out = capsys.readouterr().out
    return code, (json.loads(out) if out.strip().startswith(("{", "[")) else out)


def test_cli_inspect_validate_and_exit_codes(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    good = tmp_path / "cube.glb"
    good.write_bytes(write_glb(fixtures.uv_cube()))
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"glTF garbage")
    assert run(capsys, "--workspace", ws, "validate", str(good))[0] == 0
    assert run(capsys, "--workspace", ws, "validate", str(bad))[0] == 2
    code, rep = run(capsys, "--workspace", ws, "inspect", str(good))
    assert code == 0 and rep["topology"]["classification"] == "CLOSED_MANIFOLD"
    assert run(capsys, "--workspace", ws, "inspect", str(tmp_path / "missing.glb"))[0] == 2
    assert main(["--workspace", ws, "doctor"]) == 0


def test_cli_fixture_repair_optimize_export_verify(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    code, out = run(capsys, "--workspace", ws, "fixture", "flipped")
    assert code == 0
    rid = out["revision_id"]
    code, out = run(capsys, "--workspace", ws, "repair", rid)
    assert code == 0 and out["state"] == "SUCCEEDED"
    code, out = run(capsys, "--workspace", ws, "optimize", out["result_revision"], "--profile", "mobile-prop", "--samples", "200")
    assert code == 0, out
    lod = out["result_revision"]
    assert run(capsys, "--workspace", ws, "export", lod, "--out", str(tmp_path / "b.zip"))[0] == 2  # not approved
    assert run(capsys, "--workspace", ws, "review", lod, "--approve")[0] == 0
    assert run(capsys, "--workspace", ws, "export", lod, "--out", str(tmp_path / "b.zip"))[0] == 0
    assert run(capsys, "--workspace", ws, "verify", str(tmp_path / "b.zip"))[0] == 0
    (tmp_path / "junk.zip").write_bytes(b"PK junk")
    assert run(capsys, "--workspace", ws, "verify", str(tmp_path / "junk.zip"))[0] == 3


def test_cli_quality_failure_exit_code(tmp_path, capsys):
    ws = str(tmp_path / "ws")
    prof = tmp_path / "tight.json"
    prof.write_text(json.dumps({"lod_budgets": {"lod0": 12, "lod1": 4, "lod2": 2},
                                "max_p95": {"lod0": .01, "lod1": .01, "lod2": .01}, "min_iou": {"lod0": .9, "lod1": .9, "lod2": .9}}))
    _, out = run(capsys, "--workspace", ws, "fixture", "uv_cube")
    code, out = run(capsys, "--workspace", ws, "optimize", out["revision_id"], "--profile", str(prof), "--samples", "100")
    assert code == 3


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(str(tmp_path / "ws"), token="tok"), base_url="http://127.0.0.1")


H = {"X-MeshMind-Token": "tok"}


def test_api_requires_token_and_same_origin(client):
    assert client.get("/v1/health").status_code == 200
    assert client.post("/v1/projects", json={"name": "x"}).status_code == 401
    r = client.post("/v1/projects", json={"name": "x"}, headers={**H, "Origin": "http://evil.example"})
    assert r.status_code == 400 and r.json()["code"] == "http.origin"
    assert client.get("/v1/health", headers={"Host": "evil.example"}).status_code == 400
    assert "tok" in client.get("/").text


def test_api_preview_serves_texture(client):
    p = client.post("/v1/projects", json={"name": "Props"}, headers=H).json()
    a = client.post("/v1/assets", json={"project_id": p["id"], "title": "Barrel", "fixture": "barrel"}, headers=H).json()
    prev = client.get(f"/v1/revisions/{a['active_revision']}/preview/mesh").json()
    assert prev["texture"]
    assert client.get(prev["texture"]).headers["content-type"] == "image/png"


def test_api_flow(client):
    p = client.post("/v1/projects", json={"name": "Props", "profile": "mobile-prop"}, headers=H).json()
    a = client.post("/v1/assets", json={"project_id": p["id"], "title": "Cube"}, headers=H).json()
    r = client.post(f"/v1/assets/{a['id']}/import?rights=owned", content=write_glb(fixtures.uv_cube()), headers=H)
    assert r.status_code == 201
    rid = r.json()["id"]
    prev = client.get(f"/v1/revisions/{rid}/preview/mesh").json()
    assert prev["triangles"] == 12 and prev["texture"] is None
    bad = client.post(f"/v1/assets/{a['id']}/import?rights=stolen", content=write_glb(fixtures.uv_cube()), headers=H)
    assert bad.status_code == 400 and "correlation_id" in bad.json()
    job = client.post("/v1/jobs", json={"asset_id": a["id"], "stage": "optimize",
                                        "params": {"parent_revision": rid, "profile": "mobile-prop", "samples": 100}}, headers=H).json()
    for _ in range(100):
        job = client.get(f"/v1/jobs/{job['id']}").json()
        if job["state"] in ("SUCCEEDED", "FAILED"):
            break
        time.sleep(0.2)
    assert job["state"] == "SUCCEEDED"
    lod = job["result_revision"]
    early = client.post("/v1/exports", json={"revision_id": lod}, headers=H)
    assert early.status_code >= 400 and early.json()["code"] == "export.not_approved"
    assert client.post("/v1/reviews", json={"revision_id": lod, "decision": "approve"}, headers=H).status_code == 201
    x = client.post("/v1/exports", json={"revision_id": lod}, headers=H).json()
    assert x["verification"]["ok"]
    assert client.get(f"/v1/exports/{x['export_id']}/bundle").content[:2] == b"PK"
