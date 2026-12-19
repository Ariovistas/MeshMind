"""HTTP API added after the beta: management, views, registry, styles, pipelines, events and the worker protocol."""
import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from meshmind.api import create_app
from meshmind.generate import procedural
from meshmind.glb import write_glb

H = {"X-MeshMind-Token": "tok"}
W = {"X-MeshMind-Worker-Token": "worker-test-token"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app = create_app(str(tmp_path_factory.mktemp("api") / "ws"), token="tok", worker_token="worker-test-token")
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c


def wait(client, jid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/v1/jobs/{jid}").json()
        if j["state"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            return j
        time.sleep(0.2)
    raise AssertionError("job did not finish")


@pytest.fixture(scope="module")
def built(client):
    p = client.post("/v1/projects", json={"name": "Props", "profile": "mobile-prop"}, headers=H).json()
    a = client.post("/v1/assets", json={"project_id": p["id"], "title": "Chest"}, headers=H).json()
    j = client.post("/v1/jobs", json={"asset_id": a["id"], "stage": "concept", "params": {"brief": "a chest", "seeds": [1, 2]}},
                    headers=H).json()
    concept = wait(client, j["id"])["result_revision"]
    cond = client.post(f"/v1/revisions/{concept}/select", json={"index": 0, "size": 256}, headers=H).json()["id"]
    j = client.post("/v1/jobs", json={"asset_id": a["id"], "stage": "reconstruct", "params": {"parent_revision": cond}}, headers=H).json()
    rec = wait(client, j["id"])["result_revision"]
    j = client.post("/v1/jobs", json={"asset_id": a["id"], "stage": "optimize",
                                      "params": {"parent_revision": rec, "profile": "mobile-prop", "samples": 200}}, headers=H).json()
    lod = wait(client, j["id"])["result_revision"]
    return {"project": p["id"], "asset": a["id"], "concept": concept, "cond": cond, "rec": rec, "lod": lod}


def test_index_serves_studio_with_token_and_csp(client):
    r = client.get("/")
    assert r.status_code == 200 and 'content="tok"' in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    for name in ("app.js", "api.js", "viewer.js", "panels.js", "style.css"):
        s = client.get(f"/static/{name}")
        assert s.status_code == 200 and s.headers.get("cache-control") == "no-cache", name
    assert client.get("/static/../meshmind.sqlite3").status_code == 404
    assert client.get("/static/secret.txt").status_code == 404


def test_writes_need_the_session_token(client):
    assert client.post("/v1/projects", json={"name": "x"}).status_code == 401
    assert client.post("/v1/projects", json={"name": "x"}, headers={"X-MeshMind-Token": "nope"}).status_code == 401


def test_concept_images_and_sheet(client, built):
    for role in ("concept_0", "concept_1", "concept_sheet"):
        r = client.get(f"/v1/revisions/{built['concept']}/image/{role}")
        assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
    assert client.get(f"/v1/revisions/{built['concept']}/image/mesh").status_code == 404


def test_select_bounds_index(client, built):
    r = client.post(f"/v1/revisions/{built['concept']}/select", json={"index": 9}, headers=H)
    assert r.status_code == 422


def test_render_turntable_uv_and_compare(client, built):
    lod = built["lod"]
    for url in (f"/v1/revisions/{lod}/render?role=lod1&mode=normals&size=64",
                f"/v1/revisions/{lod}/turntable?role=lod0&frames=2&size=64",
                f"/v1/revisions/{lod}/uv-layout?role=lod0&size=64",
                f"/v1/compare?refs={lod}:lod0,{lod}:lod2&size=64",
                f"/v1/revisions/{lod}/image/preview_lods"):
        r = client.get(url)
        assert r.status_code == 200 and r.headers["content-type"] == "image/png", url
    assert client.get(f"/v1/revisions/{lod}/render?size=5000").status_code == 400
    assert client.get(f"/v1/revisions/{lod}/turntable?frames=99").status_code == 400
    assert client.get(f"/v1/compare?refs={lod}:bogus,{lod}:lod0").status_code == 400
    assert client.get(f"/v1/revisions/{lod}/render?role=evil").status_code == 404


def test_checks_and_materials(client, built):
    c = client.get(f"/v1/revisions/{built['lod']}/checks").json()
    assert c["qualified"] and c["summary"]["pass"] >= 10
    assert client.get(f"/v1/revisions/{built['rec']}/checks").status_code == 404
    mats = client.get(f"/v1/revisions/{built['rec']}/materials").json()
    assert mats and mats[0]["channels"]["normal"]["source"] == "none"


def test_models_and_styles(client):
    models = {m["id"]: m for m in client.get("/v1/models").json()}
    assert models["reference-procedural"]["ready"] and not models["trellis2"]["ready"]
    assert models["trellis2"]["blockers"]
    r = client.post("/v1/styles", json={"name": "mossy", "body": {"tint": [0.6, 0.8, 0.6]}}, headers=H)
    assert r.status_code == 201 and r.json()["version"] == 1
    assert client.post("/v1/styles", json={"name": "Bad Name", "body": {}}, headers=H).status_code == 400
    assert "mossy" in {s["name"] for s in client.get("/v1/styles").json()}


def test_blocked_model_refused_with_exit_class(client, built):
    r = client.post("/v1/jobs", json={"asset_id": built["asset"], "stage": "reconstruct",
                                      "params": {"parent_revision": built["cond"], "model": "trellis2"}}, headers=H)
    assert r.status_code == 503 and r.json()["code"] == "admission.blocked"


def test_unknown_stage_is_400(client, built):
    r = client.post("/v1/jobs", json={"asset_id": built["asset"], "stage": "teleport", "params": {}}, headers=H)
    assert r.status_code == 400


def test_graph_restore_rename_archive(client, built):
    g = client.get(f"/v1/assets/{built['asset']}/graph").json()
    ids = {n["id"] for n in g["nodes"]}
    assert {built["concept"], built["cond"], built["rec"], built["lod"]} <= ids
    assert {"from": built["cond"], "to": built["rec"]} in g["edges"]
    v = g["asset"]["version"]
    r = client.post(f"/v1/assets/{built['asset']}/restore", json={"revision_id": built["rec"], "expected_version": v,
                                                                 "reason": "test"}, headers=H)
    assert r.status_code == 200 and r.json()["active_revision"] == built["rec"]
    stale = client.post(f"/v1/assets/{built['asset']}/restore", json={"revision_id": built["lod"], "expected_version": v}, headers=H)
    assert stale.status_code == 409
    assert client.post(f"/v1/assets/{built['asset']}/rename", json={"name": "Big chest"}, headers=H).json()["title"] == "Big chest"
    assert client.post(f"/v1/projects/{built['project']}/rename", json={"name": "Dungeon"}, headers=H).json()["name"] == "Dungeon"


def test_reference_upload(client, built):
    buf = io.BytesIO()
    Image.new("RGB", (120, 80), (90, 90, 90)).save(buf, "PNG")
    r = client.post(f"/v1/assets/{built['asset']}/reference?brief=a+stone+pillar&size=256", content=buf.getvalue(), headers=H)
    assert r.status_code == 201 and r.json()["source_kind"] == "conditioning"
    bad = client.post(f"/v1/assets/{built['asset']}/reference?brief=x", content=b"<svg/>", headers=H)
    assert bad.status_code == 400


def test_review_override_and_export(client, built):
    r = client.post("/v1/reviews", json={"revision_id": built["lod"], "decision": "approve"}, headers=H)
    assert r.status_code == 201
    x = client.post("/v1/exports", json={"revision_id": built["lod"]}, headers=H).json()
    assert x["verification"]["ok"]
    assert any(e["id"] == x["export_id"] for e in client.get("/v1/exports").json())
    b = client.get(f"/v1/exports/{x['export_id']}/bundle")
    assert b.headers["content-type"] == "application/zip"


def test_pipeline_endpoint_runs_dependent_jobs(client, built):
    p = client.post("/v1/projects", json={"name": "P2", "profile": "mobile-prop"}, headers=H).json()
    a = client.post("/v1/assets", json={"project_id": p["id"], "title": "Flipped", "fixture": "flipped"}, headers=H).json()
    r = client.post("/v1/pipelines", json={"asset_id": a["id"], "stages": [
        {"stage": "repair"}, {"stage": "optimize", "params": {"profile": "mobile-prop", "samples": 200}}]}, headers=H)
    assert r.status_code == 202
    t0 = time.time()
    while time.time() - t0 < 60:
        js = client.get(f"/v1/jobs?asset_id={a['id']}").json()
        if len(js) == 2 and all(j["state"] in ("SUCCEEDED", "FAILED", "CANCELLED") for j in js):
            break
        time.sleep(0.3)
    assert sorted(j["state"] for j in js) == ["SUCCEEDED", "SUCCEEDED"]
    bad = client.post("/v1/pipelines", json={"asset_id": a["id"], "stages": [{"stage": "nope"}]}, headers=H)
    assert bad.status_code == 400


def test_events_poll_and_sse(client, built):
    b = client.get("/v1/events/poll?cursor=0").json()
    assert not b["resync"] and b["events"] and b["cursor"] >= b["events"][-1]["id"]
    states = {e["state"] for e in b["events"]}
    assert "SUCCEEDED" in states
    with client.stream("GET", "/v1/events?cursor=0&once=true") as r:
        body = "".join(r.iter_text())
    assert "event: job" in body and "id: " in body and "retry: 2000" in body


def test_ops_endpoints(client):
    assert client.get("/v1/ops/fsck").json()["ok"]
    gc = client.get("/v1/ops/gc").json()
    assert gc["dry_run"] is True
    assert "model_profiles" in client.get("/v1/ops/doctor").json()


# ---------------------------------------------------------------- pull-mode worker over HTTP

def test_worker_endpoints_need_worker_token(client):
    assert client.post("/v1/worker/claim", json={}).status_code == 401
    assert client.post("/v1/worker/claim", json={}, headers=H).status_code == 401
    assert client.post("/v1/worker/claim", json={}, headers={"X-MeshMind-Worker-Token": "wrong"}).status_code == 401


def test_worker_disabled_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("MESHMIND_WORKER_TOKEN", raising=False)
    with TestClient(create_app(str(tmp_path / "ws"), token="tok"), base_url="http://127.0.0.1") as c:
        assert c.post("/v1/worker/claim", json={}, headers={"X-MeshMind-Worker-Token": ""}).status_code == 401


def test_worker_claim_heartbeat_complete(client, built):
    r = client.post("/v1/jobs", json={"asset_id": built["asset"], "stage": "generate",
                                      "params": {"brief": "a jagged rock", "seed": 1, "executor": "remote"}}, headers=H)
    jid = r.json()["id"]
    assert r.json()["state"] == "QUEUED"
    claim = client.post("/v1/worker/claim", json={}, headers=W)
    assert claim.status_code == 200
    c = claim.json()
    assert c["job_id"] == jid and c["lease_token"]
    assert client.post("/v1/worker/claim", json={}, headers=W).status_code == 204
    hb = client.post(f"/v1/worker/jobs/{jid}/heartbeat", json={"lease_token": c["lease_token"]}, headers=W)
    assert hb.status_code == 200
    mesh, _ = procedural("a jagged rock", seed=1)
    done = client.post(f"/v1/worker/jobs/{jid}/complete", content=write_glb(mesh),
                       headers={**W, "X-Lease-Token": c["lease_token"], "X-MeshMind-Model": "example-worker",
                                "X-MeshMind-Model-Revision": "test-0", "X-MeshMind-AI-Generated": "false"})
    assert done.status_code == 200 and done.json()["state"] == "SUCCEEDED"
    replay = client.post(f"/v1/worker/jobs/{jid}/complete", content=write_glb(mesh),
                         headers={**W, "X-Lease-Token": c["lease_token"]})
    assert replay.status_code == 409


def test_worker_fail(client, built):
    jid = client.post("/v1/jobs", json={"asset_id": built["asset"], "stage": "generate",
                                        "params": {"brief": "a rock", "executor": "remote"}}, headers=H).json()["id"]
    c = client.post("/v1/worker/claim", json={}, headers=W).json()
    r = client.post(f"/v1/worker/jobs/{jid}/fail",
                    json={"lease_token": c["lease_token"], "code": "oom", "message": "out of memory"}, headers=W)
    assert r.status_code == 200 and r.json()["state"] == "FAILED"


def test_job_list_and_cancel(client, built):
    jid = client.post("/v1/jobs", json={"asset_id": built["asset"], "stage": "generate",
                                        "params": {"brief": "a rock", "executor": "remote"}}, headers=H).json()["id"]
    assert client.post(f"/v1/jobs/{jid}/cancel", headers=H).json()["state"] == "CANCELLED"
    js = client.get(f"/v1/jobs?asset_id={built['asset']}&limit=500").json()
    assert any(j["id"] == jid for j in js)
