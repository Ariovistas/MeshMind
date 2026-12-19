"""End-to-end service flows added after the beta: concept -> reconstruct, styles, materials, checks,
review overrides, dependent pipelines, pointer restore and the pull-mode worker protocol."""
import io
import json
import zipfile

import pytest

from meshmind import fixtures, jobs, service
from meshmind.errors import Conflict, InvalidInput, MeshMindError, WorkerUnavailable
from meshmind.generate import procedural
from meshmind.glb import write_glb
from meshmind.store import Workspace

S = 200  # samples per direction: enough for the gates, quick for tests


@pytest.fixture(scope="module")
def chest(tmp_path_factory):
    ws = Workspace.open(tmp_path_factory.mktemp("flows") / "ws")
    pid = ws.create_project("Props", "mobile-prop")
    aid = service.create_asset(ws, pid, "Treasure chest")
    c = service.submit_and_run(ws, aid, "concept", {"brief": "a treasure chest", "seeds": [1, 2, 3, 4],
                                                     "style": "builtin:weathered"})
    cond = service.select_concept(ws, c["result_revision"], 1)
    rec = service.submit_and_run(ws, aid, "reconstruct", {"parent_revision": cond})
    lod = service.submit_and_run(ws, aid, "optimize", {"parent_revision": rec["result_revision"], "profile": "mobile-prop",
                                                        "samples": S})
    return {"ws": ws, "pid": pid, "aid": aid, "concept": c, "cond": cond, "rec": rec, "lod": lod}


def test_concept_job_stores_four_images_and_a_sheet(chest):
    ws, c = chest["ws"], chest["concept"]
    assert c["state"] == "SUCCEEDED"
    rev = ws.get_revision(c["result_revision"])
    assert {f"concept_{i}" for i in range(4)} | {"concept_sheet"} <= set(rev["artifacts"])
    assert rev["meta"]["ai_generated"] is False
    for i in range(4):
        assert ws.artifact(rev["id"], f"concept_{i}").startswith(b"\x89PNG")


def test_select_makes_a_conditioning_revision_with_lineage(chest):
    ws = chest["ws"]
    rev = ws.get_revision(chest["cond"])
    assert rev["source_kind"] == "conditioning"
    assert rev["parent_ids"] == [chest["concept"]["result_revision"]]
    assert {"image", "source_image"} <= set(rev["artifacts"])


def test_select_rejects_bad_index_and_non_concepts(chest):
    ws = chest["ws"]
    with pytest.raises(MeshMindError):
        service.select_concept(ws, chest["concept"]["result_revision"], 7)
    with pytest.raises(MeshMindError):
        service.select_concept(ws, chest["cond"], 0)


def test_reconstruct_records_model_and_parent(chest):
    ws, rec = chest["ws"], chest["rec"]
    assert rec["state"] == "SUCCEEDED"
    rev = ws.get_revision(rec["result_revision"])
    assert rev["source_kind"] == "reconstruct" and rev["parent_ids"] == [chest["cond"]]
    assert rev["meta"]["ai_generated"] is False


def test_reconstruct_needs_a_conditioning_parent(chest):
    ws = chest["ws"]
    job = service.submit_and_run(ws, chest["aid"], "reconstruct", {"parent_revision": chest["rec"]["result_revision"]})
    assert job["state"] == "FAILED"


def test_blocked_model_is_refused_before_queuing(chest):
    ws = chest["ws"]
    before = len(jobs.list_jobs(ws, chest["aid"], limit=200))
    with pytest.raises(WorkerUnavailable) as e:
        service.submit_and_run(ws, chest["aid"], "reconstruct", {"parent_revision": chest["cond"], "model": "trellis2"})
    assert e.value.code == "admission.blocked"
    assert len(jobs.list_jobs(ws, chest["aid"], limit=200)) == before


@pytest.mark.parametrize("stage,params,code", [
    ("teleport", {}, "job.stage"),
    ("repair", {"executor": "cloud"}, "job.executor"),
    ("optimize", {"executor": "remote"}, "job.executor"),
])
def test_preflight_refusals(chest, stage, params, code):
    with pytest.raises(InvalidInput) as e:
        service.preflight(chest["ws"], stage, params)
    assert e.value.code == code


def test_preflight_unknown_style(chest):
    with pytest.raises(MeshMindError):
        service.preflight(chest["ws"], "style_variant", {"style": "no-such-style"})


def test_optimize_adds_checks_and_previews(chest):
    ws, lod = chest["ws"], chest["lod"]
    rev = ws.get_revision(lod["result_revision"])
    assert {"preview_lods", "preview_turntable"} <= set(rev["artifacts"])
    chk = service.checks_of(ws, rev["id"])
    assert chk["qualified"], chk["hard_blockers"]
    assert service.checks_of(ws, chest["rec"]["result_revision"]) is None


def test_style_variant_and_material_edit_chain(chest):
    ws, aid = chest["ws"], chest["aid"]
    base = chest["rec"]["result_revision"]
    v = service.submit_and_run(ws, aid, "style_variant", {"parent_revision": base, "style": "builtin:arcane-blue"})
    assert v["state"] == "SUCCEEDED"
    vrev = ws.get_revision(v["result_revision"])
    assert vrev["parent_ids"] == [base]
    name = json.loads(ws.artifact(v["result_revision"], "report"))["materials"][0]["name"]
    m = service.submit_and_run(ws, aid, "material_edit", {"parent_revision": v["result_revision"],
                                                          "edits": {name: {"metallic_factor": 0.3}}})
    assert m["state"] == "SUCCEEDED"
    bad = service.submit_and_run(ws, aid, "material_edit", {"parent_revision": v["result_revision"], "edits": {}})
    assert bad["state"] == "FAILED"


def test_review_and_export_carry_previews_and_qualification(chest):
    ws, rid = chest["ws"], chest["lod"]["result_revision"]
    service.review(ws, rid, "approve", note="looks right")
    res = service.export(ws, rid)
    assert res["verification"]["ok"]
    z = zipfile.ZipFile(io.BytesIO(ws.get_blob(res["bundle_sha256"])))
    names = z.namelist()
    assert any(n.endswith("_preview_lods.png") for n in names)
    manifest = json.loads(z.read("manifest.json"))
    assert manifest["qualification"] == "qualified"


def test_verifier_catches_a_tampered_preview(chest):
    ws, rid = chest["ws"], chest["lod"]["result_revision"]
    res = service.export(ws, rid)
    src = zipfile.ZipFile(io.BytesIO(ws.get_blob(res["bundle_sha256"])))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in src.namelist():
            data = src.read(n)
            if n.endswith("_preview_lods.png"):
                data = data[:-10] + b"0123456789"
            z.writestr(n, data)
    assert not service.verify_bundle(out.getvalue())["ok"]


def test_verifier_catches_forged_qualification(chest):
    ws, rid = chest["ws"], chest["lod"]["result_revision"]
    res = service.export(ws, rid)
    src = zipfile.ZipFile(io.BytesIO(ws.get_blob(res["bundle_sha256"])))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in src.namelist():
            data = src.read(n)
            if n == "manifest.json":
                m = json.loads(data)
                m["qualification"] = "override"
                data = json.dumps(m).encode()
            z.writestr(n, data)
    assert not service.verify_bundle(out.getvalue())["ok"]


@pytest.fixture(scope="module")
def shells(tmp_path_factory):
    ws = Workspace.open(tmp_path_factory.mktemp("shells") / "ws")
    pid = ws.create_project("Props", "mobile-prop")
    aid = service.create_asset(ws, pid, "shells")
    r = service.add_fixture(ws, aid, "intersecting_shells")
    o = service.submit_and_run(ws, aid, "optimize", {"parent_revision": r, "profile": "mobile-prop", "samples": S})
    return ws, aid, o["result_revision"]


def test_unqualified_needs_override_with_reason(shells):
    ws, aid, rid = shells
    assert not service.checks_of(ws, rid)["qualified"]
    with pytest.raises(Conflict) as e:
        service.review(ws, rid, "approve")
    assert e.value.code == "review.unqualified"
    with pytest.raises(InvalidInput) as e:
        service.review(ws, rid, "approve", override=True, note="ok")
    assert e.value.code == "review.override_reason"


def test_override_export_is_labelled(shells):
    ws, aid, rid = shells
    service.review(ws, rid, "approve", override=True, note="Hidden overlap inside a kitbash prop.")
    res = service.export(ws, rid)
    m = json.loads(zipfile.ZipFile(io.BytesIO(ws.get_blob(res["bundle_sha256"]))).read("manifest.json"))
    assert m["qualification"] == "override" and res["verification"]["ok"]


def test_reject_after_override_blocks_export(shells):
    ws, aid, rid = shells
    service.review(ws, rid, "reject", note="changed my mind")
    with pytest.raises(Conflict):
        service.export(ws, rid)


def test_rejecting_unqualified_needs_no_override(shells):
    ws, aid, rid = shells
    service.review(ws, rid, "reject")


# ---------------------------------------------------------------- pipelines and dependencies

def test_pipeline_chains_parent_results(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "flipped")
    service.add_fixture(ws, aid, "flipped")
    out = service.pipeline(ws, aid, [{"stage": "repair"}, {"stage": "optimize", "params": {"profile": "mobile-prop", "samples": S}}])
    assert [j["state"] for j in out] == ["SUCCEEDED", "SUCCEEDED"]
    lod = ws.get_revision(out[1]["result_revision"])
    assert lod["parent_ids"] == [out[0]["result_revision"]]
    assert out[1]["depends_on"] == out[0]["id"]


def test_pipeline_cancels_children_when_parent_fails(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "sheet")
    service.add_fixture(ws, aid, "open_sheet")
    out = service.pipeline(ws, aid, [{"stage": "optimize", "params": {"profile": "mobile-prop", "samples": S}},
                                     {"stage": "style_variant", "params": {"style": "builtin:neutral"}}])
    assert out[0]["state"] == "FAILED" and out[1]["state"] == "CANCELLED"


@pytest.mark.parametrize("stages", [[], [{"stage": "repair"}] * 9, [{"stage": "nope"}]])
def test_pipeline_rejects_bad_shapes(ws, stages):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "a")
    service.add_fixture(ws, aid, "crate")
    with pytest.raises(InvalidInput):
        service.pipeline(ws, aid, stages)


def test_pipeline_needs_an_input_revision(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "empty")
    with pytest.raises(InvalidInput) as e:
        service.pipeline(ws, aid, [{"stage": "repair"}])
    assert e.value.code == "pipeline.no_input"


def test_child_waits_for_parent(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "a")
    rid = service.add_fixture(ws, aid, "crate")
    parent = jobs.create_job(ws, aid, "repair", {"parent_revision": rid})
    child = jobs.create_job(ws, aid, "optimize", {"profile": "mobile-prop", "samples": S}, depends_on=parent["id"])
    with pytest.raises(Conflict) as e:
        jobs.claim(ws, child["id"])
    assert e.value.code == "job.waiting_parent"


# ---------------------------------------------------------------- pointer restore and asset management

def test_restore_moves_pointer_only_and_is_audited(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "a")
    r1 = service.add_fixture(ws, aid, "flipped")
    r2 = service.submit_and_run(ws, aid, "repair", {"parent_revision": r1})["result_revision"]
    a = ws.get_asset(aid)
    assert a["active_revision"] == r2
    a2 = ws.set_active(aid, r1, a["version"], "undo repair")
    assert a2["active_revision"] == r1 and a2["version"] == a["version"] + 1
    with pytest.raises(Conflict):
        ws.set_active(aid, r2, a["version"], "stale writer")
    hist = ws.pointer_history(aid)
    assert hist[-1]["reason"] == "undo repair" and hist[-1]["to_revision"] == r1
    assert {n["id"] for n in ws.revision_graph(aid)["nodes"]} == {r1, r2}


def test_restore_refuses_revision_of_another_asset(ws):
    pid = ws.create_project("p", "mobile-prop")
    a1, a2 = service.create_asset(ws, pid, "a"), service.create_asset(ws, pid, "b")
    service.add_fixture(ws, a1, "crate")
    r2 = service.add_fixture(ws, a2, "barrel")
    with pytest.raises(MeshMindError):
        ws.set_active(a1, r2, ws.get_asset(a1)["version"])


def test_rename_and_archive(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "old")
    assert ws.rename_asset(aid, "  new name ")["title"] == "new name"
    with pytest.raises(InvalidInput):
        ws.rename_asset(aid, "   ")
    ws.archive_asset(aid, True)
    assert aid not in {a["id"] for a in ws.list_assets(pid)}
    assert aid in {a["id"] for a in ws.list_assets(pid, include_archived=True)}
    ws.archive_project(pid, True)
    assert pid not in {p["id"] for p in ws.list_projects()}
    assert ws.rename_project(pid, "renamed")["name"] == "renamed"


# ---------------------------------------------------------------- pull-mode worker protocol

def _queue_remote(ws, brief="a jagged rock"):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "remote")
    job = service.submit_and_run(ws, aid, "generate", {"brief": brief, "seed": 2, "executor": "remote"})
    return aid, job


def test_remote_job_waits_for_a_worker(ws):
    aid, job = _queue_remote(ws)
    assert job["state"] == "QUEUED"


def test_claim_complete_and_fencing(ws):
    aid, job = _queue_remote(ws)
    claim = service.claim_remote(ws)
    assert claim["job_id"] == job["id"] and claim["inputs"]["brief"] == "a jagged rock"
    assert service.claim_remote(ws) is None
    mesh, _ = procedural("a jagged rock", seed=2)
    done = service.complete_remote(ws, claim["job_id"], claim["lease_token"], write_glb(mesh), model="example-worker",
                                   model_revision="test-0", ai_generated=True)
    assert done["state"] == "SUCCEEDED"
    rev = ws.get_revision(done["result_revision"])
    assert rev["meta"]["ai_generated"] is True and "source" in rev["artifacts"]
    with pytest.raises(MeshMindError):
        service.complete_remote(ws, claim["job_id"], claim["lease_token"], write_glb(mesh), model="x",
                                model_revision="y", ai_generated=False)


def test_remote_garbage_glb_fails_the_job(ws):
    aid, job = _queue_remote(ws)
    claim = service.claim_remote(ws)
    out = service.complete_remote(ws, claim["job_id"], claim["lease_token"], b"glTF not really", model="m",
                                  model_revision="r", ai_generated=False)
    assert out["state"] in ("FAILED", "QUEUED")
    assert "error" in out


def test_remote_fail_is_recorded(ws):
    aid, job = _queue_remote(ws)
    claim = service.claim_remote(ws)
    out = service.fail_remote(ws, claim["job_id"], claim["lease_token"], "CUDA OOM!", "out of memory", retryable=False)
    assert out["state"] == "FAILED"
    assert out["error_code"].startswith("worker.cuda_oom")


def test_remote_reconstruct_checks_model_identity(chest):
    ws = chest["ws"]
    import json as _j
    (ws.root / "models").mkdir(exist_ok=True)
    (ws.root / "models" / "pull-test.json").write_text(_j.dumps({
        "id": "pull-test", "stage": "image_to_3d", "model": "example-pull-model", "model_revision": "test-1",
        "ai_generated": True, "requires_gpu": False, "min_vram_mb": 0, "license_status": "test-only", "weights": []}))
    job = service.submit_and_run(ws, chest["aid"], "reconstruct", {"parent_revision": chest["cond"], "model": "pull-test",
                                                                    "executor": "remote"})
    assert job["state"] == "QUEUED"
    claim = service.claim_remote(ws, stages=("reconstruct",))
    assert claim["inputs"]["image_png_b64"]
    mesh, _ = procedural("a treasure chest", seed=0)
    out = service.complete_remote(ws, claim["job_id"], claim["lease_token"], write_glb(mesh), model="some-other-model",
                                  model_revision="x", ai_generated=True)
    assert out["state"] != "SUCCEEDED" and out["error"]["code"] == "worker.model_mismatch"


def test_reference_image_import(ws):
    from PIL import Image
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "pedestal")
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (120, 110, 100)).save(buf, "JPEG")
    rid = service.import_reference_image(ws, aid, buf.getvalue(), brief="a stone pedestal", rights="owned", size=256)
    rev = ws.get_revision(rid)
    assert rev["source_kind"] == "conditioning" and rev["meta"]["rights"] == "owned"
    rec = service.submit_and_run(ws, aid, "reconstruct", {"parent_revision": rid})
    assert rec["state"] == "SUCCEEDED"
    with pytest.raises(InvalidInput):
        service.import_reference_image(ws, aid, b"GIF89a", brief="x")


def test_views_render_from_revisions(chest):
    ws, rid = chest["ws"], chest["lod"]["result_revision"]
    for png in (service.render_revision(ws, rid, role="lod1", mode="normals", size=64),
                service.turntable_png(ws, rid, "lod0", frames=2, size=64),
                service.uv_layout_png(ws, rid, "lod0", size=64),
                service.compare(ws, [(rid, "lod0"), (rid, "lod2")], size=64)):
        assert png.startswith(b"\x89PNG")
    with pytest.raises(InvalidInput):
        service.compare(ws, [(rid, "lod0")])


def test_unknown_fixture_is_refused(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "a")
    with pytest.raises(InvalidInput):
        service.add_fixture(ws, aid, "dragon")


def test_doctor_lists_models_and_gpus():
    d = service.doctor()
    assert "model_profiles" in d and "gpu_devices" in d


def test_corpus_fixtures_are_clean_props():
    from meshmind.diagnostics import inspect
    for name, build in fixtures.CORPUS_FLAT.items():
        rep = inspect(build(), intersections=False)
        assert rep["topology"]["classification"] == "CLOSED_MANIFOLD", name
        assert rep["topology"]["consistent_winding"], name
