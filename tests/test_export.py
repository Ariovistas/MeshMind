import io
import json
import zipfile

import pytest

from meshmind import service
from meshmind.errors import MeshMindError
from meshmind.glb import write_glb


@pytest.fixture
def lod_revision(ws, tmp_path, small_crate):
    n = small_crate.face_count
    prof = tmp_path / "p.json"
    prof.write_text(json.dumps({"lod_budgets": {"lod0": n, "lod1": n // 2, "lod2": n // 3},
                                "max_p95": {"lod0": .01, "lod1": .02, "lod2": .03},
                                "min_iou": {"lod0": .9, "lod1": .85, "lod2": .8}}))
    pid = ws.create_project("P", "mobile-prop")
    aid = ws.create_asset(pid, "Small Crate")
    src = service.import_glb(ws, aid, write_glb(small_crate), rights="owned")
    job = service.submit_and_run(ws, aid, "optimize", {"parent_revision": src, "profile": str(prof), "samples": 300})
    assert job["state"] == "SUCCEEDED", job.get("error")
    return job["result_revision"]


def test_export_requires_approval(ws, lod_revision):
    with pytest.raises(MeshMindError) as e:
        service.export(ws, lod_revision)
    assert e.value.code == "export.not_approved"
    service.review(ws, lod_revision, "reject", note="seam looks off")
    with pytest.raises(MeshMindError):
        service.export(ws, lod_revision)


def test_review_bound_to_report_hash(ws, lod_revision):
    with pytest.raises(MeshMindError) as e:
        service.review(ws, lod_revision, "approve", report_hash="0" * 64)
    assert e.value.code == "review.stale_report"


def test_export_bundle_verifies_and_tampering_fails(ws, lod_revision):
    service.review(ws, lod_revision, "approve")
    res = service.export(ws, lod_revision)
    assert res["verification"]["ok"]
    bundle = ws.get_blob(res["bundle_sha256"])
    z = zipfile.ZipFile(io.BytesIO(bundle))
    names = set(z.namelist())
    assert {"manifest.json", "quality_report.json", "small_crate_lod0.glb", "small_crate_lod2.glb"} <= names
    manifest = json.loads(z.read("manifest.json"))
    assert manifest["ai_generated"] is False and manifest["engine_imports"]
    # same bytes every time
    assert service.export(ws, lod_revision)["bundle_sha256"] == res["bundle_sha256"]

    # swap a file's content: digest check must fail
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as out:
        for n in z.namelist():
            data = z.read(n)
            if n.endswith("lod2.glb"):
                data = z.read(n.replace("lod2", "lod1"))
            out.writestr(n, data)
    assert not service.verify_bundle(buf.getvalue())["ok"]
    # path traversal entry
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as out:
        out.writestr("../evil.glb", b"x")
    assert not service.verify_bundle(buf.getvalue())["ok"]
    assert not service.verify_bundle(b"not a zip")["ok"]
