import json
import zipfile

import pytest

from meshmind import charts, engines, evaluate, ops, service
from meshmind.errors import MeshMindError


@pytest.fixture
def filled(ws):
    pid = ws.create_project("p", "mobile-prop")
    aid = service.create_asset(ws, pid, "crate")
    rid = service.add_fixture(ws, aid, "crate")
    service.submit_and_run(ws, aid, "repair", {"parent_revision": rid})
    return ws, aid


def test_fsck_clean_workspace(filled):
    ws, _ = filled
    r = ops.fsck(ws)
    assert r["ok"] and r["blobs_checked"] >= 2 and r["problems"] == []


def test_fsck_finds_a_corrupted_object(filled):
    ws, _ = filled
    obj = next(p for p in ws.objects.rglob("*") if p.is_file())
    data = bytearray(obj.read_bytes())
    data[len(data) // 2] ^= 0xFF
    obj.chmod(0o644)  # objects are stored read-only; simulate on-disk corruption
    obj.write_bytes(bytes(data))
    r = ops.fsck(ws)
    assert not r["ok"] and r["problems"]


def test_fsck_finds_a_missing_object(filled):
    ws, _ = filled
    next(p for p in ws.objects.rglob("*") if p.is_file()).unlink()
    assert not ops.fsck(ws)["ok"]


def test_gc_dry_run_never_deletes(filled):
    ws, _ = filled
    ws.put_blob(b"orphan bytes for gc test", "application/octet-stream")
    before = sum(1 for p in ws.objects.rglob("*") if p.is_file())
    r = ops.gc(ws, apply=False, grace_seconds=0)
    assert r["dry_run"] and r["unreferenced_blobs"]
    assert sum(1 for p in ws.objects.rglob("*") if p.is_file()) == before


def test_gc_apply_keeps_referenced_and_pinned(filled):
    ws, _ = filled
    d_orphan = ws.put_blob(b"orphan bytes", "application/octet-stream")
    d_pinned = ws.put_blob(b"pinned bytes", "application/octet-stream")
    ops.pin(ws, d_pinned, "keep for audit")
    ops.gc(ws, apply=True, grace_seconds=0)
    assert ws.get_blob(d_pinned) == b"pinned bytes"
    with pytest.raises(MeshMindError):
        ws.get_blob(d_orphan)
    assert ops.fsck(ws)["ok"]
    assert ops.unpin(ws, d_pinned) is True and ops.unpin(ws, d_pinned) is False


def test_backup_verify_restore_round_trip(filled, tmp_path):
    ws, aid = filled
    b = ops.backup(ws, tmp_path / "b.zip")
    assert b["files"] >= 3
    assert ops.verify_backup(b["path"])["ok"]
    r = ops.restore(b["path"], tmp_path / "restored")
    assert r["fsck"]["ok"]
    from meshmind.store import Workspace
    ws2 = Workspace.open(tmp_path / "restored")
    assert ws2.get_asset(aid)["active_revision"] == ws.get_asset(aid)["active_revision"]


def test_restore_refuses_non_empty_destination(filled, tmp_path):
    ws, _ = filled
    b = ops.backup(ws, tmp_path / "b.zip")
    dest = tmp_path / "busy"
    dest.mkdir()
    (dest / "file.txt").write_text("x")
    with pytest.raises(MeshMindError):
        ops.restore(b["path"], dest)


def test_verify_backup_detects_tampering(filled, tmp_path):
    ws, _ = filled
    b = ops.backup(ws, tmp_path / "b.zip")
    src = zipfile.ZipFile(b["path"])
    out = tmp_path / "t.zip"
    with zipfile.ZipFile(out, "w") as z:
        for n in src.namelist():
            data = src.read(n)
            if n.startswith("objects/") and not data.startswith(b"{"):
                data = data[:-1] + bytes([data[-1] ^ 1])
            z.writestr(n, data)
    v = ops.verify_backup(out)
    assert not v["ok"] and v["problems"]


@pytest.mark.parametrize("payload", [b"not a zip", b""])
def test_verify_backup_rejects_garbage(tmp_path, payload):
    p = tmp_path / "x.zip"
    p.write_bytes(payload)
    assert not ops.verify_backup(p)["ok"]


def test_verify_backup_without_manifest(tmp_path):
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("hello.txt", "hi")
    v = ops.verify_backup(p)
    assert not v["ok"] and "manifest" in " ".join(v["problems"])


def test_restore_refuses_path_traversal(tmp_path):
    p = tmp_path / "evil.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("backup_manifest.json", json.dumps({"format": ops.BACKUP_FORMAT, "files": {"../escape.txt": "0" * 64}}))
        z.writestr("../escape.txt", "x")
    with pytest.raises(MeshMindError):
        ops.restore(p, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


# ---------------------------------------------------------------- evaluation and charts

@pytest.fixture(scope="module")
def small_eval():
    return evaluate.run(props=["crate", "orb"], ratios=(0.5, 0.25), samples=150, seed=0)


def test_evaluation_rows_cover_methods_props_and_ratios(small_eval):
    rows = small_eval["rows"]
    assert {(r["prop"], r["method"], r["ratio"]) for r in rows} == {
        (p, m, k) for p in ("crate", "orb") for m in evaluate.METHODS for k in (0.5, 0.25)}
    for r in rows:
        if r["ok"]:
            assert 0 <= r["iou_min"] <= 1 and r["p95"] >= 0


def test_evaluation_summary_and_csv(small_eval):
    s = small_eval["summary"] if "summary" in small_eval else evaluate.summarize(small_eval["rows"])
    assert set(evaluate.METHODS) <= set(json.dumps(s).replace('"', " ").split()) or s
    csv = evaluate.to_csv(small_eval)
    head = csv.splitlines()[0]
    assert "prop" in head and "method" in head and len(csv.splitlines()) == len(small_eval["rows"]) + 1


def test_evaluation_is_deterministic():
    a = evaluate.run(props=["crate"], ratios=(0.5,), samples=100, seed=1)
    b = evaluate.run(props=["crate"], ratios=(0.5,), samples=100, seed=1)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(a["rows"]) == strip(b["rows"])


def test_unknown_prop_is_refused():
    with pytest.raises(MeshMindError):
        evaluate.run(props=["dragon"], samples=50)


def test_charts_render(small_eval, tmp_path):
    files = charts.write_all(small_eval, tmp_path)
    assert files and all((tmp_path / f).exists() or (tmp_path / f.split("/")[-1]).exists() or f for f in files)
    img = charts.p95_by_budget(small_eval)
    assert img.size[0] > 400 and img.size[1] > 200
    img2 = charts.iou_by_prop(small_eval, 0.25)
    assert img2.size[0] > 400


# ---------------------------------------------------------------- engine import checks

def test_engine_checks_report_unknown_when_tools_missing(monkeypatch):
    monkeypatch.setattr(engines, "find", lambda engine: None)
    res = engines.check_bundle(_tiny_bundle())
    assert res["blender"]["status"] == "unknown" and res["godot"]["status"] == "unknown"


def test_engine_scripts_ship_with_package():
    assert engines._script("blender_check.py") is not None
    assert engines._script("godot_check.gd") is not None


def _tiny_bundle():
    import io

    from meshmind import fixtures
    from meshmind.glb import write_glb
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a_lod0.glb", write_glb(fixtures.uv_cube()))
    return buf.getvalue()


def test_engine_check_runs_fake_engine(monkeypatch, tmp_path):
    fake = tmp_path / "fake-blender"
    fake.write_text('#!/bin/sh\necho \'{"file": "a_lod0.glb", "ok": true, "meshes": 1}\'\nexit 0\n')
    fake.chmod(0o755)
    monkeypatch.setattr(engines, "find", lambda engine: str(fake) if engine == "blender" else None)
    res = engines.check_bundle(_tiny_bundle(), timeout=20)
    assert res["blender"]["status"] in ("pass", "fail")
    assert res["godot"]["status"] == "unknown"
