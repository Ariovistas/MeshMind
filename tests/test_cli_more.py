"""CLI commands added after the beta, driven the way a user would type them."""
import json

import pytest

from meshmind.cli import main


def run(capsys, *args):
    code = main(["--json", *args])
    out = capsys.readouterr().out
    try:
        return code, json.loads(out)
    except json.JSONDecodeError:
        return code, out


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    import io
    from contextlib import redirect_stdout
    d = tmp_path_factory.mktemp("cli")
    ws = str(d / "ws")

    def call(*args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--json", "--workspace", ws, *args])
        out = buf.getvalue()
        try:
            return code, json.loads(out)
        except json.JSONDecodeError:
            return code, out

    code, c = call("concept", "a wooden barrel", "--seeds", "1", "2", "--out", str(d / "sheet.png"))
    assert code == 0, c
    concept = c["result_revision"]
    code, s = call("select", concept, "1", "--size", "256")
    assert code == 0, s
    cond = s["revision_id"] if "revision_id" in s else s["id"]
    code, r = call("reconstruct", cond)
    assert code == 0, r
    rec = r["result_revision"]
    code, p = call("pipeline", "--revision", rec, "--style", "builtin:weathered", "--profile", "mobile-prop", "--samples", "200")
    assert code == 0, p
    lod = p["jobs"][-1]["result_revision"] if isinstance(p, dict) and "jobs" in p else p[-1]["result_revision"]
    return {"ws": ws, "dir": d, "call": call, "concept": concept, "cond": cond, "rec": rec, "lod": lod}


def test_concept_wrote_sheet(flow):
    assert (flow["dir"] / "sheet.png").read_bytes().startswith(b"\x89PNG")


def test_models_lists_blockers(flow):
    code, out = flow["call"]("models")
    assert code == 0
    ids = {m["id"]: m for m in out}
    assert ids["reference-procedural"]["ready"] and not ids["trellis2"]["ready"]


def test_blocked_reconstruct_exits_4(flow):
    code, out = flow["call"]("reconstruct", flow["cond"], "--model", "trellis2")
    assert code == 4


def test_checks_exit_codes(flow):
    code, out = flow["call"]("checks", flow["lod"])
    assert code == 0 and out["qualified"]
    code, _ = flow["call"]("checks", flow["rec"])
    assert code != 0


def test_materials_and_material_edit(flow):
    code, mats = flow["call"]("materials", flow["rec"])
    assert code == 0 and mats[0]["channels"]
    name = mats[0]["name"]
    code, out = flow["call"]("material-edit", flow["rec"], json.dumps({name: {"roughness_factor": 0.5}}))
    assert code == 0 and out["state"] == "SUCCEEDED"
    code, _ = flow["call"]("material-edit", flow["rec"], "{not json")
    assert code == 2


def test_styles_save_and_variant(flow, tmp_path):
    body = tmp_path / "s.json"
    body.write_text(json.dumps({"tint": [0.8, 0.7, 0.6], "description": "dusty"}))
    code, out = flow["call"]("styles", "--save", "dusty", "--file", str(body))
    assert code == 0 and out["version"] == 1
    code, out = flow["call"]("styles")
    assert "dusty" in {s["name"] for s in out}
    code, out = flow["call"]("variant", flow["rec"], "dusty")
    assert code == 0 and out["state"] == "SUCCEEDED"
    code, _ = flow["call"]("variant", flow["rec"], "no-such-style")
    assert code != 0


@pytest.mark.parametrize("cmd,extra", [("render", ["--mode", "normals", "--size", "64"]),
                                       ("turntable", ["--frames", "2", "--size", "64"]),
                                       ("uv-layout", ["--size", "64"])])
def test_view_commands_write_png(flow, tmp_path, cmd, extra):
    out = tmp_path / f"{cmd}.png"
    code, _ = flow["call"](cmd, flow["lod"], "--role", "lod1", "--out", str(out), *extra)
    assert code == 0 and out.read_bytes().startswith(b"\x89PNG")


def test_compare_command(flow, tmp_path):
    out = tmp_path / "c.png"
    code, _ = flow["call"]("compare", f"{flow['lod']}:lod0", f"{flow['lod']}:lod2", "--size", "64", "--out", str(out))
    assert code == 0 and out.exists()


def test_jobs_and_events(flow):
    code, js = flow["call"]("jobs", "--limit", "5")
    assert code == 0 and len(js) <= 5 and js
    code, ev = flow["call"]("events", "--cursor", "0")
    assert code == 0 and ev["events"]


def test_restore_revision(flow):
    code, out = flow["call"]("restore-revision", flow["rec"], "--reason", "try again")
    assert code == 0 and out["active_revision"] == flow["rec"]


def test_review_export_engine_check(flow, tmp_path):
    code, _ = flow["call"]("review", flow["lod"], "--approve", "--note", "good")
    assert code == 0
    code, x = flow["call"]("export", flow["lod"], "--out", str(tmp_path))
    assert code == 0
    bundle = next(tmp_path.glob("*.zip"))
    code, v = flow["call"]("verify", str(bundle))
    assert code == 0
    code, e = flow["call"]("engine-check", str(bundle))
    assert code == 0 and set(e) >= {"blender", "godot"}


def test_fsck_backup_verify_restore(flow, tmp_path):
    code, f = flow["call"]("fsck")
    assert code == 0 and f["ok"]
    code, b = flow["call"]("backup", str(tmp_path / "b.zip"))
    assert code == 0
    code, v = flow["call"]("verify-backup", str(tmp_path / "b.zip"))
    assert code == 0 and v["ok"]
    code, r = flow["call"]("restore", str(tmp_path / "b.zip"), str(tmp_path / "restored"))
    assert code == 0 and r["fsck"]["ok"]
    (tmp_path / "bad.zip").write_bytes(b"nope")
    code, _ = flow["call"]("verify-backup", str(tmp_path / "bad.zip"))
    assert code != 0


def test_gc_dry_run(flow):
    code, g = flow["call"]("gc")
    assert code == 0


def test_evaluate_command_writes_csv_and_charts(tmp_path, capsys):
    code, out = run(capsys, "evaluate", "--props", "crate", "--samples", "100", "--out", str(tmp_path / "ev"))
    assert code == 0
    names = {p.name for p in (tmp_path / "ev").iterdir()}
    assert any(n.endswith(".csv") for n in names) and any(n.endswith(".png") for n in names)
    assert any(n.endswith(".json") for n in names)


def test_reference_command(tmp_path, capsys):
    import io

    from PIL import Image
    img = tmp_path / "ref.png"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (100, 120, 90)).save(buf, "PNG")
    img.write_bytes(buf.getvalue())
    ws = str(tmp_path / "ws")
    code, out = run(capsys, "--workspace", ws, "reference", str(img), "--brief", "a mossy rock", "--size", "256")
    assert code == 0
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"GIF89a")
    code, _ = run(capsys, "--workspace", ws, "reference", str(bad), "--brief", "x")
    assert code == 2
