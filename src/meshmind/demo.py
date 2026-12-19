"""`meshmind demo`: the plan's first vertical slice, end to end, on original fixtures only."""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import fixtures, jobs, reference_worker, service
from .diagnostics import public, topology
from .errors import EXIT_OK, EXIT_QUALITY, MeshMindError
from .glb import write_glb
from .repair import repair
from .store import Workspace


def _h(title: str) -> None:
    print(f"\n== {title}")


def run_demo(workspace: str, out: str, samples: int = 2000) -> int:
    t0 = time.time()
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ws = Workspace.open(workspace)
    pid = ws.create_project("Demo", "mobile-prop")

    _h("1. Fixture: textured asymmetric crate (locally authored, not AI)")
    aid = service.create_asset(ws, pid, "Asymmetric Crate")
    r_src = service.add_fixture(ws, aid, "crate")
    rep = json.loads(ws.artifact(r_src, "report"))
    t = rep["topology"]
    print(f"  revision {r_src}: {rep['triangles']} triangles, {rep['size_m']} m, {t['classification']}, "
          f"winding {'consistent' if t['consistent_winding'] else 'INCONSISTENT'}")
    print(f"  {t['render_vertices']} render vertices weld to {t['welded_vertices']}; {t['seam_edges']} UV-seam edges "
          f"are seams, not holes (boundary edges: {t['boundary_edges']})")
    print(f"  UV atlas coverage {rep['uv']['atlas_coverage']:.1%}, overlap {rep['uv']['overlap_fraction_of_covered']:.2%}; "
          f"materials: {', '.join(m['name'] for m in rep['materials'])}")

    _h("2. Diagnostics and conservative repair on defect fixtures")
    for name in ("double_face", "zero_area", "flipped", "fin", "open_sheet"):
        m = fixtures.DEFECT_FIXTURES[name]()
        before = public(topology(m))
        fixed, audit = repair(m)
        after = audit["after"]
        print(f"  {name:<11} {before['classification']:<15} dup={before['duplicate_faces']} degen={before['degenerate_faces']} "
              f"conflicts={before['orientation_conflicts']} -> {after['classification']}, removed {audit['removed_by_reason'] or '{}'}, "
              f"flipped {audit['flipped_faces']}")
    print("  (no holes filled, no parts deleted: the fin stays non-manifold and the sheet stays open)")

    _h("3. Durable jobs: a stale attempt cannot publish")
    job = jobs.create_job(ws, aid, "repair", {"parent_revision": r_src})
    token1, a1 = jobs.claim(ws, job["id"], lease_seconds=60)
    jobs.transition(ws, job["id"], token1, "RUNNING")
    print(f"  attempt {a1} RUNNING, then its worker goes silent...")
    actions = jobs.recover(ws, now=time.time() + 3600)
    print(f"  recovery: {actions[0]['lost_in']} -> LOST -> {actions[0]['now']}")
    try:
        jobs.transition(ws, job["id"], token1, "VERIFYING")
        print("  UNEXPECTED: stale attempt advanced")
    except MeshMindError as e:
        print(f"  attempt {a1} tries to continue -> refused ({e.code})")
    done = service.run_job(ws, job["id"])
    r_fix = done["result_revision"]
    print(f"  attempt {done['attempt_no']} -> {done['state']}, revision {r_fix}")
    print("  events: " + " > ".join(e["state"] for e in done["events"]))

    _h(f"4. LOD compiler (profile mobile-prop, {samples} samples per direction)")
    opt = service.submit_and_run(ws, aid, "optimize", {"parent_revision": r_fix, "profile": "mobile-prop", "samples": samples})
    if opt["state"] != "SUCCEEDED":
        print(f"  optimize failed: {opt.get('error')}")
        return EXIT_QUALITY
    r_lod = opt["result_revision"]
    lrep = json.loads(ws.artifact(r_lod, "report"))["lod_report"]
    for lvl, v in lrep["levels"].items():
        s = v["selected"]
        print(f"  {lvl}: {s['triangles']:>5} triangles (budget {v['budget']:>5})  p95 distance {s['p95']:.4f} D  "
              f"worst silhouette IoU {s['silhouette_min']:.3f}  [{v['status']}]  ({len(v['candidates'])} candidates)")
    b = lrep["baseline"]
    print(f"  naive clustering baseline at LOD1 budget: {b['triangles']} triangles, p95 {b['distance']['p95']:.4f} D, "
          f"IoU {b['silhouette']['min']:.3f} -> {'pass' if b['feasible'] else 'REJECTED: ' + '; '.join(b['reasons'])}")

    _h("5. Review, export and independent verification")
    try:
        service.export(ws, r_lod)
    except MeshMindError as e:
        print(f"  export before approval -> refused ({e.code})")
    service.review(ws, r_lod, "approve", reviewer="demo", note="Silhouettes and seams look right.")
    res = service.export(ws, r_lod)
    bundle_path = out_dir / res["filename"]
    bundle_path.write_bytes(ws.get_blob(res["bundle_sha256"]))
    v = service.verify_bundle(bundle_path.read_bytes())
    print(f"  {bundle_path}: {sum(c['ok'] for c in v['checks'])}/{len(v['checks'])} checks passed -> "
          f"{'VERIFIED' if v['ok'] else 'FAILED'}")
    for lvl in ("lod0", "lod1", "lod2"):
        (out_dir / f"crate_{lvl}.glb").write_bytes(ws.artifact(r_lod, lvl))
    tampered = bytearray(bundle_path.read_bytes())
    idx = tampered.find(b"glTF")
    tampered[idx + 200] ^= 0xFF
    tv = service.verify_bundle(bytes(tampered))
    print(f"  one flipped byte in the bundle -> {'VERIFIED (unexpected)' if tv['ok'] else 'FAILED, as it should'}")

    _h("6. Generation adapters")
    g = service.submit_and_run(ws, service.create_asset(ws, pid, "Mossy barrel"), "generate",
                               {"adapter": "procedural", "brief": "a mossy old barrel", "seed": 4})
    grev = ws.get_revision(g["result_revision"])
    print(f"  procedural: 'a mossy old barrel' -> {grev['meta']['stats']['triangles']} triangles, "
          f"ai_generated={grev['meta']['ai_generated']} (stand-in, labelled as such)")
    srv, url = reference_worker.start_in_thread()
    try:
        w = service.submit_and_run(ws, service.create_asset(ws, pid, "Worker rock"), "generate",
                                   {"adapter": "worker", "brief": "a jagged rock", "seed": 2, "worker_url": url})
        wrev = ws.get_revision(w["result_revision"])
        print(f"  worker protocol over loopback ({url}): {w['state']}, model "
              f"'{wrev['meta']['generator']['model']}', output re-validated before commit")
    finally:
        srv.shutdown()

    _h("7. Concept -> select -> reconstruct (reference adapter: procedural, not AI)")
    chest = service.create_asset(ws, pid, "Treasure chest")
    c = service.submit_and_run(ws, chest, "concept", {"brief": "a treasure chest", "style": "builtin:weathered",
                                                       "seeds": [1, 2, 3, 4]})
    crev = c["result_revision"]
    (out_dir / "concept_sheet.png").write_bytes(ws.artifact(crev, "concept_sheet"))
    print(f"  concept job {c['state']}: 4 candidates, sheet -> {out_dir / 'concept_sheet.png'}")
    cond = service.select_concept(ws, crev, 2)
    print(f"  picked candidate 3 -> conditioning revision {cond} (bounded, re-encoded, metadata stripped)")
    rec = service.submit_and_run(ws, chest, "reconstruct", {"parent_revision": cond, "model": "reference-procedural"})
    r_rec = rec["result_revision"]
    print(f"  reconstruct {rec['state']}: {ws.get_revision(r_rec)['meta']['stats']['triangles']} triangles, "
          f"ai_generated={ws.get_revision(r_rec)['meta']['ai_generated']}")
    var = service.submit_and_run(ws, chest, "style_variant", {"parent_revision": r_rec, "style": "builtin:frontier-rust"})
    med = service.submit_and_run(ws, chest, "material_edit", {"parent_revision": var["result_revision"],
                                                               "edits": {"chest": {"roughness_factor": 0.7}}})
    print(f"  style variant 'frontier-rust' -> {var['state']}; material edit (roughness 0.7) -> {med['state']}, "
          f"textures untouched, audit kept")

    _h("8. Model registry: admission happens before a job is queued")
    try:
        service.submit_and_run(ws, chest, "reconstruct", {"parent_revision": cond, "model": "trellis2"})
        print("  UNEXPECTED: blocked model was queued")
    except MeshMindError as e:
        from . import registry
        blockers = registry.readiness(registry.get_profile("trellis2", ws))["blockers"]
        print(f"  reconstruct with trellis2 -> refused ({e.code}); {len(blockers)} blockers, e.g. "
              f"'{blockers[0]['message']}'")

    _h("9. Dependent pipeline, quality checks, and an audited override")
    steps = service.pipeline(ws, chest, [{"stage": "optimize", "params": {"profile": "mobile-prop", "samples": 600}}])
    r_chest = steps[-1]["result_revision"]
    chk = service.checks_of(ws, r_chest)
    s_ = chk["summary"]
    print(f"  chest LODs: {s_.get('pass', 0)} checks pass, {s_.get('fail', 0)} fail, {s_.get('unknown', 0)} unknown "
          f"(engine imports not run here) -> {'QUALIFIED' if chk['qualified'] else 'not qualified'}")
    (out_dir / "chest_lods.png").write_bytes(ws.artifact(r_chest, "preview_lods"))
    (out_dir / "chest_turntable.png").write_bytes(ws.artifact(r_chest, "preview_turntable"))
    failed_adv = [x["id"] for x in chk["checks"] if x["status"] == "fail"]
    if failed_adv:
        print(f"  advisory findings (do not block export): {', '.join(failed_adv)}")
    shells = service.create_asset(ws, pid, "Intersecting shells (defect)")
    r_sh = service.add_fixture(ws, shells, "intersecting_shells")
    o = service.submit_and_run(ws, shells, "optimize", {"parent_revision": r_sh, "profile": "mobile-prop", "samples": 300})
    bad = service.checks_of(ws, o["result_revision"])
    print(f"  intersecting shells LODs: hard blockers {', '.join(bad['hard_blockers'])}")
    try:
        service.review(ws, o["result_revision"], "approve")
    except MeshMindError as e:
        print(f"  plain approve -> refused ({e.code})")
    service.review(ws, o["result_revision"], "approve", override=True, note="Kitbash prop; the overlap is hidden inside the model.")
    ov = service.export(ws, o["result_revision"])
    print(f"  approve with a written override -> export {ov['export_id']}, manifest says qualification=override, "
          f"verification {'OK' if ov['verification']['ok'] else 'FAILED'}")

    _h("10. Pull-mode GPU worker protocol (claim, lease, fenced complete)")
    rock = service.create_asset(ws, pid, "Remote rock")
    queued = service.submit_and_run(ws, rock, "generate", {"brief": "a jagged rock", "seed": 3, "executor": "remote"})
    claim = service.claim_remote(ws)
    from .generate import procedural
    mesh, _ = procedural("a jagged rock", seed=claim["inputs"]["seed"])
    done = service.complete_remote(ws, claim["job_id"], claim["lease_token"], write_glb(mesh), model="example-worker",
                                   model_revision="test-0", ai_generated=False)
    print(f"  job {queued['id']} queued for a remote worker -> claimed (attempt {claim['attempt']}) -> "
          f"{done['state']}; the GLB was re-validated before commit")
    try:
        service.complete_remote(ws, claim["job_id"], claim["lease_token"], write_glb(mesh), model="example-worker",
                                model_revision="test-0", ai_generated=False)
    except MeshMindError as e:
        print(f"  replaying the same completion -> refused ({e.code})")

    _h("11. Operations: integrity check, backup, verified restore")
    from . import ops
    f = ops.fsck(ws)
    print(f"  fsck: {'OK' if f['ok'] else 'PROBLEMS'} ({f['blobs_checked']} blobs re-hashed)")
    b_ = ops.backup(ws, out_dir / "workspace-backup.zip")
    vb = ops.verify_backup(b_["path"])
    restored = out_dir / "restored-workspace"
    if restored.exists():
        import shutil
        shutil.rmtree(restored)
    rs = ops.restore(b_["path"], restored)
    print(f"  backup {b_['files']} files -> verify {'OK' if vb['ok'] else 'FAILED'} -> restore fsck "
          f"{'OK' if rs['fsck']['ok'] else 'FAILED'}")

    _h("12. Engine import")
    doc = service.doctor()
    print(f"  Blender: {doc['blender']}\n  Godot:   {doc['godot']}")
    print("  Manifest records engine imports as not_run. Run `meshmind engine-check BUNDLE --export-id ID`\n"
          "  where Blender or Godot is installed to record a real import.")
    (out_dir / "crate_source.glb").write_bytes(write_glb(fixtures.crate()))
    (out_dir / "summary.json").write_text(json.dumps({"source": rep["triangles"], "lod": lrep["levels"],
                                                       "baseline": b, "export": res["export_id"]}, indent=2, default=str))
    print(f"\nDone in {time.time() - t0:.1f} s. Files are in {out_dir}/")
    return EXIT_OK
