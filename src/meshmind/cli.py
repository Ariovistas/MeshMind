"""`meshmind` command line. Same domain service as the HTTP API.

Exit codes (plan S04 / INTERFACE): 0 success, 2 invalid input or config, 3 failed quality gate,
4 unavailable worker, 5 internal error. Add --json for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, fixtures, service
from .diagnostics import inspect as inspect_mesh
from .errors import EXIT_INTERNAL, EXIT_INVALID, EXIT_OK, EXIT_QUALITY, InvalidInput, MeshMindError
from .glb import read_glb, validate_glb, write_glb
from .store import Workspace


def _ws(args, create: bool = False) -> Workspace:
    return Workspace.open(args.workspace, create=create)


def _default_project(ws: Workspace) -> str:
    projects = ws.list_projects()
    return projects[0]["id"] if projects else ws.create_project("default", "mobile-prop")


def _out(args, obj, human: str | None = None) -> None:
    if args.json or human is None:
        print(json.dumps(obj, indent=2, default=str))
    else:
        print(human)


def _job_result(args, job: dict, label: str) -> int:
    if job.get("state") == "SUCCEEDED":
        _out(args, job, f"{label}: SUCCEEDED -> revision {job['result_revision']}")
        return EXIT_OK
    err = job.get("error", {"code": job.get("error_code"), "safe_message": job.get("error_message")})
    if args.json:
        print(json.dumps(job, indent=2, default=str))
    else:
        print(f"{label}: {job.get('state')} ({err.get('code')}): {err.get('safe_message')}", file=sys.stderr)
        rep = (err.get("detail") or {}).get("report")
        if rep:
            for lvl, v in rep["levels"].items():
                for c in v["candidates"]:
                    for r in c.get("reasons", []):
                        print(f"  {lvl} target {c.get('target')}: {r}", file=sys.stderr)
    return job.get("exit_code", EXIT_QUALITY if job.get("state") == "FAILED" else EXIT_INVALID)


# --------------------------------------------------------------------------------------------- commands


def cmd_doctor(args) -> int:
    _out(args, service.doctor(), "\n".join(f"{k:12} {v}" for k, v in service.doctor().items()))
    return EXIT_OK


def cmd_init(args) -> int:
    ws = _ws(args, create=True)
    pid = _default_project(ws)
    _out(args, {"workspace": str(ws.root), "project_id": pid}, f"Workspace ready at {ws.root} (project {pid})")
    return EXIT_OK


def cmd_import(args) -> int:
    ws = _ws(args, create=True)
    data = Path(args.file).read_bytes()
    aid = service.create_asset(ws, _default_project(ws), args.title or Path(args.file).stem)
    rid = service.import_glb(ws, aid, data, rights=args.rights, target_longest=args.target_size, pivot=args.pivot,
                             filename=Path(args.file).name)
    rep = json.loads(ws.artifact(rid, "report"))
    _out(args, {"asset_id": aid, "revision_id": rid, "report": rep},
         f"Imported as asset {aid}, revision {rid}: {rep['triangles']} triangles, {rep['topology']['classification']}")
    return EXIT_OK


def cmd_fixture(args) -> int:
    ws = _ws(args, create=True)
    aid = service.create_asset(ws, _default_project(ws), args.title or args.name.replace("_", " ").title())
    rid = service.add_fixture(ws, aid, args.name)
    rep = json.loads(ws.artifact(rid, "report"))
    _out(args, {"asset_id": aid, "revision_id": rid},
         f"Fixture '{args.name}' added as asset {aid}, revision {rid} ({rep['triangles']} triangles, not AI)")
    return EXIT_OK


def cmd_generate(args) -> int:
    ws = _ws(args, create=True)
    aid = service.create_asset(ws, _default_project(ws), args.title or args.brief[:60])
    params = {"adapter": args.adapter, "brief": args.brief, "seed": args.seed}
    if args.adapter == "worker":
        params["worker_url"] = args.worker_url or os.environ.get("MESHMIND_WORKER_URL")
    job = service.submit_and_run(ws, aid, "generate", params)
    return _job_result(args, job, "generate")


def _resolve_mesh(args, ref: str):
    p = Path(ref)
    if p.suffix.lower() == ".glb" and p.exists():
        return read_glb(p.read_bytes())
    ws = _ws(args)
    return read_glb(ws.artifact(ref, "mesh"))


def cmd_inspect(args) -> int:
    rep = inspect_mesh(_resolve_mesh(args, args.ref))
    t = rep["topology"]
    human = (
        f"{rep['triangles']} triangles, size {rep['size_m']} m, {t['classification']}"
        f"{'' if t['consistent_winding'] else ', INCONSISTENT winding'}\n"
        f"  boundary edges {t['boundary_edges']}, non-manifold edges {t['nonmanifold_edges']}, "
        f"non-manifold vertices {t['nonmanifold_vertices']}, degenerate {t['degenerate_faces']}, "
        f"duplicates {t['duplicate_faces']}, components {t['components']}, UV seam edges {t['seam_edges']}"
    )
    if rep["uv"].get("has_uv"):
        human += f"\n  UV atlas coverage {rep['uv']['atlas_coverage']:.1%}, overlap {rep['uv']['overlap_fraction_of_covered']:.2%}"
    _out(args, rep, human)
    return EXIT_OK


def cmd_validate(args) -> int:
    v = validate_glb(Path(args.file).read_bytes())
    _out(args, v, "valid glTF 2.0 core GLB" if v["valid"] else "INVALID: " + "; ".join(i["message"] for i in v["issues"]))
    return EXIT_OK if v["valid"] else EXIT_INVALID


def _asset_of(ws: Workspace, rid: str) -> str:
    return ws.get_revision(rid)["asset_id"]


def cmd_repair(args) -> int:
    ws = _ws(args)
    job = service.submit_and_run(ws, _asset_of(ws, args.revision), "repair", {"parent_revision": args.revision})
    if job.get("state") == "SUCCEEDED" and not args.json:
        audit = json.loads(ws.artifact(job["result_revision"], "repair_audit"))
        print(f"repair: removed {audit['removed_by_reason'] or 'nothing'}, flipped {audit['flipped_faces']} faces, "
              f"now {audit['after']['classification']}")
    return _job_result(args, job, "repair")


def cmd_optimize(args) -> int:
    ws = _ws(args)
    params = {"parent_revision": args.revision, "profile": args.profile, "samples": args.samples}
    job = service.submit_and_run(ws, _asset_of(ws, args.revision), "optimize", params)
    if job.get("state") == "SUCCEEDED" and not args.json:
        rep = json.loads(ws.artifact(job["result_revision"], "report"))["lod_report"]
        for lvl, v in rep["levels"].items():
            s = v["selected"]
            print(f"  {lvl}: {s['triangles']:>6} tris (budget {v['budget']}), p95 {s['p95']:.4f} D, "
                  f"worst silhouette IoU {s['silhouette_min']:.3f}")
        b = rep.get("baseline")
        if b:
            print(f"  baseline (naive clustering): {'pass' if b['feasible'] else 'FAIL'} - {'; '.join(b['reasons']) or 'ok'}")
    return _job_result(args, job, "optimize")


def cmd_review(args) -> int:
    ws = _ws(args)
    vid = service.review(ws, args.revision, "approve" if args.approve else "reject", note=args.note or "",
                         override=args.override)
    _out(args, {"review_id": vid}, f"Review {vid} recorded ({'approved' if args.approve else 'rejected'})")
    return EXIT_OK


def cmd_export(args) -> int:
    ws = _ws(args)
    res = service.export(ws, args.revision)
    out = Path(args.out)
    path = out if out.suffix.lower() == ".zip" else out / res["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ws.get_blob(res["bundle_sha256"]))
    res["path"] = str(path)
    passed = sum(c["ok"] for c in res["verification"]["checks"])
    _out(args, res, f"Exported {path} ({passed}/{len(res['verification']['checks'])} verification checks passed)")
    return EXIT_OK


def cmd_verify(args) -> int:
    v = service.verify_bundle(Path(args.bundle).read_bytes())
    human = "\n".join(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['check']} {c['detail']}" for c in v["checks"])
    _out(args, v, ("VERIFIED\n" if v["ok"] else "FAILED\n") + human)
    return EXIT_OK if v["ok"] else EXIT_QUALITY


def cmd_history(args) -> int:
    ws = _ws(args)
    revs = ws.list_revisions(args.asset)
    lines = [f"{r['id']}  {r['source_kind']:<10} parents={','.join(r['parent_ids']) or '-'}  roles={','.join(sorted(r['artifacts']))}"
             for r in revs]
    _out(args, revs, "\n".join(lines))
    return EXIT_OK


def cmd_gc(args) -> int:
    from . import ops

    _out(args, ops.gc(_ws(args), grace_seconds=args.grace, apply=args.apply), None)
    return EXIT_OK


def cmd_fixtures(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = {"crate": fixtures.crate, "barrel": fixtures.barrel, "rock": fixtures.rock, "mr_ramp": fixtures.mr_ramp,
             **fixtures.DEFECT_FIXTURES}
    for name, fn in names.items():
        (out / f"{name}.glb").write_bytes(write_glb(fn()))
    # mirrored crate: negative scale node; the reader must fix winding
    (out / "crate_mirrored.glb").write_bytes(write_glb(fixtures.crate(), node_transform={"scale": [-1, 1, 1]}))
    _out(args, sorted(p.name for p in out.glob("*.glb")), f"Wrote {len(names) + 1} fixture GLBs to {out}")
    return EXIT_OK


def cmd_serve(args) -> int:
    from .api import serve

    container = args.container or os.environ.get("MESHMIND_CONTAINER") == "1"
    serve(args.workspace, host=args.host, port=args.port, container=container)
    return EXIT_OK


def cmd_demo(args) -> int:
    from .demo import run_demo

    return run_demo(args.workspace, args.out, samples=args.samples)


# --------------------------------------------------------------------------------------------- concept -> 3D


def cmd_concept(args) -> int:
    ws = _ws(args, create=True)
    aid = args.asset or service.create_asset(ws, _default_project(ws), args.title or args.brief[:60])
    params = {"brief": args.brief, "seeds": args.seeds, "model": args.model}
    if args.style:
        params["style"] = args.style
    job = service.submit_and_run(ws, aid, "concept", params)
    if args.out and job.get("state") == "SUCCEEDED":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_bytes(ws.artifact(job["result_revision"], "concept_sheet"))
    return _job_result(args, job, "concept")


def cmd_select(args) -> int:
    ws = _ws(args)
    rid = service.select_concept(ws, args.revision, args.index, size=args.size)
    _out(args, {"revision_id": rid}, f"Concept {args.index} selected; conditioning revision {rid}")
    return EXIT_OK


def cmd_reference(args) -> int:
    ws = _ws(args, create=True)
    aid = args.asset or service.create_asset(ws, _default_project(ws), args.title or Path(args.file).stem)
    crop = tuple(args.crop) if args.crop else None
    rid = service.import_reference_image(ws, aid, Path(args.file).read_bytes(), brief=args.brief, rights=args.rights,
                                         size=args.size, crop=crop, filename=Path(args.file).name)
    _out(args, {"asset_id": aid, "revision_id": rid}, f"Reference image conditioned as revision {rid} (asset {aid})")
    return EXIT_OK


def cmd_reconstruct(args) -> int:
    ws = _ws(args)
    params = {"parent_revision": args.revision, "model": args.model, "seed": args.seed}
    url = args.worker_url or os.environ.get("MESHMIND_WORKER_URL")
    if url:
        params["worker_url"] = url
    if args.model_cache or os.environ.get("MESHMIND_MODEL_CACHE"):
        params["model_cache"] = args.model_cache or os.environ.get("MESHMIND_MODEL_CACHE")
    job = service.submit_and_run(ws, _asset_of(ws, args.revision), "reconstruct", params)
    return _job_result(args, job, "reconstruct")


def cmd_models(args) -> int:
    from . import registry

    ws = Workspace.open(args.workspace, create=False) if Path(args.workspace, "meshmind.sqlite3").exists() else None
    rows = []
    for pid, p in registry.load_profiles(ws).items():
        r = registry.readiness(p, cache_dir=os.environ.get("MESHMIND_MODEL_CACHE"),
                               worker_url=os.environ.get("MESHMIND_WORKER_URL"))
        rows.append({"id": pid, "stage": p["stage"], "model": p["model"], "revision": p["model_revision"],
                     "license": p["license_status"], "ai_generated": p["ai_generated"], "ready": r["ready"],
                     "blockers": r["blockers"], "source": p["source"]})
    lines = []
    for r in rows:
        lines.append(f"{r['id']:<22} {r['stage']:<12} {'READY' if r['ready'] else 'BLOCKED':<8} {r['model']} ({r['license']})")
        lines += [f"    - {b['code']}: {b['message']}" for b in r["blockers"]]
    _out(args, rows, "\n".join(lines))
    return EXIT_OK


# --------------------------------------------------------------------------------------------- materials and styles


def cmd_materials(args) -> int:
    from . import materials

    mesh = _resolve_mesh(args, args.ref)
    rep = materials.channel_report(mesh)
    lines = [f"{m['name']} ({m['origin']}): base {m['channels']['base_color']['source']}, "
             f"roughness {m['channels']['roughness']['source']} {m['channels']['roughness'].get('range', '')}, "
             f"metallic {m['channels']['metallic']['source']} {m['channels']['metallic'].get('range', '')}" for m in rep]
    _out(args, rep, "\n".join(lines))
    return EXIT_OK


def _json_arg(text: str, code: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidInput(code, f"not valid JSON: {exc.msg} at character {exc.pos}") from None


def cmd_material_edit(args) -> int:
    ws = _ws(args)
    edits = _json_arg(args.edits, "material.edits")
    job = service.submit_and_run(ws, _asset_of(ws, args.revision), "material_edit",
                                 {"parent_revision": args.revision, "edits": edits})
    return _job_result(args, job, "material-edit")


def cmd_styles(args) -> int:
    from . import styles

    ws = _ws(args, create=True)
    if args.save:
        body = _json_arg(Path(args.file).read_text(encoding="utf-8"), "style.file") if args.file else {}
        st = styles.save(ws, args.save, body)
        _out(args, st, f"Saved style {st['name']} v{st['version']} ({st['id']})")
        return EXIT_OK
    rows = styles.list_all(ws)
    _out(args, rows, "\n".join(f"{r['name']}@{r['version']:<3} {r['source']:<9} {r.get('description', '')}" for r in rows))
    return EXIT_OK


def cmd_variant(args) -> int:
    ws = _ws(args)
    job = service.submit_and_run(ws, _asset_of(ws, args.revision), "style_variant",
                                 {"parent_revision": args.revision, "style": args.style})
    return _job_result(args, job, "variant")


# --------------------------------------------------------------------------------------------- views


def _write_png(path: str, data: bytes) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def cmd_render(args) -> int:
    ws = _ws(args)
    data = service.render_revision(ws, args.revision, role=args.role, mode=args.mode, yaw=args.yaw, pitch=args.pitch,
                                   size=args.size, wireframe=args.wireframe)
    _out(args, {"path": _write_png(args.out, data), "bytes": len(data)}, f"Wrote {args.out}")
    return EXIT_OK


def cmd_compare(args) -> int:
    ws = _ws(args)
    refs = [(r.split(":")[0], r.split(":")[1] if ":" in r else "mesh") for r in args.refs]
    data = service.compare(ws, refs, mode=args.mode, size=args.size)
    _out(args, {"path": _write_png(args.out, data)}, f"Wrote {args.out}")
    return EXIT_OK


def cmd_turntable(args) -> int:
    ws = _ws(args)
    data = service.turntable_png(ws, args.revision, args.role, frames=args.frames, size=args.size)
    _out(args, {"path": _write_png(args.out, data)}, f"Wrote {args.out}")
    return EXIT_OK


def cmd_uv(args) -> int:
    ws = _ws(args)
    data = service.uv_layout_png(ws, args.revision, args.role, size=args.size)
    _out(args, {"path": _write_png(args.out, data)}, f"Wrote {args.out}")
    return EXIT_OK


def cmd_checks(args) -> int:
    ws = _ws(args)
    chk = service.checks_of(ws, args.revision)
    if chk is None:
        _out(args, {"error": "not an optimized revision"}, "Checks exist only on optimized (LOD) revisions.")
        return EXIT_INVALID
    lines = [f"{'QUALIFIED' if chk['qualified'] else 'NOT QUALIFIED'}  "
             f"(pass {chk['summary']['pass']}, fail {chk['summary']['fail']}, unknown {chk['summary']['unknown']})"]
    lines += [f"  [{c['status']:<7}] {c['severity']:<8} {c['id']:<26} {c['detail']}" for c in chk["checks"]]
    _out(args, chk, "\n".join(lines))
    return EXIT_OK if chk["qualified"] else EXIT_QUALITY


# --------------------------------------------------------------------------------------------- pipelines, jobs, history


def cmd_pipeline(args) -> int:
    ws = _ws(args, create=True)
    if args.brief:
        aid = service.create_asset(ws, _default_project(ws), args.title or args.brief[:60])
        stages = [{"stage": "generate", "params": {"adapter": "procedural", "brief": args.brief, "seed": args.seed}}]
    else:
        aid = _asset_of(ws, args.revision)
        stages = []
    if args.repair:
        stages.append({"stage": "repair", "params": {}})
    if args.style:
        stages.append({"stage": "style_variant", "params": {"style": args.style}})
    stages.append({"stage": "optimize", "params": {"profile": args.profile, "samples": args.samples}})
    if not args.brief:
        stages[0]["params"]["parent_revision"] = args.revision
    results = service.pipeline(ws, aid, stages)
    lines = [f"  {r['stage']:<14} {r['state']:<10} {r.get('result_revision') or (r.get('error') or {}).get('code', '')}"
             for r in results]
    _out(args, {"asset_id": aid, "jobs": results}, f"Pipeline on asset {aid}\n" + "\n".join(lines))
    return EXIT_OK if all(r["state"] == "SUCCEEDED" for r in results) else EXIT_QUALITY


def cmd_jobs(args) -> int:
    from . import jobs

    ws = _ws(args)
    rows = jobs.list_jobs(ws, args.asset, limit=args.limit)
    _out(args, rows, "\n".join(f"{j['id']}  {j['stage']:<14} {j['state']:<10} attempt {j['attempt_no']}  "
                               f"{j.get('result_revision') or j.get('error_code') or ''}" for j in rows))
    return EXIT_OK


def cmd_events(args) -> int:
    from . import jobs

    ws = _ws(args)
    ev = jobs.events_since(ws, args.cursor, args.limit)
    _out(args, ev, "\n".join(f"#{e['id']} {e['job_id']} {e['stage']} {e['state']} (attempt {e['attempt_no']})"
                             for e in ev["events"]) + f"\ncursor {ev['cursor']}{' (resync needed)' if ev['resync'] else ''}")
    return EXIT_OK


def cmd_restore_revision(args) -> int:
    ws = _ws(args)
    rev = ws.get_revision(args.revision)
    asset = ws.get_asset(rev["asset_id"])
    res = ws.set_active(asset["id"], args.revision, asset["version"], reason=args.reason)
    _out(args, res, f"Asset {asset['id']} now points at {args.revision} (nothing was deleted)")
    return EXIT_OK


# --------------------------------------------------------------------------------------------- operations


def cmd_fsck(args) -> int:
    from . import ops

    r = ops.fsck(_ws(args))
    _out(args, r, f"{'OK' if r['ok'] else 'PROBLEMS'}: {r['blobs_checked']} blobs re-hashed, {r['revisions']} revisions"
         + "".join(f"\n  {p['code']} {p['ref']}" for p in r["problems"]))
    return EXIT_OK if r["ok"] else EXIT_QUALITY


def cmd_backup(args) -> int:
    from . import ops

    r = ops.backup(_ws(args), args.out)
    _out(args, r, f"Backup written to {r['path']} ({r['files']} files, {r['bytes']} bytes)")
    return EXIT_OK


def cmd_verify_backup(args) -> int:
    from . import ops

    r = ops.verify_backup(args.file)
    _out(args, r, ("VERIFIED" if r["ok"] else "FAILED") + "".join(f"\n  {p}" for p in r["problems"]))
    return EXIT_OK if r["ok"] else EXIT_QUALITY


def cmd_restore(args) -> int:
    from . import ops

    r = ops.restore(args.file, args.dest)
    _out(args, r, f"Restored into {r['restored_to']}; integrity {'OK' if r['fsck']['ok'] else 'PROBLEMS'}")
    return EXIT_OK if r["fsck"]["ok"] else EXIT_QUALITY


def cmd_engine_check(args) -> int:
    from . import engines

    ws = _ws(args) if args.export_id else None
    data = Path(args.bundle).read_bytes()
    results = engines.check_bundle(data, timeout=args.timeout)
    if ws is not None:
        for eng, r in results.items():
            ws.add_engine_check(args.export_id, eng, r.get("version") or "", r["status"], json.dumps(r)[:2000])
    _out(args, results, "\n".join(f"{eng:<8} {r['status']:<8} {r.get('detail', '')}" for eng, r in results.items()))
    return EXIT_OK if all(r["status"] != "fail" for r in results.values()) else EXIT_QUALITY


def cmd_evaluate(args) -> int:
    from . import charts, evaluate

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def progress(row):
        if not args.json:
            res = f"p95 {row['p95']:.4f}  IoU {row['iou_min']:.3f}" if row.get("ok") else row.get("reason", "")
            print(f"  {row['prop']:<9} {row['ratio']:<5} {row['method']:<17} {res}", flush=True)

    props = args.props.split(",") if args.props else None
    result = evaluate.run(props=props, samples=args.samples, seed=args.seed, progress=progress)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "results.csv").write_text(evaluate.to_csv(result), encoding="utf-8")
    charts.write_all(result, out)
    _out(args, result["summary"], f"Wrote results.json, results.csv and charts to {out} ({result['seconds_total']} s)")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="meshmind", description="MeshMind: verified, versioned 3D prop assets.")
    p.add_argument("--version", action="version", version=f"meshmind {__version__}")
    p.add_argument("--workspace", default=os.environ.get("MESHMIND_HOME", "meshmind-workspace"))
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check the environment").set_defaults(fn=cmd_doctor)
    sub.add_parser("init", help="create a workspace").set_defaults(fn=cmd_init)
    s = sub.add_parser("import", help="import a GLB as a new asset")
    s.add_argument("file")
    s.add_argument("--title")
    s.add_argument("--rights", default="owned", choices=service.RIGHTS)
    s.add_argument("--target-size", type=float, help="scale so the longest side is this many meters")
    s.add_argument("--pivot", choices=["keep", "center", "bottom"])
    s.set_defaults(fn=cmd_import)
    s = sub.add_parser("fixture", help="add a built-in fixture (crate, barrel, rock, cube, ...)")
    s.add_argument("name", nargs="?", default="crate")
    s.add_argument("--title")
    s.set_defaults(fn=cmd_fixture)
    s = sub.add_parser("generate", help="make a prop from a brief")
    s.add_argument("brief")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--adapter", choices=["procedural", "worker"], default="procedural")
    s.add_argument("--worker-url")
    s.add_argument("--title")
    s.set_defaults(fn=cmd_generate)
    s = sub.add_parser("inspect", help="diagnostics for a revision id or a .glb file")
    s.add_argument("ref")
    s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("validate", help="structural GLB validation")
    s.add_argument("file")
    s.set_defaults(fn=cmd_validate)
    s = sub.add_parser("repair", help="conservative repair into a new revision")
    s.add_argument("revision")
    s.set_defaults(fn=cmd_repair)
    s = sub.add_parser("optimize", help="build LOD0/1/2 under a budget profile")
    s.add_argument("revision")
    s.add_argument("--profile", default="mobile-prop", help="built-in id (mobile-prop, lowpoly-prop) or a JSON file")
    s.add_argument("--samples", type=int, default=2000)
    s.set_defaults(fn=cmd_optimize)
    s = sub.add_parser("review", help="approve or reject an optimized revision")
    s.add_argument("revision")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--approve", action="store_true")
    g.add_argument("--reject", action="store_true")
    s.add_argument("--note")
    s.add_argument("--override", action="store_true", help="approve although hard checks are not all passing (needs --note)")
    s.set_defaults(fn=cmd_review)
    s = sub.add_parser("export", help="export a verified bundle for an approved revision")
    s.add_argument("revision")
    s.add_argument("--out", default="exports")
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("verify", help="independently verify an export bundle")
    s.add_argument("bundle")
    s.set_defaults(fn=cmd_verify)
    s = sub.add_parser("history", help="list an asset's immutable revisions")
    s.add_argument("asset")
    s.set_defaults(fn=cmd_history)
    s = sub.add_parser("gc", help="find (or delete) unreferenced blobs and orphan objects (dry run by default)")
    s.add_argument("--grace", type=float, default=3600)
    s.add_argument("--apply", action="store_true")
    s.set_defaults(fn=cmd_gc)
    s = sub.add_parser("fixtures", help="write all fixture GLBs to a folder (for Blender/Godot checks)")
    s.add_argument("out")
    s.set_defaults(fn=cmd_fixtures)
    s = sub.add_parser("serve", help="run the local studio on 127.0.0.1")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--container", action="store_true",
                   help="allow --host 0.0.0.0 inside a container (also MESHMIND_CONTAINER=1); Host checks still apply")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("demo", help="run the whole pipeline on the crate fixture")
    s.add_argument("--out", default="demo-output")
    s.add_argument("--samples", type=int, default=2000)
    s.set_defaults(fn=cmd_demo)
    s = sub.add_parser("concept", help="1-4 concept candidates for a brief (reference stand-in renders)")
    s.add_argument("brief")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    s.add_argument("--style")
    s.add_argument("--model", default="reference-procedural")
    s.add_argument("--asset")
    s.add_argument("--title")
    s.add_argument("--out", help="write the contact sheet PNG here")
    s.set_defaults(fn=cmd_concept)
    s = sub.add_parser("select", help="choose one concept as the conditioning image")
    s.add_argument("revision")
    s.add_argument("index", type=int)
    s.add_argument("--size", type=int, default=512, choices=[256, 512, 1024])
    s.set_defaults(fn=cmd_select)
    s = sub.add_parser("reference", help="import a reference image (PNG/JPEG) as conditioning")
    s.add_argument("file")
    s.add_argument("--brief", required=True, help="what the object is, in a few words")
    s.add_argument("--rights", default="owned", choices=service.RIGHTS)
    s.add_argument("--size", type=int, default=512, choices=[256, 512, 1024])
    s.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    s.add_argument("--asset")
    s.add_argument("--title")
    s.set_defaults(fn=cmd_reference)
    s = sub.add_parser("reconstruct", help="image-to-3D from a conditioning revision (admitted models only)")
    s.add_argument("revision")
    s.add_argument("--model", default="reference-procedural")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--worker-url")
    s.add_argument("--model-cache")
    s.set_defaults(fn=cmd_reconstruct)
    sub.add_parser("models", help="registered model profiles and why each is or is not ready").set_defaults(fn=cmd_models)
    s = sub.add_parser("materials", help="PBR channel report for a revision or .glb")
    s.add_argument("ref")
    s.set_defaults(fn=cmd_materials)
    s = sub.add_parser("material-edit", help="bounded material factor edit into a new revision")
    s.add_argument("revision")
    s.add_argument("edits", help='JSON, e.g. \'{"wood": {"roughness_factor": 0.6}}\'')
    s.set_defaults(fn=cmd_material_edit)
    s = sub.add_parser("styles", help="list style presets, or save a new version")
    s.add_argument("--save", metavar="NAME")
    s.add_argument("--file", help="JSON body for --save")
    s.set_defaults(fn=cmd_styles)
    s = sub.add_parser("variant", help="apply a style preset to a revision as a new variant")
    s.add_argument("revision")
    s.add_argument("style")
    s.set_defaults(fn=cmd_variant)
    for name, fn, hlp in (("render", cmd_render, "render a revision to PNG"),
                          ("turntable", cmd_turntable, "8-frame turntable contact sheet"),
                          ("uv-layout", cmd_uv, "UV islands over the base colour texture")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("revision")
        s.add_argument("--role", default="mesh")
        s.add_argument("--out", default=f"{name}.png")
        s.add_argument("--size", type=int, default=384 if name == "render" else (512 if name == "uv-layout" else 192))
        if name == "render":
            s.add_argument("--mode", default="shaded", choices=["shaded", "albedo", "normals", "uv", "mask", "roughness",
                                                                "metallic", "depth"])
            s.add_argument("--yaw", type=float, default=35.0)
            s.add_argument("--pitch", type=float, default=20.0)
            s.add_argument("--wireframe", action="store_true")
        if name == "turntable":
            s.add_argument("--frames", type=int, default=8)
        s.set_defaults(fn=fn)
    s = sub.add_parser("compare", help="side-by-side renders from one shared camera")
    s.add_argument("refs", nargs="+", help="revision[:role], 2 to 6 of them")
    s.add_argument("--mode", default="shaded")
    s.add_argument("--size", type=int, default=256)
    s.add_argument("--out", default="compare.png")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("checks", help="quality check registry results for an optimized revision")
    s.add_argument("revision")
    s.set_defaults(fn=cmd_checks)
    s = sub.add_parser("pipeline", help="chain generate/repair/variant/optimize as dependent jobs")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--brief")
    g.add_argument("--revision")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--repair", action="store_true")
    s.add_argument("--style")
    s.add_argument("--profile", default="mobile-prop")
    s.add_argument("--samples", type=int, default=2000)
    s.add_argument("--title")
    s.set_defaults(fn=cmd_pipeline)
    s = sub.add_parser("jobs", help="recent jobs")
    s.add_argument("--asset")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(fn=cmd_jobs)
    s = sub.add_parser("events", help="job events after a cursor (the same feed the studio streams)")
    s.add_argument("--cursor", type=int, default=0)
    s.add_argument("--limit", type=int, default=100)
    s.set_defaults(fn=cmd_events)
    s = sub.add_parser("restore-revision", help="point an asset back at an earlier revision (no deletion)")
    s.add_argument("revision")
    s.add_argument("--reason", default="restore")
    s.set_defaults(fn=cmd_restore_revision)
    sub.add_parser("fsck", help="re-hash every object and check every reference").set_defaults(fn=cmd_fsck)
    s = sub.add_parser("backup", help="write a verified backup ZIP of the workspace")
    s.add_argument("out")
    s.set_defaults(fn=cmd_backup)
    s = sub.add_parser("verify-backup", help="check a backup without restoring it")
    s.add_argument("file")
    s.set_defaults(fn=cmd_verify_backup)
    s = sub.add_parser("restore", help="restore a backup into a new, empty directory")
    s.add_argument("file")
    s.add_argument("dest")
    s.set_defaults(fn=cmd_restore)
    s = sub.add_parser("engine-check", help="import a bundle in Blender/Godot if installed and record the result")
    s.add_argument("bundle")
    s.add_argument("--export-id", help="record results against this export in the workspace")
    s.add_argument("--timeout", type=float, default=180)
    s.set_defaults(fn=cmd_engine_check)
    s = sub.add_parser("evaluate", help="QEM vs clustering baseline over the 12-prop corpus (plan E03/E04)")
    s.add_argument("--out", default="evaluation")
    s.add_argument("--samples", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--props", help="comma-separated subset of the corpus")
    s.set_defaults(fn=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except MeshMindError as e:
        print(json.dumps({"error": e.to_dict()}, default=str) if args.json else f"error ({e.code}): {e.safe_message}",
              file=sys.stderr)
        return e.exit_code
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as e:
        print(f"error: cannot read file: {e.filename}", file=sys.stderr)
        return EXIT_INVALID
    except Exception as e:  # pragma: no cover - last resort
        print(f"internal error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

