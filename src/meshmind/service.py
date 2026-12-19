"""Domain service shared by the CLI and the HTTP API (plan: "CLI uses same domain service").

Pipeline: import / fixture / generate -> (repair) -> optimize (LOD0/1/2 + quality report)
          -> human review bound to the exact report hash -> export bundle -> independent verify.
Each step is a new immutable revision whose parents and recipe hash are recorded.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import zipfile
import zlib

import numpy as np
from PIL import Image

from . import __version__, checks, concepts, fixtures, generate, images, jobs, materials, registry, render, styles
from .canonical import canonical_hash, canonical_json, sha256
from .diagnostics import inspect
from .errors import Conflict, InvalidInput, MeshMindError, QualityGateFailed, WorkerUnavailable
from .glb import read_glb, validate_glb, write_glb
from .lod import build_lods, load_profile, profile_hash
from .mesh import Mesh
from .repair import repair
from .store import Workspace

GLB_MIME = "model/gltf-binary"
JSON_MIME = "application/json"
ZIP_MIME = "application/zip"
PNG_MIME = "image/png"
RIGHTS = ("owned", "licensed", "public-domain", "procedural")
MAX_BUNDLE_ENTRIES = 16
MAX_BUNDLE_BYTES = 512 * 1024 * 1024


# --------------------------------------------------------------------------------------------- helpers


def normalize(mesh: Mesh, target_longest: float | None, pivot: str | None) -> tuple[Mesh, dict]:
    """Explicit, recorded affine normalization. No real-world scale is ever inferred."""
    m = mesh.copy()
    lo, hi = m.bounds()
    scale = 1.0
    if target_longest is not None:
        if not (0 < target_longest < 1e4):
            raise InvalidInput("import.target_size", "Target size must be between 0 and 10,000 meters.")
        longest = float((hi - lo).max())
        scale = target_longest / longest
    m.positions = m.positions * scale
    lo, hi = lo * scale, hi * scale
    t = np.zeros(3)
    if pivot == "center":
        t = -(lo + hi) / 2
    elif pivot == "bottom":
        t = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    elif pivot not in (None, "keep"):
        raise InvalidInput("import.pivot", "Pivot must be 'keep', 'center' or 'bottom'.")
    m.positions = m.positions + t
    return m, {"scale": scale, "translation": [float(x) for x in t], "pivot": pivot or "keep",
               "target_longest_m": target_longest, "units": "meters", "up_axis": "+Y"}


def _json_blob(ws: Workspace, obj) -> str:
    return ws.put_blob(canonical_json(obj), JSON_MIME)


def _report_from(ws: Workspace, rid: str) -> dict:
    return json.loads(ws.artifact(rid, "report"))


def _mesh_of(ws: Workspace, rid: str, role: str = "mesh") -> Mesh:
    return read_glb(ws.artifact(rid, role))


def slugify(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return (s or "asset")[:48]


def _commit_mesh_revision(ws: Workspace, asset_id: str, mesh: Mesh, *, source_kind: str, recipe: dict,
                          meta: dict, parents: list[str], extra: dict[str, tuple[bytes, str]] | None = None) -> str:
    glb = write_glb(mesh, extras={"meshmind_source_kind": source_kind})
    report = inspect(read_glb(glb))
    arts = {"mesh": ws.put_blob(glb, GLB_MIME), "report": _json_blob(ws, report)}
    for role, (data, mime) in (extra or {}).items():
        arts[role] = ws.put_blob(data, mime)
    meta = dict(meta, stats={"triangles": mesh.face_count, "topology": report["topology"]["classification"]})
    return ws.add_revision(asset_id, parents, canonical_hash(recipe), source_kind, meta, arts)


# --------------------------------------------------------------------------------------------- inputs


def create_asset(ws: Workspace, project_id: str, title: str) -> str:
    return ws.create_asset(project_id, title)


def import_glb(ws: Workspace, asset_id: str, data: bytes, *, rights: str = "owned", target_longest: float | None = None,
               pivot: str | None = None, filename: str = "upload.glb") -> str:
    if rights not in RIGHTS:
        raise InvalidInput("import.rights", f"Rights declaration must be one of {', '.join(RIGHTS)}.")
    mesh = read_glb(data)
    mesh, transform = normalize(mesh, target_longest, pivot)
    recipe = {"op": "import", "source_sha256": sha256(data), "transform": transform}
    meta = {"source": {"filename": re.sub(r"[^\w.\-]", "_", filename)[:80], "sha256": sha256(data), "bytes": len(data)},
            "transform": transform, "rights": rights, "ai_generated": False, "demo_asset": False}
    return _commit_mesh_revision(ws, asset_id, mesh, source_kind="import", recipe=recipe, meta=meta, parents=[],
                                 extra={"source": (data, GLB_MIME)})


def add_fixture(ws: Workspace, asset_id: str, name: str = "crate") -> str:
    builders = {"crate": fixtures.crate, "barrel": fixtures.barrel, "rock": fixtures.rock, **fixtures.DEFECT_FIXTURES}
    if name not in builders:
        raise InvalidInput("fixture.unknown", f"Unknown fixture. Choose from: {', '.join(builders)}.")
    mesh = builders[name]()
    recipe = {"op": "fixture", "name": name, "fixture_version": 1}
    meta = {"source": {"fixture": name}, "rights": "owned", "ai_generated": False, "demo_asset": True,
            "note": "Locally authored fixture. Not AI generation."}
    return _commit_mesh_revision(ws, asset_id, mesh, source_kind="fixture", recipe=recipe, meta=meta, parents=[])


# --------------------------------------------------------------------------------------------- job stages


def _stage_generate(ws: Workspace, asset_id: str, params: dict):
    adapter = params.get("adapter", "procedural")
    brief, seed = params.get("brief", ""), int(params.get("seed", 0))
    if adapter == "procedural":
        mesh, recipe = generate.procedural(brief, seed)
        rights = "procedural"
    elif adapter == "worker":
        url = params.get("worker_url")
        if not url:
            raise InvalidInput("worker.not_configured", "No worker URL. Set MESHMIND_WORKER_URL or pass --worker-url.")
        glb, recipe = generate.call_worker(url, brief, seed=seed)
        mesh = read_glb(glb)  # same bounded import path as uploads: a worker exit code is not evidence
        rights = "model-output"
    else:
        raise InvalidInput("generate.adapter", "Adapter must be 'procedural' or 'worker'.")
    meta = {"source": {"adapter": adapter, "brief": brief}, "rights": rights, "ai_generated": recipe["ai_generated"],
            "demo_asset": adapter == "procedural", "generator": recipe}
    glb = write_glb(mesh, extras={"meshmind_source_kind": adapter})
    return "generated", recipe, meta, [], {"mesh": (glb, GLB_MIME)}


def _stage_repair(ws: Workspace, asset_id: str, params: dict):
    parent = params["parent_revision"]
    mesh = _mesh_of(ws, parent)
    fixed, audit = repair(mesh)
    if not audit["accepted"]:
        raise QualityGateFailed("repair.rejected", audit["rejection"], detail={"audit": audit})
    parent_meta = ws.get_revision(parent)["meta"]
    recipe = {"op": "repair", "parent": parent, "algorithm": "conservative-v1"}
    meta = {"source": {"parent": parent}, "rights": parent_meta.get("rights"), "ai_generated": parent_meta.get("ai_generated"),
            "demo_asset": parent_meta.get("demo_asset"), "repair": {k: v for k, v in audit.items() if k not in ("before", "after")}}
    glb = write_glb(fixed)
    return "repair", recipe, meta, [parent], {"mesh": (glb, GLB_MIME), "repair_audit": (canonical_json(audit), JSON_MIME)}


def _stage_optimize(ws: Workspace, asset_id: str, params: dict):
    parent = params["parent_revision"]
    profile = load_profile(params.get("profile", "mobile-prop"))
    samples = int(params.get("samples", 2000))
    mesh = _mesh_of(ws, parent)
    out = build_lods(mesh, profile, samples=samples, seed=int(params.get("seed", 0)))
    report = out["report"]
    if not report["qualified"]:
        failing = [k for k, v in report["levels"].items() if v["status"] != "pass"]
        raise QualityGateFailed("quality.lod_failed", f"No candidate met the profile for: {', '.join(failing) or 'textures'}.",
                                detail={"report": report})
    parent_meta = ws.get_revision(parent)["meta"]
    arts = {}
    for level, m in out["meshes"].items():
        arts[level] = (write_glb(m, extras={"meshmind_lod": level}), GLB_MIME)
    arts["mesh"] = arts["lod0"]
    inspect_lod0 = inspect(out["meshes"]["lod0"])
    report_full = {"lod_report": report, "inspect_lod0": inspect_lod0,
                   "checks": checks.evaluate(report, inspect_lod0, parent_meta, profile)}
    arts["report"] = (canonical_json(report_full), JSON_MIME)
    arts.update(_previews(out["meshes"]))
    recipe = {"op": "optimize", "parent": parent, "profile_hash": report["profile_hash"], "samples": samples,
              "algorithm": "qem-halfedge-seamlock-v1"}
    meta = {"source": {"parent": parent}, "rights": parent_meta.get("rights"), "ai_generated": parent_meta.get("ai_generated"),
            "demo_asset": parent_meta.get("demo_asset"), "profile": profile, "transform": parent_meta.get("transform")}
    return "lod", recipe, meta, [parent], arts


def _previews(lods: dict[str, Mesh]) -> dict[str, tuple[bytes, str]]:
    """Turntable of LOD0 and a same-camera LOD comparison, rendered by the built-in rasterizer."""
    order = [lv for lv in ("lod0", "lod1", "lod2") if lv in lods]
    cam = render.shared_camera([lods[lv] for lv in order], yaw=35.0, pitch=20.0)
    tiles = [render.render(lods[lv], cam, size=256) for lv in order]
    lod_sheet = render.sheet(tiles, [f"{lv.upper()}  {lods[lv].face_count} tris" for lv in order], cols=len(order))
    turn = render.sheet(render.turntable(lods["lod0"], frames=8, size=160), cols=4)
    return {"preview_lods": (render.png(lod_sheet), PNG_MIME), "preview_turntable": (render.png(turn), PNG_MIME)}


def _inherit(meta: dict) -> dict:
    return {k: meta.get(k) for k in ("rights", "ai_generated", "demo_asset", "transform")}


def _stage_concept(ws: Workspace, asset_id: str, params: dict):
    brief = str(params.get("brief", ""))
    seeds = [int(x) for x in params.get("seeds", [0, 1, 2, 3])]
    style = styles.get(ws, params["style"]) if params.get("style") else None
    model = params.get("model", "reference-procedural")
    if model != "reference-procedural":
        prof = registry.get_profile(model, ws)
        if prof["stage"] != "concept":
            raise InvalidInput("concept.wrong_stage", f"Model profile '{model}' is not a concept model.")
        registry.admit(prof, cache_dir=params.get("model_cache"), worker_url=params.get("worker_url"))
        raise WorkerUnavailable("concept.no_adapter", "This build has no diffusion adapter wired; use a worker.")
    out = concepts.concepts(brief, seeds, style=style)
    arts = {f"concept_{i}": (png, PNG_MIME) for i, png in enumerate(out["images"])}
    tiles = [Image.open(io.BytesIO(p)) for p in out["images"]]
    arts["concept_sheet"] = (render.png(render.sheet(tiles, [f"seed {s}" for s in seeds], cols=len(tiles))), PNG_MIME)
    record = dict(out["record"], style=None if style is None else {k: style[k] for k in ("id", "name", "version", "preset_hash")})
    arts["report"] = (canonical_json(record), JSON_MIME)
    recipe = {"op": "concept", "brief": brief, "seeds": seeds, "prompt": record["prompt"],
              "style_hash": None if style is None else style["preset_hash"], "model": model}
    meta = {"source": {"brief": brief}, "rights": "procedural", "ai_generated": False, "demo_asset": True,
            "concept": {"count": len(seeds), "seeds": seeds, "prompt_template": concepts.PROMPT_TEMPLATE_VERSION}}
    return "concept", recipe, meta, [], arts


def _reconstruct_brief(cond_meta: dict) -> str:
    brief = (cond_meta.get("conditioning") or {}).get("brief") or ""
    if not brief:
        raise InvalidInput("reconstruct.no_brief", "This conditioning revision has no brief for the reference model.")
    return brief


def _stage_reconstruct(ws: Workspace, asset_id: str, params: dict):
    parent = params["parent_revision"]
    prev = ws.get_revision(parent)
    if prev["source_kind"] != "conditioning":
        raise InvalidInput("reconstruct.needs_conditioning",
                           "Reconstruct from a conditioning revision (select a concept or upload an image).")
    image = ws.artifact(parent, "image")
    profile = registry.get_profile(params.get("model", "reference-procedural"), ws)
    if profile["stage"] != "image_to_3d":
        raise InvalidInput("reconstruct.wrong_stage", f"Model profile '{profile['id']}' is not an image-to-3D model.")
    url = params.get("worker_url")
    admission = registry.admit(profile, cache_dir=params.get("model_cache"), worker_url=url)
    seed = int(params.get("seed", 0))
    brief = _reconstruct_brief(prev["meta"])
    device_token = None
    if admission.get("device"):
        device_token = registry.reserve_device(ws, admission["device"], params.get("_job_id", "inline"))
    try:
        if url:
            glb, recipe = generate.call_worker(url, brief, image_png=image, seed=seed)
            if recipe["model"] != profile["model"]:
                raise Conflict("worker.model_mismatch",
                               f"The worker reports model '{recipe['model']}', not the admitted '{profile['model']}'.")
            mesh = read_glb(glb)
        elif profile["id"] == "reference-procedural":
            mesh, recipe = concepts.reconstruct_reference(brief, image, seed)
        else:
            raise WorkerUnavailable("worker.not_configured", "This model runs on a GPU worker; pass worker_url.")
    finally:
        if device_token:
            registry.release_device(ws, admission["device"], device_token)
    recipe = dict(recipe, model_profile=profile["id"], model_revision=profile["model_revision"],
                  conditioning=prev["recipe_hash"])
    meta = {"source": {"parent": parent, "model_profile": profile["id"]}, "rights": "model-output",
            "ai_generated": bool(profile["ai_generated"]), "demo_asset": profile["id"] == "reference-procedural",
            "generator": recipe, "admission": {k: admission[k] for k in ("profile", "device", "ai_generated")}}
    glb = write_glb(mesh, extras={"meshmind_source_kind": "reconstruct"})
    return "reconstruct", {"op": "reconstruct", **recipe}, meta, [parent], {"mesh": (glb, GLB_MIME)}


def _mesh_parent(ws: Workspace, parent: str) -> tuple[Mesh, dict]:
    rev = ws.get_revision(parent)
    if "mesh" not in rev["artifacts"]:
        raise InvalidInput("stage.needs_mesh", "That revision has no mesh.")
    return _mesh_of(ws, parent), rev["meta"]


def _stage_material_edit(ws: Workspace, asset_id: str, params: dict):
    parent = params["parent_revision"]
    mesh, pmeta = _mesh_parent(ws, parent)
    edited, audit = materials.edit(mesh, params.get("edits") or {})
    recipe = {"op": "material_edit", "parent": parent, "edits": params.get("edits")}
    meta = dict(_inherit(pmeta), source={"parent": parent}, material_edit=audit)
    return "material_edit", recipe, meta, [parent], {"mesh": (write_glb(edited), GLB_MIME),
                                                      "material_audit": (canonical_json(audit), JSON_MIME)}


def _stage_style_variant(ws: Workspace, asset_id: str, params: dict):
    parent = params["parent_revision"]
    mesh, pmeta = _mesh_parent(ws, parent)
    style = styles.get(ws, str(params.get("style", "neutral")))
    out = styles.apply_to_mesh(mesh, style)
    ref = {k: style[k] for k in ("id", "name", "version", "preset_hash")}
    recipe = {"op": "style_variant", "parent": parent, "style": ref}
    meta = dict(_inherit(pmeta), source={"parent": parent}, style=ref)
    return "variant", recipe, meta, [parent], {"mesh": (write_glb(out), GLB_MIME)}


STAGES = {"generate": _stage_generate, "repair": _stage_repair, "optimize": _stage_optimize,
          "concept": _stage_concept, "reconstruct": _stage_reconstruct, "material_edit": _stage_material_edit,
          "style_variant": _stage_style_variant}


def run_job(ws: Workspace, job_id: str, *, on_event=None) -> dict:
    """In-process worker: claim, run, store blobs, verify, then fenced publish."""
    job = jobs.get_job(ws, job_id)
    token, attempt = jobs.claim(ws, job_id)
    job = jobs.get_job(ws, job_id)  # claim may have injected the parent's result revision
    note = on_event or (lambda *_: None)
    note(job_id, "LEASED", attempt)
    try:
        jobs.transition(ws, job_id, token, "RUNNING")
        note(job_id, "RUNNING", attempt)
        if job["stage"] not in STAGES:
            raise InvalidInput("job.stage", f"Unknown stage '{job['stage']}'.")
        kind, recipe, meta, parents, arts = STAGES[job["stage"]](ws, job["asset_id"], dict(job["params"], _job_id=job_id))
        jobs.heartbeat(ws, job_id, token)
        digests = {role: ws.put_blob(data, mime) for role, (data, mime) in arts.items()}  # durable, not yet referenced
        jobs.transition(ws, job_id, token, "VERIFYING")
        note(job_id, "VERIFYING", attempt)
        for role, (data, mime) in arts.items():
            if mime == GLB_MIME:
                v = validate_glb(data)
                if not v["valid"]:
                    raise QualityGateFailed("verify.invalid_glb", f"Stage output '{role}' failed GLB validation.", detail=v)
        if "report" not in digests:
            report = inspect(read_glb(arts["mesh"][0]))
            digests["report"] = _json_blob(ws, report)
        if kind != "lod" and "mesh" in arts:
            meta = dict(meta, stats={"triangles": read_glb(arts["mesh"][0]).face_count})
        rid = jobs.publish(ws, job_id, token, parent_ids=parents, recipe_hash=canonical_hash(recipe),
                           source_kind=kind, meta=meta, artifacts=digests)
        note(job_id, "SUCCEEDED", attempt)
    except MeshMindError as e:
        state = jobs.fail(ws, job_id, token, e)
        note(job_id, state, attempt)
        if state == "QUEUED":  # retryable and budget left: run again
            return run_job(ws, job_id, on_event=on_event)
        out = jobs.get_job(ws, job_id)
        out["error"] = e.to_dict()
        out["exit_code"] = e.exit_code
        return out
    except Exception as e:  # unexpected: record a typed internal failure, never a success
        err = MeshMindError("internal.error", f"Internal error in stage: {type(e).__name__}")
        jobs.fail(ws, job_id, token, err)
        raise
    return jobs.get_job(ws, job_id) | {"result_revision": rid}


def preflight(ws: Workspace, stage: str, params: dict) -> dict | None:
    """Refuse work that cannot run *before* a job is queued (plan C03: admission before dispatch)."""
    if stage not in STAGES:
        raise InvalidInput("job.stage", f"Unknown stage '{stage}'. Stages: {', '.join(STAGES)}.")
    if params.get("executor", "local") not in ("local", "remote"):
        raise InvalidInput("job.executor", "executor must be 'local' or 'remote'.")
    if params.get("executor") == "remote" and stage not in REMOTE_STAGES:
        raise InvalidInput("job.executor", f"Only {', '.join(REMOTE_STAGES)} can run on a remote worker.")
    if stage == "reconstruct":
        prof = registry.get_profile(params.get("model", "reference-procedural"), ws)
        url = "pull" if params.get("executor") == "remote" else params.get("worker_url")
        return registry.admit(prof, cache_dir=params.get("model_cache"), worker_url=url)
    if stage == "concept" and params.get("model", "reference-procedural") != "reference-procedural":
        prof = registry.get_profile(params["model"], ws)
        return registry.admit(prof, cache_dir=params.get("model_cache"), worker_url=params.get("worker_url"))
    if stage == "style_variant" and params.get("style"):
        styles.get(ws, str(params["style"]))
    return None


def submit_and_run(ws: Workspace, asset_id: str, stage: str, params: dict, idempotency_key: str | None = None,
                   on_event=None) -> dict:
    preflight(ws, stage, params)
    job = jobs.create_job(ws, asset_id, stage, params, idempotency_key)
    if job["state"] != "QUEUED" or params.get("executor") == "remote":
        return job
    return run_job(ws, job["id"], on_event=on_event)


# --------------------------------------------------------------------------------------------- review and export


def checks_of(ws: Workspace, revision_id: str) -> dict | None:
    rev = ws.get_revision(revision_id)
    if rev["source_kind"] != "lod":
        return None
    return _report_from(ws, revision_id).get("checks")


def review(ws: Workspace, revision_id: str, decision: str, reviewer: str = "local-operator", note: str = "",
           report_hash: str | None = None, override: bool = False) -> str:
    """Bind a human decision to the exact report. Approving an unqualified revision needs an explicit
    override and a written reason; the bundle then says so."""
    rev = ws.get_revision(revision_id)
    if rev["source_kind"] != "lod":
        raise InvalidInput("review.not_lod", "Only an optimized (LOD) revision can be reviewed for export.")
    chk = checks_of(ws, revision_id) or {}
    if chk.get("registry_hash") not in (None, checks.registry_hash()):
        raise Conflict("review.stale_checks", "The checks were made with a different check registry; optimize again.")
    if decision == "approve" and not chk.get("qualified", True):
        if not override:
            raise Conflict("review.unqualified", "Hard checks are not all passing: "
                           + ", ".join(chk.get("hard_blockers", [])) + ". Approve with an override and a reason, or fix it.",
                           detail={"hard_blockers": chk.get("hard_blockers")})
        if len(note.strip()) < 10:
            raise InvalidInput("review.override_reason", "An override needs a written reason (at least 10 characters).")
    return ws.add_review(revision_id, decision, report_hash or rev["artifacts"]["report"], reviewer, note,
                         override=bool(override and decision == "approve"))


def _ancestors(ws: Workspace, rid: str) -> list[dict]:
    out, stack, seen = [], [rid], set()
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        rev = ws.get_revision(r)
        out.append({"revision_id": r, "source_kind": rev["source_kind"], "recipe_hash": rev["recipe_hash"]})
        stack.extend(rev["parent_ids"])
    return out


def _zip_bytes(files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    return buf.getvalue()


def export(ws: Workspace, revision_id: str) -> dict:
    rev = ws.get_revision(revision_id)
    if rev["source_kind"] != "lod":
        raise InvalidInput("export.not_lod", "Export needs an optimized (LOD) revision.")
    if not rev["reviews"]:
        raise Conflict("export.not_approved", "This revision has no review yet. Approve it first.")
    last = rev["reviews"][-1]
    if last["decision"] != "approve":
        raise Conflict("export.rejected", "The latest review rejected this revision.")
    if last["report_hash"] != rev["artifacts"]["report"]:
        raise Conflict("export.stale_review", "The approval was for a different report.")
    chk0 = checks_of(ws, revision_id) or {}
    if not chk0.get("qualified", True) and not last.get("override"):
        raise Conflict("export.unqualified", "Hard checks failed and the approval has no override.")
    asset = ws.get_asset(rev["asset_id"])
    profile = rev["meta"]["profile"]
    report = _report_from(ws, revision_id)["lod_report"]
    slug = slugify(asset["title"])
    files, entries = [], {}
    for level in ("lod0", "lod1", "lod2"):
        data = ws.artifact(revision_id, level)
        name = f"{slug}_{level}.glb"
        files.append((name, data))
        entries[level] = {"name": name, "sha256": sha256(data), "bytes": len(data), "media_type": GLB_MIME,
                          "triangles": report["levels"][level]["selected"]["triangles"]}
    for role in ("preview_lods", "preview_turntable"):
        if role in rev["artifacts"]:
            data = ws.artifact(revision_id, role)
            name = f"{slug}_{role}.png"
            files.append((name, data))
            entries[role] = {"name": name, "sha256": sha256(data), "bytes": len(data), "media_type": PNG_MIME}
    qreport = ws.artifact(revision_id, "report")
    chk = json.loads(qreport).get("checks") or {}
    files.append(("quality_report.json", qreport))
    entries["quality_report"] = {"name": "quality_report.json", "sha256": sha256(qreport), "bytes": len(qreport),
                                 "media_type": JSON_MIME}
    manifest = {
        "schema_version": 1,
        "generator": f"MeshMind {__version__}",
        "asset": {"id": asset["id"], "title": asset["title"], "slug": slug},
        "revision_id": revision_id,
        "lineage": _ancestors(ws, revision_id),
        "rights_declaration": rev["meta"].get("rights"),
        "ai_generated": bool(rev["meta"].get("ai_generated")),
        "demo_asset": bool(rev["meta"].get("demo_asset")),
        "frame": {"units": "meters", "up_axis": "+Y", "handedness": "right", "transform": rev["meta"].get("transform")},
        "profile": {"id": profile.get("id"), "hash": profile_hash(profile), "lod_budgets": profile["lod_budgets"]},
        "files": entries,
        "metrics": {lvl: report["levels"][lvl]["selected"] for lvl in ("lod0", "lod1", "lod2")},
        "review": {"id": last["id"], "reviewer": last["reviewer"], "decision": last["decision"],
                   "report_hash": last["report_hash"], "at": last["created_at"], "override": bool(last.get("override"))},
        "qualification": "qualified" if chk.get("qualified", True) else "override",
        "checks": {"registry_version": chk.get("registry_version"), "registry_hash": chk.get("registry_hash"),
                   "summary": chk.get("summary"), "hard_blockers": chk.get("hard_blockers", [])},
        "engine_imports": {"blender": "not_run", "godot": "not_run",
                           "note": "Run `meshmind engine-check` (Blender/Godot) to record real imports."},
        "lod_packaging": "Separate core GLB per level; no glTF LOD extension assumed.",
    }
    mbytes = canonical_json(manifest)
    files.append(("manifest.json", mbytes))
    bundle = _zip_bytes(files)
    verification = verify_bundle(bundle)
    bsha = ws.put_blob(bundle, ZIP_MIME)
    state = "verified" if verification["ok"] else "failed"
    eid = ws.add_export(revision_id, manifest["profile"]["hash"], sha256(mbytes), bsha, state, verification)
    if not verification["ok"]:
        raise QualityGateFailed("export.verify_failed", "The bundle failed independent verification.", detail=verification)
    return {"export_id": eid, "bundle_sha256": bsha, "manifest_sha256": sha256(mbytes), "verification": verification,
            "filename": f"{slug}_meshmind_bundle.zip"}


def _safe_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,120}", name)) and ".." not in name


def verify_bundle(bundle: bytes) -> dict:
    """Independent check of an export bundle: safe entries, digests, GLB structure, budgets, shared frame."""
    checks: list[dict] = []
    try:
        return _verify_bundle(bundle, checks)
    except (zipfile.BadZipFile, zlib.error, EOFError, KeyError, TypeError, ValueError) as e:
        checks.append({"check": "bundle_readable", "ok": False, "detail": f"{type(e).__name__}: {e}"[:200]})
        return {"ok": False, "checks": checks}


def _verify_bundle(bundle: bytes, checks: list[dict]) -> dict:

    def check(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    try:
        z = zipfile.ZipFile(io.BytesIO(bundle))
    except zipfile.BadZipFile:
        check("zip_readable", False, "Not a ZIP file.")
        return {"ok": False, "checks": checks}
    infos = z.infolist()
    check("entry_count", len(infos) <= MAX_BUNDLE_ENTRIES, f"{len(infos)} entries")
    total = sum(i.file_size for i in infos)
    check("total_size", total <= MAX_BUNDLE_BYTES, f"{total} bytes uncompressed")
    names = [i.filename for i in infos]
    check("safe_names", all(_safe_name(n) for n in names), "no paths, traversal or odd characters")
    check("unique_names", len({n.lower() for n in names}) == len(names), "case-insensitive")
    check("no_symlinks", all(((i.external_attr >> 16) & 0o170000) != 0o120000 for i in infos))
    if not all(c["ok"] for c in checks):
        return {"ok": False, "checks": checks}
    if not check("manifest_present", "manifest.json" in names):
        return {"ok": False, "checks": checks}
    try:
        manifest = json.loads(z.read("manifest.json"))
    except json.JSONDecodeError:
        check("manifest_json", False)
        return {"ok": False, "checks": checks}
    files = manifest.get("files", {})
    listed = {e["name"] for e in files.values()} | {"manifest.json"}
    check("no_unlisted_files", set(names) == listed, ", ".join(sorted(set(names) ^ listed)))
    bounds = {}
    for role, e in files.items():
        if e["name"] not in names:
            check(f"{role}_present", False)
            continue
        data = z.read(e["name"])
        check(f"{role}_digest", sha256(data) == e["sha256"] and len(data) == e["bytes"], e["name"])
        if e["media_type"] == PNG_MIME:
            check(f"{role}_png", data[:8] == b"\x89PNG\r\n\x1a\n", e["name"])
        if e["media_type"] == GLB_MIME:
            v = validate_glb(data)
            check(f"{role}_glb_valid", v["valid"], "; ".join(i["code"] for i in v["issues"]) or "glTF 2.0 core")
            if v["valid"]:
                tri = v["info"]["triangles"]
                budget = manifest["profile"]["lod_budgets"].get(role)
                check(f"{role}_triangles", tri == e.get("triangles") and (budget is None or tri <= budget),
                      f"{tri} triangles, budget {budget}")
                check(f"{role}_textured_with_uv", (not v["info"]["textured"]) or v["info"]["has_uv"])
                m = read_glb(data)
                lo, hi = m.bounds()
                bounds[role] = (lo, hi)
    if len(bounds) >= 2:
        ref_lo, ref_hi = bounds.get("lod0", next(iter(bounds.values())))
        diag = float(np.linalg.norm(ref_hi - ref_lo)) or 1.0
        same = all(float(np.abs(lo - ref_lo).max()) <= 0.02 * diag and float(np.abs(hi - ref_hi).max()) <= 0.02 * diag
                   for lo, hi in bounds.values())
        check("shared_frame_and_pivot", same, "all LODs share bounds within 2% of the diagonal")
    qual = manifest.get("qualification", "qualified")
    blockers = (manifest.get("checks") or {}).get("hard_blockers") or []
    check("qualification_consistent", (qual == "qualified" and not blockers) or
          (qual == "override" and bool(blockers) and bool(manifest.get("review", {}).get("override"))),
          f"{qual}; hard blockers: {', '.join(blockers) or 'none'}")
    rv = manifest.get("review", {})
    check("approved_review_bound",
          rv.get("decision") == "approve" and files.get("quality_report", {}).get("sha256") == rv.get("report_hash"),
          "approval is bound to the exact quality report in this bundle")
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "verified_at": time.time()}


def doctor() -> dict:
    import platform
    import shutil

    import PIL

    return {
        "meshmind": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "blender": shutil.which("blender") or "not found (optional: engine import check)",
        "godot": shutil.which("godot") or shutil.which("godot4") or "not found (optional: engine import check)",
        "gpu_devices": registry.probe_gpus() or "none found (GPU profiles will be refused, never emulated)",
        "model_profiles": {pid: ("ready" if registry.readiness(p, worker_url=None)["ready"] else "blocked")
                           for pid, p in registry.load_profiles().items()},
        "gpu_worker": "not configured (procedural stand-in active)",
        "network": "none used; worker calls only go to an address you configure",
    }


# --------------------------------------------------------------------------------------------- conditioning


def _commit_conditioning(ws: Workspace, asset_id: str, source_png: bytes, *, brief: str, origin: dict, rights: str,
                         ai_generated: bool, parents: list[str], size: int = 512, crop=None) -> str:
    conditioned, record = images.condition(source_png, size=size, crop=crop)
    record = dict(record, brief=brief, origin=origin)
    recipe = {"op": "condition", "source_sha256": sha256(source_png), "conditioning_version": images.CONDITIONING_VERSION,
              "size": size, "crop": list(crop) if crop else None, "brief": brief}
    meta = {"source": origin, "rights": rights, "ai_generated": ai_generated, "demo_asset": rights == "procedural",
            "conditioning": {"brief": brief, "size": size, "version": images.CONDITIONING_VERSION}}
    arts = {"image": ws.put_blob(conditioned, PNG_MIME), "source_image": ws.put_blob(source_png, PNG_MIME),
            "report": _json_blob(ws, record)}
    return ws.add_revision(asset_id, parents, canonical_hash(recipe), "conditioning", meta, arts)


def select_concept(ws: Workspace, concept_revision: str, index: int, *, size: int = 512) -> str:
    """The human selection gate: one chosen concept becomes the conditioning input for reconstruction."""
    rev = ws.get_revision(concept_revision)
    if rev["source_kind"] != "concept":
        raise InvalidInput("select.not_concept", "That revision is not a concept set.")
    role = f"concept_{int(index)}"
    if role not in rev["artifacts"]:
        raise InvalidInput("select.index", f"Pick a concept between 0 and {rev['meta']['concept']['count'] - 1}.")
    record = _report_from(ws, concept_revision)
    seed = rev["meta"]["concept"]["seeds"][int(index)]
    return _commit_conditioning(ws, rev["asset_id"], ws.artifact(concept_revision, role), brief=record["prompt"]["brief"],
                                origin={"concept_revision": concept_revision, "index": int(index), "seed": seed},
                                rights="procedural", ai_generated=False, parents=[concept_revision], size=size)


def import_reference_image(ws: Workspace, asset_id: str, data: bytes, *, brief: str, rights: str = "owned",
                           size: int = 512, crop=None, filename: str = "reference.png") -> str:
    if rights not in RIGHTS:
        raise InvalidInput("import.rights", f"Rights declaration must be one of {', '.join(RIGHTS)}.")
    if not brief.strip():
        raise InvalidInput("image.brief", "Say in a few words what the object is (the reference model needs it).")
    clean, rec = images.ingest(data)
    origin = {"upload": re.sub(r"[^\w.\-]", "_", filename)[:80], "sha256": sha256(data), "ingest": rec}
    return _commit_conditioning(ws, asset_id, clean, brief=brief.strip()[:generate.MAX_BRIEF], origin=origin,
                                rights=rights, ai_generated=False, parents=[], size=size, crop=crop)


# --------------------------------------------------------------------------------------------- views


def render_revision(ws: Workspace, rid: str, *, role: str = "mesh", mode: str = "shaded", yaw: float = 35.0,
                    pitch: float = 20.0, size: int = 384, wireframe: bool = False) -> bytes:
    mesh = _mesh_of(ws, rid, role)
    cam = render.shared_camera([mesh], yaw=yaw, pitch=pitch)
    return render.png(render.render(mesh, cam, size=size, mode=mode, wireframe=wireframe))


def compare(ws: Workspace, refs: list[tuple[str, str]], *, mode: str = "shaded", size: int = 256,
            yaw: float = 35.0, pitch: float = 20.0) -> bytes:
    """Side-by-side renders from one shared camera, so differences are real and not framing."""
    if not 2 <= len(refs) <= 6:
        raise InvalidInput("compare.count", "Compare 2 to 6 meshes.")
    meshes = [_mesh_of(ws, rid, role) for rid, role in refs]
    cam = render.shared_camera(meshes, yaw=yaw, pitch=pitch)
    tiles = [render.render(m, cam, size=size, mode=mode) for m in meshes]
    labels = [f"{rid[-6:]} {role} {m.face_count} tris" for (rid, role), m in zip(refs, meshes, strict=False)]
    return render.png(render.sheet(tiles, labels, cols=len(tiles)))


def uv_layout_png(ws: Workspace, rid: str, role: str = "mesh", size: int = 512) -> bytes:
    return render.png(render.uv_layout(_mesh_of(ws, rid, role), size=size))


def turntable_png(ws: Workspace, rid: str, role: str = "mesh", frames: int = 8, size: int = 192) -> bytes:
    return render.png(render.sheet(render.turntable(_mesh_of(ws, rid, role), frames=frames, size=size), cols=4))


# --------------------------------------------------------------------------------------------- pipelines


def pipeline(ws: Workspace, asset_id: str, stages: list[dict], *, on_event=None) -> list[dict]:
    """Chain stages with explicit job dependencies. Each later job reads its parent's result revision."""
    if not stages or len(stages) > 8:
        raise InvalidInput("pipeline.stages", "A pipeline has 1 to 8 stages.")
    created, prev = [], None
    for st in stages:
        stage, params = st.get("stage"), dict(st.get("params") or {})
        if stage not in STAGES:
            raise InvalidInput("pipeline.stage", f"Unknown stage '{stage}'.")
        if prev is None and stage not in ("generate", "concept") and "parent_revision" not in params:
            active = ws.get_asset(asset_id)["active_revision"]
            if not active:
                raise InvalidInput("pipeline.no_input", "The asset has no revision to start from.")
            params["parent_revision"] = active
        created.append(jobs.create_job(ws, asset_id, stage, params, depends_on=prev))
        prev = created[-1]["id"]
    results = []
    for job in created:
        current = jobs.get_job(ws, job["id"])
        if current["state"] != "QUEUED":
            results.append(current)
            continue
        try:
            results.append(run_job(ws, job["id"], on_event=on_event))
        except Conflict as e:  # parent failed: this and later jobs are cancelled
            results.append(jobs.get_job(ws, job["id"]) | {"error": e.to_dict()})
    return results


# --------------------------------------------------------------------------------------------- remote worker protocol

REMOTE_STAGES = ("reconstruct", "generate")


def claim_remote(ws: Workspace, stages: tuple[str, ...] = REMOTE_STAGES, lease_seconds: float = jobs.LEASE_SECONDS) -> dict | None:
    """A pull-mode GPU worker asks for the oldest queued remote job. Returns None when there is nothing to do."""
    con = ws.connect()
    try:
        rows = con.execute("SELECT id, stage, params FROM job WHERE state='QUEUED' ORDER BY created_at").fetchall()
    finally:
        con.close()
    for row in rows:
        params = json.loads(row["params"])
        if row["stage"] not in stages or params.get("executor") != "remote":
            continue
        try:
            token, attempt = jobs.claim(ws, row["id"], lease_seconds=lease_seconds)
        except Conflict:
            continue  # someone else got it, or its parent is not ready
        jobs.transition(ws, row["id"], token, "RUNNING", lease_seconds=lease_seconds)
        job = jobs.get_job(ws, row["id"])
        p = job["params"]
        inputs = {"brief": p.get("brief", ""), "seed": int(p.get("seed", 0)), "model": p.get("model")}
        if job["stage"] == "reconstruct":
            prev = ws.get_revision(p["parent_revision"])
            inputs["brief"] = _reconstruct_brief(prev["meta"])
            inputs["image_png_b64"] = base64.b64encode(ws.artifact(p["parent_revision"], "image")).decode("ascii")
        return {"job_id": job["id"], "stage": job["stage"], "attempt": attempt, "lease_token": token,
                "lease_seconds": lease_seconds, "inputs": inputs}
    return None


def complete_remote(ws: Workspace, job_id: str, token: str, glb: bytes, *, model: str, model_revision: str,
                    ai_generated: bool) -> dict:
    """Bounded import + validation of a worker's GLB, then the same fenced publish as a local job."""
    job = jobs.get_job(ws, job_id)
    try:
        jobs.transition(ws, job_id, token, "VERIFYING")
        v = validate_glb(glb)
        if not v["valid"]:
            raise QualityGateFailed("verify.invalid_glb", "The worker's GLB failed validation.", detail=v)
        mesh = read_glb(glb)
        p = job["params"]
        parents: list[str] = []
        meta: dict = {"rights": "model-output", "ai_generated": bool(ai_generated), "demo_asset": False}
        if job["stage"] == "reconstruct":
            prof = registry.get_profile(p.get("model", "reference-procedural"), ws)
            if model != prof["model"]:
                raise Conflict("worker.model_mismatch", f"Worker reports '{model}', not the admitted '{prof['model']}'.")
            parents = [p["parent_revision"]]
            meta["source"] = {"parent": p["parent_revision"], "model_profile": prof["id"]}
            if not prof["ai_generated"] and ai_generated:
                meta["ai_generated"] = True
        else:
            meta["source"] = {"adapter": "remote-worker", "brief": p.get("brief", "")}
        recipe = {"op": job["stage"], "remote": True, "model": model[:120], "model_revision": model_revision[:120],
                  "glb_sha256": sha256(glb), "params": {k: v for k, v in p.items() if not k.startswith("_")}}
        meta["generator"] = recipe
        meta["stats"] = {"triangles": mesh.face_count}
        out = write_glb(mesh, extras={"meshmind_source_kind": f"remote-{job['stage']}"})
        digests = {"mesh": ws.put_blob(out, GLB_MIME), "source": ws.put_blob(glb, GLB_MIME),
                   "report": _json_blob(ws, inspect(mesh))}
        rid = jobs.publish(ws, job_id, token, parent_ids=parents, recipe_hash=canonical_hash(recipe),
                           source_kind=job["stage"] if job["stage"] == "reconstruct" else "generated",
                           meta=meta, artifacts=digests)
    except MeshMindError as e:
        state = jobs.fail(ws, job_id, token, e)
        if e.code in ("job.stale_attempt", "job.lease_expired", "job.cancelled", "job.bad_state"):
            raise
        return jobs.get_job(ws, job_id) | {"error": e.to_dict(), "state": state}
    return jobs.get_job(ws, job_id) | {"result_revision": rid}


def fail_remote(ws: Workspace, job_id: str, token: str, code: str, message: str, retryable: bool) -> dict:
    err = WorkerUnavailable("worker." + re.sub(r"[^a-z0-9_.]", "_", code.lower())[:40], message[:300], retryable=retryable)
    state = jobs.fail(ws, job_id, token, err)
    return jobs.get_job(ws, job_id) | {"fail_state": state}
