"""Local studio API (FastAPI). Loopback only; every mutating request needs the per-process token.

The token is printed at start-up and embedded in the studio page served from the same origin. Requests from
any other browser origin, and requests whose Host header is not loopback, are refused.
"""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import os
import secrets
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from importlib import resources

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__, jobs, materials, ops, registry, service, styles
from .errors import InvalidInput, MeshMindError, NotFound
from .glb import read_glb
from .store import Workspace

MAX_UPLOAD = 64 * 1024 * 1024
MESH_ROLES = ("mesh", "lod0", "lod1", "lod2", "source")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
STATIC_FILES = ("app.js", "style.css", "viewer.js", "api.js", "panels.js")
PNG_ROLES = ("concept_0", "concept_1", "concept_2", "concept_3", "concept_sheet", "image", "source_image",
             "preview_lods", "preview_turntable")


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    profile: str = "lowpoly-prop"


class AssetIn(BaseModel):
    project_id: str
    title: str = Field(min_length=1, max_length=120)
    fixture: str | None = None


class JobIn(BaseModel):
    asset_id: str
    stage: str
    params: dict = Field(default_factory=dict)


class ReviewIn(BaseModel):
    revision_id: str
    decision: str
    note: str = Field(default="", max_length=2000)
    report_hash: str | None = None
    override: bool = False


class ExportIn(BaseModel):
    revision_id: str


class SelectIn(BaseModel):
    index: int = Field(ge=0, le=3)
    size: int = 512


class RenameIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class ArchiveIn(BaseModel):
    archived: bool = True


class RestoreIn(BaseModel):
    revision_id: str
    expected_version: int
    reason: str = Field(default="restore", max_length=40)


class StyleIn(BaseModel):
    name: str
    body: dict = Field(default_factory=dict)


class PipelineIn(BaseModel):
    asset_id: str
    stages: list[dict] = Field(min_length=1, max_length=8)


class WorkerClaimIn(BaseModel):
    stages: list[str] = Field(default_factory=lambda: list(service.REMOTE_STAGES))


class WorkerTokenIn(BaseModel):
    lease_token: str


class WorkerFailIn(BaseModel):
    lease_token: str
    code: str = Field(default="error", max_length=40)
    message: str = Field(default="worker error", max_length=300)
    retryable: bool = False


def _hostname(netloc: str) -> str:
    netloc = netloc.strip().lower()
    if netloc.startswith("["):
        return netloc.split("]", 1)[0] + "]"
    return netloc.rsplit(":", 1)[0] if netloc.count(":") == 1 else netloc


def _err(e: MeshMindError, cid: str) -> JSONResponse:
    return JSONResponse(dict(e.to_dict(), correlation_id=cid), status_code=e.http_status)


def create_app(workspace: str | Workspace, token: str | None = None, worker_token: str | None = None) -> FastAPI:
    ws = workspace if isinstance(workspace, Workspace) else Workspace.open(workspace)
    token = token or secrets.token_urlsafe(24)
    worker_token = worker_token or os.environ.get("MESHMIND_WORKER_TOKEN") or None
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meshmind-job")
    lock = threading.Lock()
    app = FastAPI(title="MeshMind local studio", version=__version__, docs_url=None, redoc_url=None)
    app.state.token = token
    app.state.worker_token = worker_token
    app.state.ws = ws
    app.state.pool = pool

    @app.middleware("http")
    async def guard(request: Request, call_next):
        cid = uuid.uuid4().hex[:12]
        if _hostname(request.headers.get("host", "")) not in LOOPBACK_HOSTS:
            return _err(InvalidInput("http.host", "Host header must be loopback."), cid)
        origin = request.headers.get("origin")
        if origin is not None:
            if _hostname(origin.split("://", 1)[-1]) not in LOOPBACK_HOSTS:
                return _err(InvalidInput("http.origin", "Cross-origin requests are not accepted."), cid)
        if request.url.path.startswith("/v1/worker/"):
            supplied = request.headers.get("x-meshmind-worker-token", "")
            if not worker_token or not secrets.compare_digest(supplied, worker_token):
                return JSONResponse({"code": "auth.worker_token", "safe_message": "Worker endpoints need the worker token.",
                                     "retryable": False, "correlation_id": cid}, status_code=401)
        elif request.method not in ("GET", "HEAD", "OPTIONS"):
            supplied = request.headers.get("x-meshmind-token", "")
            if not secrets.compare_digest(supplied, token):
                return JSONResponse({"code": "auth.token", "safe_message": "Missing or wrong session token.",
                                     "retryable": False, "correlation_id": cid}, status_code=401)
        try:
            resp = await call_next(request)
        except MeshMindError as e:
            return _err(e, cid)
        resp.headers["X-Correlation-Id"] = cid
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self'"
        return resp

    @app.exception_handler(MeshMindError)
    async def on_error(request: Request, e: MeshMindError):
        return _err(e, request.headers.get("x-correlation-id", uuid.uuid4().hex[:12]))

    # ------------------------------------------------------------------ studio page
    @app.get("/", response_class=HTMLResponse)
    def index():
        html = resources.files("meshmind").joinpath("static/index.html").read_text(encoding="utf-8")
        return html.replace("__MESHMIND_TOKEN__", token)

    @app.get("/static/{name}")
    def static(name: str):
        if name not in STATIC_FILES:
            raise NotFound("static.not_found", "No such file.")
        data = resources.files("meshmind").joinpath(f"static/{name}").read_bytes()
        return Response(data, media_type="text/javascript" if name.endswith(".js") else "text/css",
                        headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ resources
    @app.get("/v1/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/v1/projects")
    def projects():
        return ws.list_projects()

    @app.post("/v1/projects", status_code=201)
    def create_project(body: ProjectIn):
        from .lod import load_profile
        load_profile(body.profile)
        return ws.get_project(ws.create_project(body.name, body.profile))

    @app.get("/v1/assets")
    def assets(project_id: str | None = None):
        return ws.list_assets(project_id)

    @app.post("/v1/assets", status_code=201)
    def create_asset(body: AssetIn):
        ws.get_project(body.project_id)
        aid = service.create_asset(ws, body.project_id, body.title)
        if body.fixture:
            service.add_fixture(ws, aid, body.fixture)
        return ws.get_asset(aid)

    @app.post("/v1/assets/{asset_id}/import", status_code=201)
    async def import_asset(asset_id: str, request: Request, rights: str = "owned", filename: str = "upload.glb"):
        """Body is the raw .glb (Content-Type: model/gltf-binary)."""
        ws.get_asset(asset_id)
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise InvalidInput("import.too_large", "Upload is larger than 64 MiB.")
        rid = service.import_glb(ws, asset_id, bytes(data), rights=rights, filename=filename)
        return ws.get_revision(rid)

    @app.get("/v1/assets/{asset_id}/revisions")
    def revisions(asset_id: str):
        ws.get_asset(asset_id)
        return ws.list_revisions(asset_id)

    @app.get("/v1/revisions/{rid}")
    def revision(rid: str):
        rev = ws.get_revision(rid)
        rev["report"] = json.loads(ws.artifact(rid, "report"))
        return rev

    @app.get("/v1/revisions/{rid}/preview/{role}")
    def preview(rid: str, role: str):
        rev = ws.get_revision(rid)
        if role not in MESH_ROLES or role not in rev["artifacts"]:
            raise NotFound("preview.no_role", "That revision has no such mesh.")
        mesh = read_glb(ws.artifact(rid, role))
        if mesh.normals is None:
            mesh.compute_normals()
        tex = next((i for i, m in enumerate(mesh.materials) if m.base_color_png), None)

        def b64(a, dt):
            return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode()

        return {"positions": b64(mesh.positions, np.float32), "normals": b64(mesh.normals, np.float32),
                "uvs": b64(mesh.uvs, np.float32) if mesh.uvs is not None else None,
                "indices": b64(mesh.triangles, np.uint32), "triangles": mesh.face_count,
                "vertices": mesh.vertex_count, "bounds": [b.tolist() for b in mesh.bounds()],
                "texture": f"/v1/revisions/{rid}/texture/{role}" if tex is not None else None,
                "base_color": list(mesh.materials[0].base_color_factor) if mesh.materials else [0.8, 0.8, 0.8, 1]}

    @app.get("/v1/revisions/{rid}/texture/{role}")
    def texture(rid: str, role: str):
        mesh = read_glb(ws.artifact(rid, role))
        png = next((m.base_color_png for m in mesh.materials if m.base_color_png), None)
        if png is None:
            raise NotFound("texture.none", "This mesh has no base colour texture.")
        return Response(png, media_type="image/png")

    @app.get("/v1/revisions/{rid}/download/{role}")
    def download(rid: str, role: str):
        if role not in MESH_ROLES:
            raise NotFound("artifact.not_found", "No such artifact.")
        return Response(ws.artifact(rid, role), media_type="model/gltf-binary",
                        headers={"Content-Disposition": f'attachment; filename="{rid}_{role}.glb"'})

    # ------------------------------------------------------------------ jobs
    @app.post("/v1/jobs", status_code=202)
    def submit(body: JobIn, request: Request):
        ws.get_asset(body.asset_id)
        if body.stage == "generate" and body.params.get("adapter") == "worker" and not body.params.get("worker_url"):
            raise InvalidInput("generate.worker_url", "The worker adapter needs worker_url.")
        service.preflight(ws, body.stage, body.params)
        job = jobs.create_job(ws, body.asset_id, body.stage, body.params, request.headers.get("idempotency-key"))
        if job["state"] == "QUEUED" and body.params.get("executor") != "remote":
            with lock:
                pool.submit(service.run_job, ws, job["id"])
        return job

    @app.get("/v1/jobs/{jid}")
    def job(jid: str):
        return jobs.get_job(ws, jid)

    @app.post("/v1/jobs/{jid}/cancel")
    def cancel(jid: str):
        return {"state": jobs.cancel(ws, jid)}

    # ------------------------------------------------------------------ review / export
    @app.post("/v1/reviews", status_code=201)
    def review(body: ReviewIn):
        rid = service.review(ws, body.revision_id, body.decision, note=body.note, report_hash=body.report_hash,
                             override=body.override)
        return {"review_id": rid}

    @app.post("/v1/exports", status_code=201)
    def export(body: ExportIn):
        return service.export(ws, body.revision_id)

    @app.get("/v1/exports/{eid}")
    def get_export(eid: str):
        return ws.get_export(eid)

    @app.get("/v1/exports/{eid}/bundle")
    def bundle(eid: str):
        e = ws.get_export(eid)
        return Response(ws.get_blob(e["bundle_sha256"]), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{eid}.zip"'})

    @app.get("/v1/exports")
    def exports(revision_id: str | None = None):
        return ws.list_exports(revision_id)

    # ------------------------------------------------------------------ projects and assets (manage)
    @app.post("/v1/projects/{pid}/rename")
    def rename_project(pid: str, body: RenameIn):
        return ws.rename_project(pid, body.name)

    @app.post("/v1/projects/{pid}/archive")
    def archive_project(pid: str, body: ArchiveIn):
        return ws.archive_project(pid, body.archived)

    @app.post("/v1/assets/{aid}/rename")
    def rename_asset(aid: str, body: RenameIn):
        return ws.rename_asset(aid, body.name)

    @app.post("/v1/assets/{aid}/archive")
    def archive_asset(aid: str, body: ArchiveIn):
        return ws.archive_asset(aid, body.archived)

    @app.get("/v1/assets/{aid}/graph")
    def graph(aid: str):
        g = ws.revision_graph(aid)
        g["pointer_history"] = ws.pointer_history(aid)
        return g

    @app.post("/v1/assets/{aid}/restore")
    def restore(aid: str, body: RestoreIn):
        return ws.set_active(aid, body.revision_id, body.expected_version, body.reason)

    @app.post("/v1/assets/{aid}/reference", status_code=201)
    async def reference(aid: str, request: Request, brief: str, rights: str = "owned", size: int = 512,
                        filename: str = "reference.png"):
        """Body is the raw PNG or JPEG. It is sniffed, bounded, re-encoded and stripped of metadata."""
        ws.get_asset(aid)
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise InvalidInput("image.too_large", "Upload is larger than the limit.")
        rid = service.import_reference_image(ws, aid, bytes(data), brief=brief, rights=rights, size=size, filename=filename)
        return ws.get_revision(rid)

    @app.post("/v1/revisions/{rid}/select", status_code=201)
    def select(rid: str, body: SelectIn):
        return ws.get_revision(service.select_concept(ws, rid, body.index, size=body.size))

    # ------------------------------------------------------------------ views
    @app.get("/v1/revisions/{rid}/image/{role}")
    def image(rid: str, role: str):
        if role not in PNG_ROLES:
            raise NotFound("image.no_role", "No such image.")
        return Response(ws.artifact(rid, role), media_type="image/png", headers={"Cache-Control": "max-age=31536000, immutable"})

    @app.get("/v1/revisions/{rid}/render")
    def render_png(rid: str, role: str = "mesh", mode: str = "shaded", yaw: float = 35.0, pitch: float = 20.0,
                   size: int = 384, wireframe: bool = False):
        if role not in MESH_ROLES:
            raise NotFound("render.no_role", "No such mesh.")
        if not 32 <= size <= 1024:
            raise InvalidInput("render.size", "Size must be 32 to 1024 pixels.")
        return Response(service.render_revision(ws, rid, role=role, mode=mode, yaw=yaw, pitch=pitch, size=size,
                                                wireframe=wireframe), media_type="image/png")

    @app.get("/v1/revisions/{rid}/turntable")
    def turntable(rid: str, role: str = "mesh", frames: int = 8, size: int = 160):
        if role not in MESH_ROLES or not (1 <= frames <= 16) or not (64 <= size <= 384):
            raise InvalidInput("turntable.args", "Use a mesh role, 1-16 frames and 64-384 px.")
        return Response(service.turntable_png(ws, rid, role, frames=frames, size=size), media_type="image/png")

    @app.get("/v1/revisions/{rid}/uv-layout")
    def uv_layout(rid: str, role: str = "mesh", size: int = 512):
        if role not in MESH_ROLES or not (64 <= size <= 1024):
            raise InvalidInput("uv.args", "Use a mesh role and 64-1024 px.")
        return Response(service.uv_layout_png(ws, rid, role, size=size), media_type="image/png")

    @app.get("/v1/revisions/{rid}/checks")
    def rev_checks(rid: str):
        chk = service.checks_of(ws, rid)
        if chk is None:
            raise NotFound("checks.none", "Checks exist only on optimized (LOD) revisions.")
        return chk

    @app.get("/v1/revisions/{rid}/materials")
    def rev_materials(rid: str, role: str = "mesh"):
        if role not in MESH_ROLES:
            raise NotFound("materials.no_role", "No such mesh.")
        return materials.channel_report(read_glb(ws.artifact(rid, role)))

    @app.get("/v1/compare")
    def compare(refs: str, mode: str = "shaded", size: int = 256):
        pairs = []
        for r in refs.split(","):
            rid, _, role = r.partition(":")
            role = role or "mesh"
            if role not in MESH_ROLES:
                raise InvalidInput("compare.role", "Unknown mesh role.")
            pairs.append((rid, role))
        if not 64 <= size <= 512:
            raise InvalidInput("compare.size", "Size must be 64 to 512 pixels.")
        return Response(service.compare(ws, pairs, mode=mode, size=size), media_type="image/png")

    # ------------------------------------------------------------------ registry and styles
    @app.get("/v1/models")
    def models():
        out = []
        for pid, p in registry.load_profiles(ws).items():
            r = registry.readiness(p, cache_dir=os.environ.get("MESHMIND_MODEL_CACHE"),
                                   worker_url=os.environ.get("MESHMIND_WORKER_URL"))
            out.append({"id": pid, "stage": p["stage"], "model": p["model"], "model_revision": p["model_revision"],
                        "license_status": p["license_status"], "ai_generated": p["ai_generated"],
                        "requires_gpu": p["requires_gpu"], "min_vram_mb": p["min_vram_mb"], "ready": r["ready"],
                        "blockers": r["blockers"]})
        return out

    @app.get("/v1/styles")
    def list_styles():
        return styles.list_all(ws)

    @app.post("/v1/styles", status_code=201)
    def save_style(body: StyleIn):
        return styles.save(ws, body.name, body.body)

    # ------------------------------------------------------------------ jobs: list, pipelines, events
    @app.get("/v1/jobs")
    def list_jobs(asset_id: str | None = None, limit: int = 50):
        return jobs.list_jobs(ws, asset_id, limit=max(1, min(limit, 200)))

    @app.post("/v1/pipelines", status_code=202)
    def pipeline(body: PipelineIn):
        ws.get_asset(body.asset_id)
        for st in body.stages:
            service.preflight(ws, st.get("stage", ""), dict(st.get("params") or {}))
        with lock:
            fut = pool.submit(service.pipeline, ws, body.asset_id, body.stages)
        return {"accepted": True, "stages": [s.get("stage") for s in body.stages], "pending": not fut.done()}

    @app.get("/v1/events/poll")
    def poll(cursor: int = 0, limit: int = 200):
        return jobs.events_since(ws, cursor, limit)

    @app.get("/v1/events")
    async def events(request: Request, cursor: int | None = None, once: bool = False, max_seconds: float = 25.0):
        """Server-sent events. Reconnect with Last-Event-ID (or ?cursor=). If the cursor fell out of the bounded
        replay ring, a `resync` event tells the client to reload its snapshot."""
        start = cursor if cursor is not None else int(request.headers.get("last-event-id", "0") or 0)

        async def stream():
            cur = start
            waited = 0.0
            yield "retry: 2000\n\n"
            while True:
                batch = jobs.events_since(ws, cur, 200)
                if batch["resync"]:
                    cur = batch["cursor"]
                    yield f"event: resync\nid: {cur}\ndata: {json.dumps({'cursor': cur})}\n\n"
                for e in batch["events"]:
                    cur = e["id"]
                    yield f"event: job\nid: {cur}\ndata: {json.dumps(e)}\n\n"
                if once or waited >= max_seconds or await request.is_disconnected():
                    break
                await asyncio.sleep(0.5)
                waited += 0.5
                if int(waited * 2) % 30 == 0:
                    yield ": keep-alive\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ operations
    @app.get("/v1/ops/fsck")
    def fsck():
        return ops.fsck(ws)

    @app.get("/v1/ops/gc")
    def gc_dry_run():
        return ops.gc(ws, apply=False)

    @app.get("/v1/ops/doctor")
    def doctor():
        return service.doctor()

    # ------------------------------------------------------------------ pull-mode worker protocol
    @app.post("/v1/worker/claim")
    def worker_claim(body: WorkerClaimIn):
        bad = [s for s in body.stages if s not in service.REMOTE_STAGES]
        if bad:
            raise InvalidInput("worker.stages", f"Remote stages are {', '.join(service.REMOTE_STAGES)}.")
        job = service.claim_remote(ws, tuple(body.stages))
        return job or Response(status_code=204)

    @app.post("/v1/worker/jobs/{jid}/heartbeat")
    def worker_heartbeat(jid: str, body: WorkerTokenIn):
        jobs.heartbeat(ws, jid, body.lease_token)
        return {"ok": True}

    @app.post("/v1/worker/jobs/{jid}/complete")
    async def worker_complete(jid: str, request: Request):
        """Body: the GLB. Headers: X-Lease-Token, X-MeshMind-Model, X-MeshMind-Model-Revision, X-MeshMind-AI-Generated."""
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise InvalidInput("worker.too_large", "Worker output is larger than the limit.")
        h = request.headers
        return service.complete_remote(ws, jid, h.get("x-lease-token", ""), bytes(data),
                                       model=h.get("x-meshmind-model", "unknown"),
                                       model_revision=h.get("x-meshmind-model-revision", "unknown"),
                                       ai_generated=h.get("x-meshmind-ai-generated", "true").lower() == "true")

    @app.post("/v1/worker/jobs/{jid}/fail")
    def worker_fail(jid: str, body: WorkerFailIn):
        return service.fail_remote(ws, jid, body.lease_token, body.code, body.message, body.retryable)

    return app


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def serve(workspace: str, host: str = "127.0.0.1", port: int = 8765, container: bool = False) -> None:
    """Run the studio. Loopback only, except inside a container (``container=True``), where the
    image binds 0.0.0.0 so Docker can forward a port. The Host check still refuses any request
    that is not addressed to localhost, so publish the port on 127.0.0.1 only."""
    import uvicorn

    if not _is_loopback(host) and not (container and host == "0.0.0.0"):
        raise InvalidInput("serve.host", "The studio binds to loopback only (use --container for 0.0.0.0 inside Docker).")
    app = create_app(workspace)
    print(f"MeshMind studio on http://{host}:{port}/  (session token: {app.state.token})")
    jobs.recover(app.state.ws)
    uvicorn.run(app, host=host, port=port, log_level="warning")
