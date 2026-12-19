# Architecture

MeshMind is one Python package (`src/meshmind`) with a CLI, a FastAPI app and a static studio. Every way in
(CLI, API, worker) goes through `service.py`, which owns the stages and the gates.

## Modules

| Module | Role |
|---|---|
| `store.py` | Workspace: content-addressed blobs under `blobs/`, SQLite (WAL) metadata, schema migrations (v3). Revisions, artifacts, reviews and exports are append-only; triggers refuse `UPDATE`/`DELETE`. |
| `jobs.py` | Job state machine with leases, fencing tokens, heartbeats, recovery, cancel, dependencies, idempotency keys and an event log. |
| `service.py` | Stages (`generate`, `concept`, `reconstruct`, `repair`, `optimize`, `style_variant`, `material_edit`), preflight/admission, review, export and the bundle verifier, pipelines, remote-worker claim/complete/fail, restore. |
| `glb.py` | Bounded GLB 2.0 reader and writer plus a structural validator. |
| `diagnostics.py` | Welded topology, winding, components, volume, UV coverage and overlap. |
| `intersect.py` | Bounded self-intersection detection (sweep-and-prune, exact tests, `unknown` for coplanar contact or when limits are hit). |
| `repair.py` | Conservative repair with an area guard. |
| `decimate.py` | Seam-locked QEM decimation and the naive clustering baseline. |
| `metrics.py` | Two-sided sampled surface distance (p95, max) and 12-view silhouette IoU. |
| `lod.py` | The LOD compiler: candidates per level, gates, report. |
| `checks.py` | The 19 named quality checks (hard and advisory) that decide "qualified". |
| `render.py`, `images.py` | Software renderer (shaded, albedo, normals, UV checker, roughness, mask), turntables and sheets; bounded image ingestion and conditioning. |
| `materials.py`, `styles.py` | Material channel reports and audited factor edits; versioned style presets. |
| `concepts.py`, `generate.py` | Prompt templates, stand-in concept sheets, procedural generator, push-mode worker client. |
| `registry.py` | Model profiles, readiness, admission, GPU probing, device reservations. |
| `ops.py` | `fsck`, GC with pins, backup, backup verification, restore. |
| `evaluate.py`, `charts.py` | Corpus evaluation and its charts. |
| `engines.py` | Blender/Godot detection and import checks. |
| `api.py`, `cli.py`, `demo.py` | Entry points. |
| `static/` | Studio: `api.js` (fetch, SSE), `viewer.js` (WebGL), `panels.js` (inspector tabs), `app.js` (state and actions). |

## Data model

```mermaid
erDiagram
  project ||--o{ asset : has
  asset ||--o{ revision : versions
  revision ||--o{ artifact : stores
  revision }o--o{ revision : "parents (graph)"
  asset ||--o{ pointer_event : "active pointer history"
  asset ||--o{ job : runs
  job ||--o{ job_event : logs
  revision ||--o{ review : "approved/rejected"
  revision ||--o{ export : bundles
  export ||--o{ engine_check : "import results"
  artifact }o--|| blob : "sha256"
```

Other tables: `event_log` (the ordered feed behind `/v1/events`), `style_preset`, `device_reservation`, `pin`,
`migration`.

## Job state machine

```mermaid
stateDiagram-v2
  [*] --> QUEUED
  QUEUED --> LEASED: claim (new fencing token)
  LEASED --> RUNNING
  RUNNING --> VERIFYING: output produced
  VERIFYING --> SUCCEEDED: revision committed
  RUNNING --> LOST: lease expired
  LOST --> QUEUED: recover (attempt + 1)
  RUNNING --> FAILED
  VERIFYING --> FAILED
  QUEUED --> CANCELLED
  RUNNING --> CANCELLED
```

Every state change after `QUEUED` carries the lease token of the current attempt. A worker whose lease expired
holds an old token, so its late `complete` is refused with `job.stale_attempt` and cannot publish a revision.
Leases last 120 s and are extended by heartbeats. A dependent job stays `QUEUED` until its parent succeeds.

## Invariants the tests hold

- A revision, once written, never changes; its artifacts are addressed by digest.
- No job can publish without the current fencing token.
- An export exists only for an approved review bound to the exact quality report hash.
- An export of an unqualified revision exists only with a written override, and its manifest says so.
- A model that is not ready is refused before a job row is written.
- The studio never sends the token on reads, and refuses writes without it.
